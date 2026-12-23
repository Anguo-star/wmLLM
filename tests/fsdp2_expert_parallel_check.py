"""Compare EP and replicated EP with an unsharded Qwen4 layer on Hopper.

From the repository root in the Qwen4 training environment, use a fresh shared directory:
PYTHONPATH=. torchrun --standalone --nproc-per-node=8 tests/fsdp2_expert_parallel_check.py <directory>
"""

import os
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from accelerate import PartialState
from accelerate.utils.fsdp_utils import fsdp2_prepare_model
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)
from torch.distributed.fsdp import MixedPrecisionPolicy, OffloadPolicy
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

from wmllm.trainer.backends.swift.fsdp2_expert_parallel import (
    expert_forward,
    prepare_experts,
)
from wmllm.trainer.backends.swift.padded_grouped_mm import padded_grouped_mm


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(128, 128, bias=False)
        cfg = SimpleNamespace(
            num_experts=32,
            hidden_size=128,
            moe_intermediate_size=64,
            hidden_act="silu",
            _experts_implementation="fsdp2_ep",
        )
        self.experts = Qwen4MoeTextExperts(cfg)
        for p in self.experts.parameters():
            nn.init.normal_(p, std=0.06)

    def forward(self, x, ids, w):
        return expert_forward(self.experts, self.dense(x), ids, w)


def check(ep, folder):
    rank = dist.get_rank()
    plugin = SimpleNamespace(
        set_auto_wrap_policy=lambda m: None,
        auto_wrap_policy=None,
        cpu_ram_efficient_loading=True,
        reshard_after_forward=True,
        cpu_offload=OffloadPolicy(),
        mixed_precision_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        ignored_modules=None,
    )
    accel = SimpleNamespace(
        state=SimpleNamespace(fsdp_plugin=plugin),
        is_main_process=rank == 0,
        device=torch.device("cuda", torch.cuda.current_device()),
        mixed_precision="bf16",
    )
    torch.manual_seed(819)
    ref = Tiny().cuda().bfloat16()
    model = Tiny().bfloat16()
    model.load_state_dict(ref.state_dict())
    prepare_experts(fsdp2_prepare_model, accel, model, ep)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    torch.manual_seed(30 + rank)
    n = 127 + 3 * rank
    x = torch.randn(n, 128, device="cuda", dtype=torch.bfloat16)
    # Unequal splits, including a completely unselected expert.
    ids = torch.randn(n, 31, device="cuda").topk(8, -1).indices
    w = torch.randn(n, 8, device="cuda", dtype=torch.bfloat16).softmax(-1).requires_grad_()
    refw = w.detach().clone().requires_grad_()
    y = model(x, ids, w)
    ry = padded_grouped_mm(ref.experts, ref.dense(x), ids, refw)
    dy = torch.randn_like(y)
    y.backward(dy)
    ry.backward(dy)

    def diff(a, b):
        return (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6)

    errs = [diff(y, ry), diff(w.grad, refw.grad)]
    for p, q in zip(model.parameters(), ref.parameters(), strict=True):
        g = q.grad.float()
        dist.all_reduce(g)
        errs.append(diff(p.grad.full_tensor(), g / dist.get_world_size()))
    errors = torch.stack(errs).detach()
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    if rank == 0:
        print("EP", ep, "max relative deviations", errors.tolist(), flush=True)
    assert errors.max().item() < 0.02, errors
    grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert torch.isfinite(grad.full_tensor())
    opt.step()
    opt.zero_grad()
    state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        assert all(t.size() == ref.state_dict()[k].size() for k, t in state.items())
        assert len(state) == 3
    path = folder + f"/ep{ep}"
    dcp.save({"model": model, "optimizer": opt}, checkpoint_id=path)
    old = [p.detach().to_local().clone() for p in model.parameters()]
    mom = [opt.state[p]["exp_avg"].to_local().clone() for p in model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
            opt.state[p]["exp_avg"].zero_()
    dcp.load({"model": model, "optimizer": opt}, checkpoint_id=path)
    for p, a, b in zip(model.parameters(), old, mom, strict=True):
        torch.testing.assert_close(p.to_local(), a)
        torch.testing.assert_close(opt.state[p]["exp_avg"].to_local(), b)
    dist.barrier()
    if rank == 0:
        print("PASS", ep, "forward backward clip AdamW full state DCP save/load", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or int(os.environ["WORLD_SIZE"]) not in (4, 8, 16, 32):
        raise SystemExit("Run on 4, 8, 16 or 32 GPUs and provide a checkpoint directory")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    PartialState()
    try:
        for n in (dist.get_world_size() // 2, dist.get_world_size()):
            check(n, sys.argv[1])
    finally:
        dist.destroy_process_group()
