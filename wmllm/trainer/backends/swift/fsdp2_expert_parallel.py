"""Qwen4 hybrid sharding for the project's Swift / Accelerate FSDP2 runtime.

Each row of the process mesh is an expert group. Dense layers use FSDP2
inside a row, replicated between rows. Routed expert weights use the same
DTensor layout for clipping, DCP and HF export, but stay local during compute.
"""

import os
from functools import wraps

import accelerate.accelerator as accelerator_module
import torch
import torch.distributed as dist
from torch.distributed import fsdp
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, _unsort, _weighted_sum


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, send, recv, group):
        ctx.send, ctx.recv, ctx.group = send, recv, group
        out = data.new_empty((sum(recv), data.shape[1]))
        dist.all_to_all_single(out, data.contiguous(), recv, send, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        return _Exchange.apply(grad, ctx.recv, ctx.send, ctx.group), None, None, None


class _ExpertWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, replicas):
        ctx.replicas = replicas
        return weight.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad):
        # The dispatch gathered contributions from all ranks in this EP row.
        # Sum matching owners across rows and match FSDP's global mean.
        result = grad.float()
        if ctx.replicas is not None:
            dist.all_reduce(result, group=ctx.replicas)
        return result.div_(dist.get_world_size()), None


def expert_forward(module, hidden_states, top_k_index, top_k_weights):
    group, replicas = module.ep_groups
    ep = dist.get_world_size(group)
    local_count = module.num_experts // ep
    n, k = top_k_index.shape
    ids, perm = torch.sort(top_k_index.flatten())
    counts = torch.histc(ids.int(), bins=module.num_experts, min=0, max=module.num_experts - 1).view(ep, local_count)
    received = torch.empty_like(counts)
    dist.all_to_all_single(received, counts, group=group)
    tokens = hidden_states[perm // k].to(torch.bfloat16)
    send, recv = torch.stack((counts.sum(1), received.sum(1))).long().tolist()
    rows = _Exchange.apply(tokens, send, recv, group)

    # Received runs are ordered by source rank, then by expert. Add one
    # zero row per expert to avoid empty grouped_mm backward groups on 2.8.
    labels = torch.arange(local_count, device=rows.device, dtype=torch.int32)
    local_ids = torch.repeat_interleave(labels.repeat(ep), received.flatten().long(), output_size=rows.size(0))
    order = torch.argsort(torch.cat((local_ids, labels)))
    offsets = (received.sum(0) + 1).cumsum(0, dtype=torch.int32)
    x = torch.nn.functional.pad(rows, (0, 0, 0, local_count)).index_select(0, order)
    up = _ExpertWeight.apply(module.gate_up_proj.to_local(), replicas)
    down = _ExpertWeight.apply(module.down_proj.to_local(), replicas)
    x = torch._grouped_mm(x, up.transpose(-1, -2), offs=offsets)
    x = torch._grouped_mm(module._apply_gate(x), down.transpose(-1, -2), offs=offsets)
    result = _Exchange.apply(_unsort(x, order)[: rows.size(0)], recv, send, group)
    return _weighted_sum(_unsort(result, perm).view(n, k, -1), top_k_weights).to(hidden_states.dtype)


def expert_mesh(ep):
    world = dist.get_world_size()
    if ep < 2 or world % ep:
        raise ValueError(f"EP={ep} must divide world size {world}")
    if world == ep:
        return dist.init_device_mesh("cuda", (ep,), mesh_dim_names=("ep",))
    return dist.init_device_mesh("cuda", (world // ep, ep), mesh_dim_names=("replica", "ep"))


def shard_experts(modules, mesh):
    groups = (mesh.get_group("ep"), mesh.get_group("replica") if mesh.ndim == 2 else None)
    placements = [Replicate(), Shard(0)] if mesh.ndim == 2 else [Shard(0)]
    ep = mesh.size(-1)
    ignored = set()
    for module in modules:
        if module.num_experts % ep:
            raise ValueError(f"{module.num_experts} experts cannot be partitioned across {ep} ranks")
        module.ep_groups = groups
        for name in ("gate_up_proj", "down_proj"):
            weight = getattr(module, name)
            if not (
                weight.is_meta
                and weight.requires_grad
                and weight.dtype == torch.float32
                and weight.shape[0] == module.num_experts
            ):
                raise RuntimeError(f"Unexpected expert master weight before FSDP2 loading: {name}")
            local = torch.empty_like(weight[: module.num_experts // ep])
            parameter = torch.nn.Parameter(DTensor.from_local(local, mesh, placements, run_check=False))
            setattr(module, name, parameter)
            ignored.add(parameter)
    return ignored


def prepare_experts(prepare, accelerator, model, ep):
    plugin = accelerator.state.fsdp_plugin
    if not plugin.cpu_ram_efficient_loading or accelerator.mixed_precision != "bf16":
        raise ValueError("FSDP2 EP requires cpu_ram_efficient_loading and BF16")
    modules = [m for m in model.modules() if type(m).__name__ == "Qwen4MoeTextExperts"]
    if not modules or any(m.config._experts_implementation != "fsdp2_ep" for m in modules):
        raise ValueError("FSDP2 EP requires Qwen4MoeTextExperts with fsdp2_ep")
    mesh = expert_mesh(ep)
    ignored = None
    original = fsdp.fully_shard

    @wraps(original)
    def shard(module, **kwargs):
        nonlocal ignored
        if ignored is None:
            # Accelerate has saved the original full state and moved the model to meta.
            ignored = shard_experts(modules, mesh)
        kwargs["mesh"] = mesh
        kwargs["ignored_params"] = set(kwargs.get("ignored_params") or ()) | ignored
        return original(module, **kwargs)

    # Scope this integration point to Accelerate's in-place wrapping call.
    fsdp.fully_shard = shard
    try:
        model = prepare(accelerator, model)
    finally:
        fsdp.fully_shard = original
    if not ignored or any(
        not isinstance(w, DTensor) or not w.to_local().is_cuda or w.to_local().size(0) != m.num_experts // ep
        for m in modules
        for w in (m.gate_up_proj, m.down_proj)
    ):
        raise RuntimeError("FSDP2 did not load the expected expert shards")
    if dist.get_rank() == 0:
        print(
            f"[wm-ep] EP={ep} replicas={dist.get_world_size() // ep} layers={len(modules)} "
            f"local_experts={modules[0].num_experts // ep}",
            flush=True,
        )
    return model


def install():
    original = accelerator_module.fsdp2_prepare_model

    @wraps(original)
    def prepare(accelerator, model):
        return prepare_experts(original, accelerator, model, int(os.environ["WM_FSDP2_EP_SIZE"]))

    ALL_EXPERTS_FUNCTIONS.register("fsdp2_ep", expert_forward)
    accelerator_module.fsdp2_prepare_model = prepare


if os.environ.get("WM_FSDP2_EP_SIZE"):
    install()
