#!/usr/bin/env python3
"""Check the Megatron-SWIFT runtime and optionally exercise training kernels."""

import argparse
from importlib import import_module
from importlib.metadata import version


def check_fp8():
    import torch
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import DelayedScaling, Format

    layer = te.Linear(64, 64, device="cuda", params_dtype=torch.bfloat16)
    inputs = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with te.autocast(enabled=True, recipe=DelayedScaling(fp8_format=Format.HYBRID)):
        loss = layer(inputs).float().square().mean()
    loss.backward()
    if layer.weight.grad is None or not torch.isfinite(layer.weight.grad).all().item():
        raise RuntimeError("FP8 backward did not produce finite weight gradients")
    print(f"FP8 forward and backward passed on {torch.cuda.get_device_name()}")


def check_gdn():
    import torch
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule

    # 27B with TP=1 gives each rank 48 value heads of width 128. Q/K are
    # repeated to match the value heads before Megatron calls this kernel.
    torch.manual_seed(42)
    shape = (1, 137, 48, 128)
    q, k = [torch.nn.functional.normalize(torch.randn(shape, device="cuda"), dim=-1).bfloat16()
            for _ in range(2)]
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    beta = torch.rand(shape[:-1], device="cuda").bfloat16()
    g = -torch.nn.functional.softplus(torch.randn(shape[:-1], device="cuda"))
    inputs = (q, k, v, beta, g)
    actual = [x.detach().requires_grad_() for x in inputs]
    reference = [x.detach().float().requires_grad_() for x in inputs]
    split = (0, 64, shape[1])
    offsets = torch.tensor(split, dtype=torch.int32, device="cuda")
    q, k, v, beta, g = actual
    out, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, cu_seqlens=offsets)
    expected = torch.cat([
        naive_recurrent_gated_delta_rule(*(x[:, start:end] for x in reference))[0]
        for start, end in zip(split, split[1:])
    ], dim=1)
    grad_out = torch.randn_like(expected)
    grads = torch.autograd.grad((out.float() * grad_out).sum(), actual)
    expected_grads = torch.autograd.grad((expected * grad_out).sum(), reference)
    errors = {name: ((value.float() - target).norm() / target.norm()).item()
              for name, value, target in zip(("output", "q", "k", "v", "beta", "g"),
                                             (out, *grads), (expected, *expected_grads))}
    if not all(error < 0.025 for error in errors.values()):
        raise RuntimeError(f"GDN output or gradients differ from the PyTorch reference: {errors}")
    print(f"GDN forward and backward matched the reference (max relative L2 error {max(errors.values()):.3%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Run FP8 linear and GDN forward and backward")
    args = parser.parse_args()

    # Import Swift's Megatron integration before opening the model or dataset.
    for module in ("swift.megatron", "megatron.core", "mcore_bridge", "transformer_engine.pytorch"):
        try:
            import_module(module)
        except (ImportError, OSError, RuntimeError) as error:
            raise SystemExit(f"Megatron runtime cannot import {module}: {error}") from error

    for package in ("torch", "triton", "megatron-core", "mcore-bridge", "transformer-engine"):
        print(f"{package} {version(package)}")

    if args.gpu:
        check_fp8()
        check_gdn()


if __name__ == "__main__":
    main()
