#!/usr/bin/env python3
"""Provenance, CUDA, SGLang, and Qwen-VL compatibility check for AReaL-v2."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="Run CUDA BF16 backward smoke check")
    parser.add_argument("--model-dir", default=None, help="Optional local VLM path to load AutoProcessor/AutoConfig")
    parser.add_argument("--out", default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    wm_root = Path(os.environ.get("WM_ROOT") or Path(__file__).resolve().parents[2]).resolve()
    if str(wm_root) not in sys.path:
        sys.path.insert(0, str(wm_root))

    checks = {
        "torch": "torch",
        "torchvision": "torchvision",
        "transformers": "transformers",
        "sglang": "sglang",
        "flashinfer-python": "flashinfer",
        "megatron-core": "megatron.core",
        "ray": "ray",
        "datasets": "datasets",
        "pillow": "PIL",
        "PyYAML": "yaml",
        "swanlab": "swanlab",
        "areal": "areal",
    }
    versions: dict[str, str] = {}
    missing: dict[str, str] = {}
    for pkg, mod in checks.items():
        print(f"Checking {pkg} ...", file=sys.stderr, flush=True)
        try:
            importlib.import_module(mod)
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception as exc:
            missing[pkg] = f"{type(exc).__name__}: {exc}"

    if "areal" in missing or "torch" in missing:
        raise RuntimeError(f"Core imports failed: {missing}")

    import areal
    import torch

    from areal import PPOTrainer  # noqa: F401
    from areal.api.cli_args import GRPOConfig  # noqa: F401
    from areal.api.io_struct import ModelRequest  # noqa: F401
    from areal.utils.qwen_vl_image import prepare_sglang_qwen_images  # noqa: F401
    import wmllm.trainer.backends.areal.entry  # noqa: F401
    import wmllm.trainer.backends.areal.workflow_vlm  # noqa: F401

    areal_source = Path(areal.__file__).resolve()
    if wm_venv := os.environ.get("WM_VENV"):
        assert Path(sys.prefix).resolve() == Path(wm_venv).resolve(), (
            f"Expected sys.prefix={wm_venv}, got {sys.prefix}"
        )
    if explicit_areal := os.environ.get("AREAL_DIR"):
        expected_areal = Path(explicit_areal).resolve()
    else:
        expected_areal = Path(sys.prefix).resolve()
    assert areal_source.is_relative_to(expected_areal), (
        f"Expected areal import from {expected_areal}, got {areal_source}"
    )

    report: dict = {
        "python": sys.version,
        "executable": sys.executable,
        "areal_source": str(areal_source),
        "versions": versions,
        "optional_import_issues": missing,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "visible_gpus": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }

    if args.gpu:
        print("Checking CUDA BF16 backward ...", file=sys.stderr, flush=True)
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA unavailable in AReaL env (torch={torch.__version__}, cuda={torch.version.cuda})"
            )
        torch.cuda.set_device(0)
        report["gpu_0_name"] = torch.cuda.get_device_name(0)
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        loss = (x @ x.T).float().square().mean()
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        report["bf16_backward"] = "passed"

    if args.model_dir:
        print(f"Checking AutoConfig/AutoProcessor for {args.model_dir} ...", file=sys.stderr, flush=True)
        from transformers import AutoConfig, AutoProcessor

        cfg = AutoConfig.from_pretrained(args.model_dir, trust_remote_code=True)
        proc = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
        report["model_probe"] = {
            "path": args.model_dir,
            "model_type": getattr(cfg, "model_type", None),
            "processor_class": type(proc).__name__,
            "vocab_size": len(proc.tokenizer),
        }

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
