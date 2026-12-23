"""Unified CLI entrypoint for `python -m wmllm.eval`."""

from __future__ import annotations

import sys
from importlib import import_module

_SUITES = {
    "blind-shortcut": "Audit prediction data for image-free shortcuts",
    "benchmark": "Browse, check and run open-source benchmarks",
    "catalog": "Manage simulation evaluation items and release eligibility",
    "fineart-offline": "FineART offline quantitative action evaluation & badcase HTML",
    "sim-closed-loop": "Closed-loop task execution & evaluation across RoboTwin 2.0 / BimanualCode / Remote envs",
    "state-predict": "World-state DESCRIBE/COMPARE/PREDICT & 4-scenario bimanual causal evaluation",
    "vqa-benchmarks": "MMMU, ERQA and CV-Bench capability evaluation",
    "vqa-guard": "General multimodal VQA & spatial reasoning anti-forgetting guard",
    "compare": "Aggregate 4-dimension summaries across checkpoints into Markdown & HTML comparison tables",
}


def _print_help() -> None:
    print("Usage: python -m wmllm.eval <suite> [options...]")
    print("       python -m wmllm.eval --list-suites\n")
    print("Available evaluation suites:")
    for name, description in _SUITES.items():
        print(f"  {name:<18} {description}")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        _print_help()
        return 0
    if args[0] == "--list-suites":
        for name in _SUITES:
            print(name)
        return 0

    # Flags without a suite select FineART, as in the original standalone CLI.
    suite = "fineart-offline" if args[0].startswith("-") else args.pop(0).replace("_", "-")
    if suite in _SUITES:
        module = import_module("." + suite.replace("-", "_"), package=__package__)
        return module.main(args, prog=f"python -m wmllm.eval {suite}")

    print(f"Unknown evaluation suite: {suite!r}\n", file=sys.stderr)
    _print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
