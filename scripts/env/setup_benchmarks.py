#!/usr/bin/env python3
"""Use the same parser, storage policy and installers as python -m wmllm.eval benchmark."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.eval.benchmarks.cli import main as benchmark_main


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    paths = "--show-paths" in args or any(a.partition("=")[0] == "--set-download-dir" for a in args)
    if "--show-paths" in args:
        args.remove("--show-paths")
    return benchmark_main(
        ["paths" if paths else "setup", *args], prog="scripts/env/setup_benchmarks.py"
    )


if __name__ == "__main__":
    sys.exit(main())
