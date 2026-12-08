"""Unified CLI entrypoint for `python -m wmllm.eval`."""

from __future__ import annotations

import sys
from collections.abc import Callable

from . import fineart_offline, sim_closed_loop

_SUITES: dict[str, tuple[str, Callable[[list[str] | None], int]]] = {
    "fineart-offline": (
        "FineART offline quantitative action evaluation & badcase HTML",
        lambda argv: fineart_offline.main(argv, prog="python -m wmllm.eval fineart-offline"),
    ),
    "fineart_offline": (
        "Alias for fineart-offline",
        lambda argv: fineart_offline.main(argv, prog="python -m wmllm.eval fineart-offline"),
    ),
    "sim-closed-loop": (
        "Closed-loop task execution & evaluation across RoboTwin 2.0 / Mock / Remote envs",
        lambda argv: sim_closed_loop.main(argv, prog="python -m wmllm.eval sim-closed-loop"),
    ),
    "sim_closed_loop": (
        "Alias for sim-closed-loop",
        lambda argv: sim_closed_loop.main(argv, prog="python -m wmllm.eval sim-closed-loop"),
    ),
}


def _print_help() -> None:
    print("Usage: python -m wmllm.eval <suite> [options...]")
    print("       python -m wmllm.eval --list-suites\n")
    print("Available evaluation suites:")
    for name, (desc, _) in _SUITES.items():
        if "_" not in name:
            print(f"  {name:<18} {desc}")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        _print_help()
        return 0
    if args[0] == "--list-suites":
        for name in _SUITES:
            if "_" not in name:
                print(name)
        return 0

    first = args[0]
    if first in _SUITES:
        _, runner = _SUITES[first]
        return runner(args[1:])

    # Convenience shorthand: if `--manifest` is passed without a suite name, default to fineart-offline
    if first.startswith("-"):
        _, runner = _SUITES["fineart-offline"]
        return runner(args)

    print(f"Unknown evaluation suite: {first!r}\n", file=sys.stderr)
    _print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
