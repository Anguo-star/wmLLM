"""Command-line entry for wmllm.dataset.cot.collect."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.dataset.cot.collect import main, turns

__all__ = ["main", "turns"]

if __name__ == "__main__":
    raise SystemExit(main())
