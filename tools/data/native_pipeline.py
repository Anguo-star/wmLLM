"""Command-line entry for wmllm.dataset.cot.pipeline."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.dataset.cot.pipeline import main, run

__all__ = ["main", "run"]

if __name__ == "__main__":
    raise SystemExit(main())
