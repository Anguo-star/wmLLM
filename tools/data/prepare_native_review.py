"""Command-line entry for wmllm.dataset.cot.review."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.dataset.cot.review import digest, main, prepare

__all__ = ["digest", "main", "prepare"]

if __name__ == "__main__":
    raise SystemExit(main())
