"""Command-line entry for wmllm.dataset.cot.simulate."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.dataset.cot.simulate import _save_frames, main, synthesize_dataset

__all__ = ["_save_frames", "main", "synthesize_dataset"]

if __name__ == "__main__":
    raise SystemExit(main())
