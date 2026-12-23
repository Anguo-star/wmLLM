"""Keep existing notebooks working after the console moved to apps/console."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[3] / "apps/console/lab.py"), run_name="__main__")
