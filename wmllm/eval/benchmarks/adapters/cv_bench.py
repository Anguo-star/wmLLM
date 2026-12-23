"""CV-Bench test split, keeping 2D and 3D provenance."""

from ..assets import vqa_hashes
from .vqa_common import ParquetAdapter

ADAPTER = ParquetAdapter(
    "cv-bench",
    vqa_hashes("cv_bench"),
    ("idx", "type", "question", "source"),
    ("prompt", "image", "choices"),
)
