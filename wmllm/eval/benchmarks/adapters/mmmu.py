"""MMMU validation. Explanations and difficulty are never inputs."""

from ..assets import vqa_hashes
from .vqa_common import ParquetAdapter

ADAPTER = ParquetAdapter(
    "mmmu",
    vqa_hashes("mmmu"),
    ("id", "question", "question_type"),
    ("options", *(f"image_{i}" for i in range(1, 8))),
)
