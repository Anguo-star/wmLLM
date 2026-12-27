"""Rebuild the offline V6 Honey exclusion list from the three evaluation splits."""

import argparse
import json
from io import BytesIO
from pathlib import Path

from PIL import Image
from pyarrow.parquet import ParquetFile

from wmllm.dataset.spar_v6 import HASH_FILE, image_dhash


def build(data):
    hashes = set()
    for pattern in ("erqa/test.parquet", "cv_bench/test-*.parquet", "mmmu/validation.parquet"):
        count = 0
        for path in sorted((data / "vqa_benchmarks").glob(pattern)):
            with ParquetFile(path) as parquet:
                fields = [name for name in parquet.schema_arrow.names if name.startswith("image")]
                for batch in parquet.iter_batches(32, columns=fields):
                    for record in batch.to_pylist():
                        for ref in record.get("images", record.values()):
                            if ref is not None:
                                with Image.open(BytesIO(ref["bytes"])) as image:
                                    hashes.add(image_dhash(image.convert("RGB")))
                                count += 1
        if not count:
            raise ValueError(f"Missing evaluation images for {pattern}")
        print(pattern, count)
    HASH_FILE.write_text(json.dumps(sorted(hashes), separators=(",", ":")) + "\n")
    print(HASH_FILE, len(hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    build(parser.parse_args().data)
