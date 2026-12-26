"""Index the restored SPAR dialogues without changing their text, images or supervision."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from wmllm.dataset.spar import compact, safe_path, shard_index
from wmllm.dataset.spar_training import BLOCK_SIZE, INDEX_FORMAT
from wmllm.protocols.action_primitives import strict_json


def process(data, root, entry):
    name = entry["chunk_id"]
    folder = safe_path(data, "dialogues", name)
    file = safe_path(folder, "dialogues.jsonl")
    report = strict_json(safe_path(folder, "summary.json").read_bytes())
    images = safe_path(root, "shards", name, "part-0000_frames.bin")
    if (report["format"] != "spar-dialogues-v1" or report["shard"] != name
            or report["total_rows"] != entry["rows"]
            or any(report["stats"][k] != entry[k] for k in ("rows", "jpegs", "supervised_tokens"))
            or images.stat().st_size != entry["bin_bytes"]):
        raise ValueError(f"Mismatched SPAR inputs: {name}")

    offsets = [0]
    digest = hashlib.sha256()
    size = count = 0
    with file.open("rb", buffering=1024 * 1024) as stream:
        for count, line in enumerate(stream, 1):
            if not line.endswith(b"\n") or len(line) < 3:
                raise ValueError(f"Incomplete SPAR dialogue: {name}:{count}")
            digest.update(line)
            size += len(line)
            if count % BLOCK_SIZE == 0:
                offsets.append(size)
    if offsets[-1] != size:
        offsets.append(size)
    if (not count or count != sum(report["source_documents"].values())
            or digest.hexdigest() != report["sha256"][file.name]):
        raise ValueError(f"Incomplete or stale SPAR dialogues: {name}")
    return {"shard": name, "documents": count, "offsets": offsets, "sha256": digest.hexdigest()}


def build(data, root, workers, *, version="v4"):
    entries = shard_index(root)["shards"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Keep the canonical order so a different worker count cannot change a training run.
        shards = list(pool.map(partial(process, data, root), entries))
    folder = safe_path(data, version)
    folder.mkdir(exist_ok=True)
    index = safe_path(folder, "index.json")
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / index.name
        payload = {"format": INDEX_FORMAT, "block_size": BLOCK_SIZE, "shards": shards}
        stage.write_text(compact(payload), encoding="utf-8")
        stage.replace(index)
    return shards


def main(version="v4"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Restored SPAR-SFT-RoboDesk root")
    parser.add_argument("--root", type=Path, help="Sibling SPAR-CPT-RoboDesk by default")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    shards = build(args.data, args.root or args.data.parent / "SPAR-CPT-RoboDesk", args.workers, version=version)
    print(compact({"shards": len(shards), "documents": sum(s["documents"] for s in shards),
                   "blocks": sum(len(s["offsets"]) - 1 for s in shards), "path": str(args.data / version / "index.json")}))


if __name__ == "__main__":
    main()
