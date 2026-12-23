"""Restore SPAR conversations and/or compile Fast shards, with atomic per-shard resume."""

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from tools.data.audit_spar_packs import documents
from tools.data.build_spar_fast import build, source_messages
from wmllm.dataset.spar import compact, fast_files, safe_path, shard_index
from wmllm.protocols.action_primitives import strict_json
from wmllm.protocols.robot_profile import conversion_matches, source_embodiment_policy

SUFFIXES = ("frames.bin", "tokens.data.npy", "token_types.data.npy", "metas.data", "metas.data.offsets.npy")
MEDIA = "<|vision_start|><|image_pad|><|vision_end|>"
FORMATS = {"dialogues": "spar-dialogues-v1", "shards": "spar-fast-v1"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def decoder(path):
    return Tokenizer.from_file(str(path))


def inspect_input(shard, entry, length):
    """Only use completed files. Check array headers, metadata boundaries and JPEG container size."""
    files = [safe_path(shard, f"part-0000_{name}") for name in SUFFIXES]
    if not all(f.is_file() for f in files) or files[0].stat().st_size != entry["bin_bytes"]:
        return None
    rows = entry["rows"]
    for f, shape, dtype in zip(files[1:3] + files[4:], [(rows, length), (rows, length), (rows,)],
                               ["int32", "uint8", "int64"], strict=True):
        array = np.load(f, mmap_mode="r", allow_pickle=False)
        if array.shape != shape or array.dtype != dtype or array.offset + array.nbytes != f.stat().st_size:
            raise ValueError(f"Invalid array {f}")
    offsets = array
    if offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError("Invalid metadata offsets")
    with files[3].open("rb") as meta:
        meta.seek(int(offsets[-1]))
        last = json.loads(meta.readline())
        if meta.read(1) or sum(last["row_bin_span"]) != entry["bin_bytes"]:
            raise ValueError("Invalid final metadata boundary")
    return [[f.stat().st_size, f.stat().st_mtime_ns] for f in files]


def restore_document(key, packed, tokenizer):
    """Store original message bodies, the exact supervised suffix and JPEG byte ranges."""
    _, text, frames, ids, mask = packed
    messages = []
    for role, content, span, active in source_messages(text, ids, mask, tokenizer):
        message = {"role": role, "content": content.replace(MEDIA, "<image>")}
        if role == "assistant":
            if MEDIA in content:
                raise ValueError("Unexpected image in assistant response")
            # Keep a character boundary instead of marking a partially supervised reply as fully labeled.
            message["supervised_from"] = None
            end = (span == -1) | (span == tokenizer.token_to_id("<|im_end|>"))
            if np.count_nonzero(end) != 1:
                raise ValueError("Unexpected assistant terminator")
            message["supervise_end"] = bool(active[end][0])
            if active.any():
                indices = np.flatnonzero(active)
                if indices[-1] - indices[0] + 1 != len(indices):
                    raise ValueError("Disjoint assistant label ranges")
                target = tokenizer.decode(span[active & (span >= 0)].tolist(), skip_special_tokens=False)
                target = target.removesuffix("<|im_end|>")
                if not content.endswith(target):
                    raise ValueError("Assistant supervision is not a suffix")
                message["supervised_from"] = len(content) - len(target)
        messages.append(message)
    if sum(m["content"].count("<image>") for m in messages) != len(frames):
        raise ValueError("Image placeholders do not match source metadata")
    return {**key, "messages": messages, "images": frames}


def read_dialogues(shard, tokenizer, emit):
    prefix = shard / "part-0000"
    tokens, types = (np.load(f"{prefix}_{k}.data.npy", mmap_mode="r") for k in ("tokens", "token_types"))
    with open(f"{prefix}_metas.data", encoding="utf-8") as src:
        for row, line in enumerate(src):
            meta = json.loads(line)
            for doc, packed in enumerate(documents(tokens[row], types[row], meta, tokenizer)):
                key = {"shard": shard.name, "row": row, "doc": doc, "source": meta["source"],
                       "embodiment": meta["embodiment_tag"], "task_type": packed[0]}
                emit(key, packed)


def complete(folder, kind, identity, entry):
    source, tag = entry["source"], entry["embodiment_tag"]
    names = fast_files(source, tag) if kind == "shards" else ("dialogues.jsonl",)
    marker = safe_path(folder, "summary.json")
    files = [safe_path(folder, name) for name in names]
    try:
        report = strict_json(marker.read_bytes())
        return (report["format"] == FORMATS[kind] and report["shard"] == folder.name
                and report["total_rows"] == report["stats"]["rows"] == identity["rows"]
                and report["input"] == identity
                and (kind != "shards" or conversion_matches(report, source, tag, folder.name))
                and report["sha256"] == {f.name: digest(f) for f in files})
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def seal(folder, kind, identity, report):
    report["input"] = identity
    if kind == "dialogues":
        report["sha256"] = {"dialogues.jsonl": digest(folder / "dialogues.jsonl")}
    (folder / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def convert(stage, shard, entry, todo, tokenizer):
    counts = Counter()
    stats = Counter()
    position = 0

    def emit(key, packed):
        nonlocal position
        if key["source"] != entry["source"] or key["embodiment"] != entry["embodiment_tag"]:
            raise ValueError("Source does not match shard index")
        for image in packed[2]:
            if (image["bin_path"] != "part-0000_frames.bin" or image["offset"] != position
                    or image["length"] <= 0 or image["is_video"]):
                raise ValueError("Invalid JPEG span")
            position += image["length"]
        stats["jpegs"] += len(packed[2])
        stats["supervised_tokens"] += int(np.count_nonzero(packed[4] == 32))
        stats["rows"] = key["row"] + 1
        counts[key["task_type"]] += 1
        if "dialogues" in todo:
            print(compact(restore_document(key, packed, tokenizer)), file=out)

    reports = {}
    with (stage / "dialogues.jsonl").open("x", encoding="utf-8") as out:
        if "shards" in todo:
            reports["shards"] = build(shard, tokenizer, stage / "shards", 0, on_document=emit)
        else:
            read_dialogues(shard, tokenizer, emit)
    if position != entry["bin_bytes"] or any(stats[k] != entry[k] for k in ("rows", "jpegs", "supervised_tokens")):
        raise ValueError(f"Shard totals differ from the index: {stats}")
    if "dialogues" in todo:
        folder = stage / "dialogues" / shard.name
        folder.mkdir(parents=True)
        (stage / "dialogues.jsonl").rename(folder / "dialogues.jsonl")
        reports["dialogues"] = {"format": FORMATS["dialogues"], "shard": shard.name,
                                "stats": stats, "total_rows": entry["rows"], "source_documents": counts}
    return reports


def publish(staged, final):
    """This shared filesystem can atomically rename files but not directories."""
    if final.is_symlink() or final.parent.is_symlink():
        raise ValueError(f"Refusing a symlink output: {final}")
    final.mkdir(parents=True, exist_ok=True)
    marker = final / "summary.json"
    # Withdraw the previous completion marker before replacing an incomplete shard.
    if marker.exists():
        marker.replace(staged / "previous.json")
    for file in staged.glob("*.jsonl"):
        file.replace(final / file.name)
    (staged / "summary.json").replace(marker)


def process(args, entry):
    name = entry["chunk_id"]
    shard = safe_path(args.source, "shards", name)
    signature = inspect_input(shard, entry, args.length)
    if signature is None:
        return {"input": "pending"}
    identity = {"files": signature, "rows": entry["rows"], "tokenizer": args.tokenizer_sha256}
    status = {}
    if args.mode != "fast":
        status["dialogues"] = "ready"
    if args.mode != "dialogues":
        try:
            source_embodiment_policy(entry["source"], entry["embodiment_tag"])
        except ValueError:
            status["shards"] = "unsupported"
        else:
            status["shards"] = "ready"
    lock_path = safe_path(args.output, ".locks", name + ".lock")
    with ExitStack() as stack:
        if not args.plan:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
        if not args.plan or lock_path.exists():
            lock = stack.enter_context(lock_path.open("rb" if args.plan else "ab"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"input": "busy"}
        for kind, state in status.items():
            folder = safe_path(args.output, kind, name)
            if state == "ready" and complete(folder, kind, identity, entry):
                status[kind] = "skipped"
        todo = {k for k, v in status.items() if v == "ready"}
        if not todo or args.plan:
            return status
        with tempfile.TemporaryDirectory(dir=args.output, prefix=f".{name}-") as work:
            stage = Path(work)
            reports = convert(stage, shard, entry, todo, decoder(args.tokenizer))
            if inspect_input(shard, entry, args.length) != signature:
                raise ValueError("Input changed during restoration")
            for kind, report in reports.items():
                folder = stage / kind / name
                seal(folder, kind, identity, report)
                publish(folder, args.output / kind / name)
                status[kind] = "written"
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Downloaded SPAR-CPT-RoboDesk root")
    parser.add_argument("--output", type=Path, help="Default: SPAR-SFT-RoboDesk next to --source")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Original SPAR Qwen3.5 tokenizer.json")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--chunks", type=int, nargs="+", help="Only these source chunk indices")
    parser.add_argument("--mode", choices=["both", "dialogues", "fast"], default="both")
    parser.add_argument("--plan", action="store_true", help="Check readiness and existing outputs only")
    args = parser.parse_args()
    args.output = safe_path(args.output or args.source.parent / "SPAR-SFT-RoboDesk").resolve()
    if args.workers < 1 or args.output == args.source.resolve() or args.source.resolve() in args.output.parents:
        parser.error("Use positive workers and an output outside the source directory")
    index = shard_index(args.source)
    args.length = index["packed_length"]
    entries = index["shards"]
    if args.chunks:
        entries = [e for e in entries if int(e["chunk_id"].split("_")[1]) in args.chunks]
        if len(entries) != len(set(args.chunks)):
            parser.error("Unknown chunk index")
    args.tokenizer_sha256 = digest(args.tokenizer)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    totals = Counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(entries))) as pool:
        jobs = {pool.submit(process, args, e): e["chunk_id"] for e in entries}
        for job in as_completed(jobs):
            try:
                result = job.result()
            except (OSError, EOFError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
                result = {"input": "error", "reason": str(exc)}
            print(compact({"chunk": jobs[job], **result}), flush=True)
            totals.update(f"{key}.{v}" for key, v in result.items() if key != "reason")
    print(compact({"totals": totals}))
    if totals["input.error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
