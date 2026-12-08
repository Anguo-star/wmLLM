#!/usr/bin/env python3
"""Check every FAST JSONL row using the local Swift processor, without weights."""

import argparse
import hashlib
import json
import os
from collections import Counter
from copy import deepcopy
from pathlib import Path

from check_fineart_fast_template import read_commit
from fineart_action_protocol import parse_response, serialize_response, validate_context
from fineart_token_lengths import TOKEN_FIELDS, token_stats
from robot_profile import (
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_PATH,
    PROTOCOL_ID,
    load_profile,
    profile_hash,
    profile_identity,
)


def check_record(record, template, tokenizer, profile=DEFAULT_PROFILE, system=None):
    if set(record) not in ({"messages", "images"}, {"messages", "images", "post_action_observations"}):
        raise ValueError("Expected messages and images, with optional post_action_observations")
    record = {key: record[key] for key in ("messages", "images")}
    messages = record["messages"]
    expected_roles = (
        ["system", "user", "assistant"] if system is None else ["user", "assistant"]
    )
    if [m["role"] for m in messages] != expected_roles:
        raise ValueError(f"Expected message roles: {expected_roles}")
    if any(
        set(m) != {"role", "content"} or not isinstance(m["content"], str)
        for m in messages
    ):
        raise ValueError("Invalid message shape")
    if len(record["images"]) != 4 or messages[-2]["content"].count("<image>") != 4:
        raise ValueError("Expected four image paths and placeholders")
    if not all(Path(path).is_file() for path in record["images"]):
        raise ValueError("Image path unavailable")
    answer = messages[-1]["content"]
    parsed = parse_response(answer, profile)
    user = json.loads(messages[-2]["content"].split("\n", 4)[4])
    validate_context(parsed, user, profile)
    prompt = messages[0]["content"] if system is None else system
    if not prompt.startswith(
        "Protocol: " + PROTOCOL_ID + "\nRobot profile: " + profile["profile_id"] + "\n"
    ):
        raise ValueError("Unexpected action protocol version")
    if serialize_response(parsed, profile) != answer:
        raise ValueError("Assistant JSON is not canonical")
    template.set_mode("train")
    encoded = template.encode(deepcopy(record))
    ids, labels = encoded["input_ids"], encoded["labels"]
    start = next(i for i, label in enumerate(labels) if label != -100)
    prefix = "<think>\n\n</think>\n\n"
    if (
        labels[start:] != ids[start:]
        or tokenizer.decode(labels[start:]) != prefix + answer + "<|im_end|>\n"
    ):
        raise ValueError("Unexpected supervision mask or non-thinking framing")
    rendered = tokenizer.decode(ids)
    if rendered.count("<think>") != 1 or rendered.count("</think>") != 1:
        raise ValueError("Expected one empty think block")
    if len(encoded["image_grid_thw"]) != 4:
        raise ValueError("Image/template alignment differs")
    template.set_mode("transformers")
    inference = template.encode(
        deepcopy({"messages": messages[:-1], "images": record["images"]})
    )
    if ids[: len(inference["input_ids"])] != inference["input_ids"]:
        raise ValueError("Training/inference prefixes differ")
    if not tokenizer.decode(inference["input_ids"]).endswith(
        "<|im_start|>assistant\n" + prefix
    ):
        raise ValueError("Unexpected inference prefix")
    return {
        "assistant_json_tokens": len(
            tokenizer.encode(answer, add_special_tokens=False)
        ),
        "total_tokens": len(ids),
        "image_tokens": ids.count(248056),
        "supervised_tokens": len(ids) - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--max-length", type=int, help="Optional limit for a training-budget check"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system-file", type=Path)
    parser.add_argument("--robot-profile", type=Path, default=DEFAULT_PROFILE_PATH)
    args = parser.parse_args()
    if args.max_length is not None and args.max_length < 1:
        parser.error("--max-length must be positive")
    profile = load_profile(args.robot_profile)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", IMAGE_MAX_TOKEN_NUM="512"
    )
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import swift
    import transformers
    from swift.model import get_model_processor
    from swift.template import get_template

    _, processor = get_model_processor(
        str(args.model.resolve()),
        load_model=False,
        download_model=False,
        model_type="qwen3_5",
    )
    system = args.system_file.read_text(encoding="utf-8") if args.system_file else None
    template = get_template(
        processor,
        template_type="qwen3_5",
        max_length=args.max_length,
        truncation_strategy="raise",
        add_non_thinking_prefix=True,
        enable_thinking=False,
        default_system=system,
    )
    # Swift substitutes the model context when max_length is omitted during setup.
    template.max_length = args.max_length
    files = []
    for path in args.jsonl:
        measures = {key: Counter() for key in TOKEN_FIELDS}
        passed, failures = 0, []
        with path.open() as source:
            for number, line in enumerate(source, 1):
                try:
                    lengths = check_record(
                        json.loads(line), template, processor.tokenizer, profile, system
                    )
                    for key, histogram in measures.items():
                        histogram[lengths[key]] += 1
                    passed += 1
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    OSError,
                    StopIteration,
                ) as error:
                    failures.append({"line": number, "error": str(error)})
        if not passed and not failures:
            failures.append({"line": None, "error": "Empty JSONL"})
        stats = (
            {key: token_stats(histogram) for key, histogram in measures.items()}
            if passed
            else {}
        )
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append(
            {
                "path": str(path),
                "sha256": digest,
                "passed": passed,
                "failures": failures,
                "tokens": stats,
            }
        )
        print(
            json.dumps(
                {"path": str(path), "passed": passed, "failures": failures},
                ensure_ascii=False,
            ),
            flush=True,
        )
    report = {
        "status": "passed" if not any(f["failures"] for f in files) else "failed",
        "protocol_id": PROTOCOL_ID,
        "action_profile": profile_identity(profile),
        "robot_profile_sha256": profile_hash(profile),
        "files": files,
        "model_processor": str(args.model),
        "loaded_weights": False,
        "system_sha256": hashlib.sha256(system.encode()).hexdigest()
        if system is not None
        else None,
        "max_length": args.max_length,
        "swift_version": swift.__version__,
        "transformers_version": transformers.__version__,
        "swift_commit": read_commit(Path(swift.__file__).resolve().parents[1]),
        "not_verified": ["exact 9B processor", "inference latency", "robot execution"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
