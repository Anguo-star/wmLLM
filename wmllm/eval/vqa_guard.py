"""Lightweight multimodal VQA & spatial understanding anti-forgetting evaluator (`vqa_guard`).

Ensures embodied SFT / RL checkpoints preserve general visual question answering, spatial reasoning,
and OCR/counting capability without catastrophic forgetting or protocol collapse.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from wmllm.api import CameraFrame, split_think_and_body

from .client import OpenAICompatiblePolicyClient, PolicyClient

_CHOICE_RE = re.compile(r"(?:^|\b(?:answer|option|choice)\s*[:is]*\s*)\(?([A-Ea-e])\)?(?:\b|$|\.)", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _normalize_text(s: str) -> str:
    _, body = split_think_and_body(s)
    cleaned = re.sub(r"[^\w\s.\-+]", " ", body.lower())
    return " ".join(cleaned.split())


def score_vqa_answer(prediction: str, reference: str, *, numeric_rel_tol: float = 0.05) -> bool:
    """Objective exact / multiple-choice / numeric-tolerance VQA match."""
    norm_pred = _normalize_text(prediction)
    norm_ref = _normalize_text(reference)
    if not norm_ref:
        return not norm_pred
    if norm_pred == norm_ref:
        return True

    # Multiple-choice single letter reference (e.g. "A", "(B)", "C. left side")
    ref_stripped = reference.strip()
    if len(ref_stripped) == 1 and ref_stripped.upper() in "ABCDE":
        m = _CHOICE_RE.search(split_think_and_body(prediction)[1].strip())
        if m and m.group(1).upper() == ref_stripped.upper():
            return True
        first_tok = norm_pred.split(" ", 1)[0] if norm_pred else ""
        if first_tok.upper() == ref_stripped.upper():
            return True
        return False

    # Pure numeric reference
    try:
        ref_val = float(ref_stripped)
        nums = _NUM_RE.findall(split_think_and_body(prediction)[1])
        if nums:
            pred_val = float(nums[-1])
            tol = max(1e-6, abs(ref_val) * numeric_rel_tol)
            return math.isclose(pred_val, ref_val, abs_tol=tol)
    except ValueError:
        pass

    # Substring containment for concise short-phrase references (>= 3 chars)
    if len(norm_ref) >= 3 and re.search(rf"\b{re.escape(norm_ref)}\b", norm_pred):
        return True
    return False


def evaluate_vqa_guard(
    dataset_path: str | Path,
    policy: PolicyClient | str = "oracle",
    *,
    limit: int | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a multimodal VQA JSONL (`messages + images` or `{question, answer, images}`) benchmark."""
    src = Path(dataset_path).resolve()
    raw_rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        raw_rows = raw_rows[:limit]
    if not raw_rows:
        raise ValueError(f"VQA guard dataset is empty: {src}")

    records: list[dict[str, Any]] = []
    per_cat: dict[str, list[float]] = defaultdict(list)

    for idx, row in enumerate(raw_rows):
        cat = str(row.get("category") or row.get("source") or "general_vqa")
        raw_imgs = row.get("images") or ()
        img_paths = [
            str(Path(p["path"] if isinstance(p, dict) else p).resolve())
            if Path(p["path"] if isinstance(p, dict) else p).is_absolute()
            else str((src.parent / (p["path"] if isinstance(p, dict) else p)).resolve())
            for p in raw_imgs
        ]
        frames = tuple(CameraFrame(camera=f"img_{i}", path=p) for i, p in enumerate(img_paths))

        if "messages" in row:
            msgs = list(row["messages"])
            ref_ans = str(msgs[-1]["content"])
            prompt_msgs = msgs[:-1]
        else:
            q_txt = str(row["question"])
            if img_paths and "<image>" not in q_txt:
                q_txt = "\n".join("<image>" for _ in img_paths) + "\n" + q_txt
            prompt_msgs = [{"role": "user", "content": q_txt}]
            ref_ans = str(row["answer"])

        if policy == "oracle":
            pred_txt = ref_ans
        elif policy == "empty":
            pred_txt = ""
        else:
            assert not isinstance(policy, str)
            pred_txt = policy.generate(prompt_msgs, frames, 1).text

        correct = score_vqa_answer(pred_txt, ref_ans)
        nonempty = bool(pred_txt.strip())
        per_cat[cat].append(1.0 if correct else 0.0)
        records.append(
            {
                "sample_id": row.get("sample_id") or f"vqa_{idx:04d}",
                "category": cat,
                "reference": ref_ans,
                "prediction": pred_txt,
                "correct": correct,
                "char_len": len(pred_txt),
                "nonempty": nonempty,
            }
        )

    summary = {
        "suite": "vqa_guard",
        "dataset": str(src),
        "total_samples": len(records),
        "overall": {
            "accuracy": round(statistics.fmean(1.0 if r["correct"] else 0.0 for r in records), 4),
            "nonempty_rate": round(statistics.fmean(1.0 if r["nonempty"] else 0.0 for r in records), 4),
            "mean_response_chars": round(statistics.fmean(r["char_len"] for r in records), 1),
        },
        "per_category": {
            c: {"count": len(vals), "accuracy": round(statistics.fmean(vals), 4)}
            for c, vals in sorted(per_cat.items())
        },
    }
    if out_dir is not None:
        dst = Path(out_dir).resolve()
        dst.mkdir(parents=True, exist_ok=True)
        summary_txt = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        preds_txt = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
        (dst / "summary.json").write_text(summary_txt, encoding="utf-8")
        (dst / "vqa_guard_summary.json").write_text(summary_txt, encoding="utf-8")
        (dst / "predictions.jsonl").write_text(preds_txt, encoding="utf-8")
        (dst / "vqa_guard_predictions.jsonl").write_text(preds_txt, encoding="utf-8")
    return summary


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True, help="Multimodal VQA JSONL file")
    ap.add_argument("--policy", default="oracle", help="oracle | empty | openai")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", "--model-name", dest="model", default="Qwen3.5-9B")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    client: PolicyClient | str = args.policy
    if args.base_url:
        client = OpenAICompatiblePolicyClient(base_url=args.base_url, model_name=args.model, api_key=args.api_key)

    res = evaluate_vqa_guard(args.dataset, client, limit=args.limit, out_dir=args.out_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
