"""Run the nanoAstra capability benchmarks against one OpenAI-compatible endpoint."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean

TASKS = {"mmmu": "mmmu_val", "erqa": "erqa", "cv_bench": "cv_bench"}


def cv_bench_scores(samples):
    """CV-Bench weights COCO and ADE20K equally in its 2D score."""
    sources = defaultdict(list)
    for sample in samples:
        score = sample["cv_bench_acc"]
        sources[score["source"]].append(score["is_correct"])
    if set(sources) != {"ADE20K", "COCO", "Omni3D"}:
        raise ValueError(f"Incomplete CV-Bench sources: {sorted(sources)}")
    return {
        "cv_bench_2d": (mean([mean(sources["ADE20K"]), mean(sources["COCO"])]),
                        len(sources["ADE20K"]) + len(sources["COCO"])),
        "cv_bench_3d": (mean(sources["Omni3D"]), len(sources["Omni3D"])),
    }


def _input_overflow(task, sample):
    """Recognize a rejected context-length request, keeping other service failures visible."""
    for reply in sample["filtered_resps"]:
        if not isinstance(reply, str) or not reply.startswith("[LMMS_EVAL_REQUEST_FAILED"):
            continue
        detail = reply.lower()
        bad_request = "error code: 400" in detail or "http 400" in detail
        length_errors = (
            "longer than the model's context length", "maximum context length",
            "context_length_exceeded", "contextwindowexceedederror", "input too long",
        )
        if bad_request and any(message in detail for message in length_errors):
            return reply
        raise RuntimeError(f"Failed inference for {task} sample {sample['doc_id']}: {reply}")
    return None


def save_results(result, tasks, output, model):
    output.mkdir(parents=True, exist_ok=True)
    metrics, counts, overflows = {}, {}, {}
    predictions = output / "predictions.jsonl.tmp"
    with predictions.open("w", encoding="utf-8") as stream:
        for name in tasks:
            task = TASKS[name]
            samples = result["samples"][task]
            if not samples or len(samples) != result["n-samples"][task]["effective"]:
                raise ValueError(f"Incomplete results for {task}: {len(samples)} samples")
            for sample in samples:
                error = _input_overflow(task, sample)
                score = sample[f"{name}_acc"]
                row = dict(task=task, id=sample["doc_id"], target=sample["target"],
                           prediction=sample["filtered_resps"], score=score)
                if error:
                    overflows[name] = overflows.get(name, 0) + 1
                    row.update(prediction=[], error=error)
                    if name == "mmmu":
                        score["parsed_pred"] = []
                    else:
                        score.update(pred="", is_correct=False)
                        if "pred_parsed" in score:
                            score["pred_parsed"] = None
                print(json.dumps(row, ensure_ascii=False), file=stream)
            if name == "cv_bench":
                for metric, (accuracy, count) in cv_bench_scores(samples).items():
                    metrics[metric] = accuracy
                    counts[metric] = count
            else:
                metrics[name] = result["results"][task][f"{name}_acc,none"]
                if name in overflows:
                    scores = [sample[f"{name}_acc"] for sample in samples]
                    if name == "mmmu":
                        from lmms_eval.tasks.mmmu.utils import mmmu_aggregate_results as aggregate
                    else:
                        from lmms_eval.tasks.erqa.utils import erqa_aggregate_results as aggregate
                    metrics[name] = aggregate(scores)
                counts[name] = len(samples)

    summary = dict(model=model, accuracy=metrics, counts=counts, context_overflows=overflows, lmms_eval=version("lmms-eval"))
    if checkpoint := os.environ.get("WM_EVAL_CHECKPOINT"):
        summary["checkpoint"] = checkpoint
    tmp = output / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    predictions.replace(output / "predictions.jsonl")
    tmp.replace(output / "summary.json")


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, help="Local parquet directories named mmmu, erqa and cv_bench")
    args = parser.parse_args(argv)
    if args.concurrency < 1 or "," in args.model or "," in args.base_url:
        parser.error("Expected positive concurrency and comma-free model and endpoint names")
    # Inference runs on the server. Keep the HTTP scoring client off training GPUs.
    os.environ["ACCELERATE_USE_CPU"] = "true"
    from lmms_eval.evaluator import simple_evaluate

    tasks = []
    for name in args.tasks:
        if args.data_dir is None:
            tasks.append(TASKS[name])
        else:
            dataset = args.data_dir / name
            if not dataset.is_dir():
                parser.error(f"Missing benchmark dataset: {dataset}")
            tasks.append({"task": TASKS[name], "dataset_path": str(dataset.resolve())})
    os.environ["OPENAI_API_KEY"] = os.environ.get("WM_VQA_API_KEY", "EMPTY")
    result = simple_evaluate(
        model="openai",
        model_args=(f"model_version={args.model},base_url={args.base_url},"
                    f"num_concurrent={args.concurrency},httpx_trust_env=false,timeout=300,"
                    "enable_thinking_kwarg=false,strict_generation=true,preserve_blank_content=true"),
        tasks=tasks,
        gen_kwargs="temperature=0", log_samples=True, bootstrap_iters=0,
    )
    save_results(result, args.tasks, args.out_dir, args.model)
    return 0
