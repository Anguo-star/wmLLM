"""Four-dimension checkpoint comparison report generator (`compare.py`).

Aggregates `summary.json` outputs across:
1. FineART Real-Robot Offline Action Precision (`fineart_offline`: ADE mm, SO(3) deg, Grip F1)
2. World-State & Bimanual Counterfactual Rollout (`state_predict` & `bimanual_causal_benchmark`)
3. Closed-Loop Physics Execution (`sim_closed_loop` on `RoboTwin 2.0` / Remote)
4. General Multimodal Anti-Forgetting (`vqa_guard`)

Outputs `comparison.json`, `comparison.md`, and a standalone visual `comparison.html`.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("fineart_ade_mm", "FineART ADE (mm) ↓", False),
    ("fineart_rot_deg", "FineART Rot (deg) ↓", False),
    ("fineart_grip_f1", "FineART Grip F1 ↑", True),
    ("predict_contrast_acc", "Contrastive Fork Acc ↑", True),
    ("bimanual_oneshot_sr", "Bimanual 1-Shot SR ↑", True),
    ("sim_closed_loop_sr", "RoboTwin Closed-Loop SR ↑", True),
    ("vqa_guard_acc", "VQA Guard Acc ↑", True),
)


def _discover_summary_files(spec_val: str) -> list[Path]:
    files: list[Path] = []
    for part in spec_val.split(","):
        p = Path(part.strip()).resolve()
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            # Discover non-clobbering `<suite>_summary.json` files first, then nested `summary.json`, then top-level `summary.json`.
            for sub in sorted(p.rglob("*_summary.json")):
                if sub.name == "combined_summary.json":
                    continue
                if sub not in files:
                    files.append(sub)
            for sub in sorted(p.rglob("summary.json")):
                if sub != (p / "summary.json") and sub not in files:
                    files.append(sub)
            if (p / "summary.json").is_file() and (p / "summary.json") not in files:
                files.append(p / "summary.json")
    return files


def _extract_metrics_from_summaries(files: list[Path]) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {col_id: None for col_id, _, _ in COLUMNS}
    for fpath in files:
        data = json.loads(fpath.read_text(encoding="utf-8"))
        suite = data.get("suite")
        overall = data.get("overall") or {}

        # 1) FineART offline action evaluator
        if "chunk_pos_ade_mm" in overall:
            ade = overall["chunk_pos_ade_mm"]
            metrics["fineart_ade_mm"] = float(ade["mean"]) if isinstance(ade, dict) else float(ade)
            rot = overall.get("chunk_rot_so3_ade_deg")
            if rot is not None:
                metrics["fineart_rot_deg"] = float(rot["mean"]) if isinstance(rot, dict) else float(rot)
            if "grip_action_macro_f1" in overall and overall["grip_action_macro_f1"] is not None:
                metrics["fineart_grip_f1"] = float(overall["grip_action_macro_f1"])

        # 2) World-state & counterfactual prediction
        if suite == "state_predict" or "predict" in data:
            pred = data.get("predict") or {}
            if pred.get("pairwise_fork_contrast_accuracy") is not None:
                metrics["predict_contrast_acc"] = float(pred["pairwise_fork_contrast_accuracy"])
            elif pred.get("outcome_accuracy") is not None:
                metrics["predict_contrast_acc"] = float(pred["outcome_accuracy"])

        if suite == "bimanual_causal_benchmark" or "one_shot_success_rate" in overall:
            metrics["bimanual_oneshot_sr"] = float(overall["one_shot_success_rate"])

        # 3) Closed-loop simulator (`RoboTwin 2.0` / `bimanual_code` / Remote)
        cl_src = overall if ("success_rate" in overall and "turn_error_rate" in overall) else data
        if "success_rate" in cl_src and ("turn_error_rate" in cl_src or suite == "sim_closed_loop"):
            metrics["sim_closed_loop_sr"] = float(cl_src["success_rate"])

        # 4) VQA anti-forgetting guard
        if suite == "vqa_guard" or ("accuracy" in overall and "nonempty_rate" in overall):
            metrics["vqa_guard_acc"] = float(overall["accuracy"])

    return metrics


def _fmt_val(val: float | None, delta: float | None = None) -> str:
    if val is None:
        return "—"
    base = f"{val:.4f}" if val <= 1.0 else f"{val:.2f}"
    if delta is None or abs(delta) < 1e-6:
        return base
    d_str = f"{delta:+.4f}" if abs(val) <= 1.0 else f"{delta:+.2f}"
    return f"{base} ({d_str})"


def render_comparison_markdown(rows: list[dict[str, Any]]) -> str:
    headers = ["Run / Route"] + [label for _, label, _ in COLUMNS]
    lines = [
        "# wmLLM Four-Dimension Checkpoint Comparison",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        cells = [f"**{r['label']}**"]
        for col_id, _, _ in COLUMNS:
            cells.append(_fmt_val(r["metrics"].get(col_id), r["deltas_vs_baseline"].get(col_id)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_comparison_html(rows: list[dict[str, Any]], *, baseline_label: str | None = None) -> str:
    base_lbl = baseline_label if baseline_label is not None else (rows[0]["label"] if rows else "")
    th_html = "".join(f"<th>{html.escape(label)}</th>" for _, label, _ in COLUMNS)
    tr_list: list[str] = []
    for r in rows:
        is_base = r["label"] == base_lbl
        base_badge = ' <span class="tag">Baseline</span>' if is_base else ""
        tds = [f"<td><strong>{html.escape(r['label'])}</strong>{base_badge}</td>"]
        for col_id, _, higher_better in COLUMNS:
            v = r["metrics"].get(col_id)
            d = r["deltas_vs_baseline"].get(col_id)
            cls = ""
            if not is_base and d is not None and abs(d) > 1e-6:
                good = (d > 0) if higher_better else (d < 0)
                cls = ' class="good"' if good else ' class="warn"'
            tds.append(f"<td{cls}>{html.escape(_fmt_val(v, None if is_base else d))}</td>")
        tr_list.append("<tr>" + "".join(tds) + "</tr>")

    body_rows = "\n".join(tr_list)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>wmLLM 四维评测对比总表</title>
<style>
body{{font:15px/1.65 system-ui,-apple-system,sans-serif;background:#f2f6f9;color:#102a43;margin:0;padding:36px}}
.wrap{{max-width:1200px;margin:auto;background:#fff;border:1px solid #dbe4ec;border-radius:14px;padding:28px}}
h1{{margin:0 0 8px;font-size:24px}}p{{color:#526579;margin:0 0 20px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th{{background:#eef4f7;color:#526579;text-align:left;padding:12px}}
td{{padding:12px;border-bottom:1px solid #dbe4ec;font-variant-numeric:tabular-nums}}
td.good{{color:#156947;font-weight:600;background:#edf8f2}}
td.warn{{color:#a85712;background:#fdf6ee}}
.tag{{display:inline-block;margin-left:6px;padding:1px 8px;border-radius:99px;font-size:11px;background:#d9eff0;color:#075e60}}
</style></head><body><div class="wrap">
<h1>wmLLM 多路线 / Checkpoint 四维客观评测对比总表</h1>
<p>覆盖真机离线动作精度（FineART）、同图反事实因果推演、无头/RoboTwin 闭环成功率与通用 VQA 防遗忘。</p>
<table><thead><tr><th>模型 / 技术路线</th>{th_html}</tr></thead>
<tbody>{body_rows}</tbody></table></div></body></html>
"""


def compare_checkpoints(
    run_specs: list[tuple[str, str]],
    *,
    baseline: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare `[(label, path_or_csv_paths), ...]` across all 4 evaluation dimensions."""
    if not run_specs:
        raise ValueError("compare_checkpoints requires at least one `--run <label>=<path>`")

    raw_items: list[dict[str, Any]] = []
    for label, spec_val in run_specs:
        files = _discover_summary_files(spec_val)
        metrics = _extract_metrics_from_summaries(files)
        raw_items.append(
            {
                "label": label,
                "summary_files": [str(f) for f in files],
                "metrics": metrics,
            }
        )

    base_label = baseline if baseline is not None else raw_items[0]["label"]
    base_entry = next((x for x in raw_items if x["label"] == base_label), raw_items[0])
    base_label = str(base_entry["label"])
    baseline_metrics: dict[str, float | None] = base_entry["metrics"]

    parsed_rows: list[dict[str, Any]] = []
    for item in raw_items:
        metrics = item["metrics"]
        deltas: dict[str, float | None] = {}
        for col_id, _, _ in COLUMNS:
            cur = metrics.get(col_id)
            base = baseline_metrics.get(col_id)
            deltas[col_id] = (
                None
                if (item["label"] == base_label or cur is None or base is None)
                else round(cur - base, 4)
            )
        parsed_rows.append(
            {
                **item,
                "deltas_vs_baseline": deltas,
            }
        )

    report = {
        "suite": "compare",
        "baseline": base_label,
        "runs": parsed_rows,
    }
    md_txt = render_comparison_markdown(parsed_rows)
    html_txt = render_comparison_html(parsed_rows, baseline_label=base_label)

    if out_dir is not None:
        dst = Path(out_dir).resolve()
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (dst / "comparison.md").write_text(md_txt, encoding="utf-8")
        (dst / "comparison.html").write_text(html_txt, encoding="utf-8")

    return {"report": report, "markdown": md_txt}


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    ap.add_argument(
        "--run",
        action="append",
        default=[],
        help="Run specification `<label>=<eval_dir_or_comma_separated_summary_jsons>`",
    )
    ap.add_argument(
        "--baseline",
        default=None,
        help="Baseline run label OR `<label>=<eval_dir>` specification (defaults to first --run)",
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    specs: list[tuple[str, str]] = []
    baseline_label: str | None = args.baseline
    if args.baseline and "=" in args.baseline:
        b_lbl, b_val = args.baseline.split("=", 1)
        baseline_label = b_lbl.strip()
        specs.append((baseline_label, b_val.strip()))

    for item in args.run:
        if "=" not in item:
            ap.error(f"Expected `--run <label>=<path>`, got {item!r}")
        lbl, val = item.split("=", 1)
        specs.append((lbl.strip(), val.strip()))

    if not specs:
        ap.error("At least one `--run <label>=<path>` (or `--baseline <label>=<path>`) is required")

    res = compare_checkpoints(specs, baseline=baseline_label, out_dir=args.out_dir)
    print(res["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
