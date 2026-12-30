"""Rank-zero snapshots for a recipe, with one row per benchmark in declaration order."""

import os
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from html import escape

from . import execution, manifest, recipe_layout, registry, results
from .models import enable_thinking
from .recording import safe_name
from .types import RECORDING, wire


def recipe_dir(run_key):
    return results.root() / "recipes" / safe_name(run_key)


def report_dir(options):
    if options.layout == "named":
        return recipe_layout.named_dir(options)
    return recipe_dir(options.run_id or options.run_key)


def expected_count(request):
    if key := request.get("manifest"):
        return manifest.spec(key).count
    if request.get("all"):
        count = registry.protocol(request["benchmark"], request.get("protocol")).count
        if count:
            return count * (request.get("episodes") or 1)
    return None


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _highlights(summary):
    if summary.get("metric") != "success_rate" or not summary.get("run_id"):
        return {}
    samples = results.root() / summary["benchmark"] / summary["run_id"] / "samples.jsonl"
    groups = defaultdict(list)
    if samples.is_file():
        for row in results.records(samples):
            if group := row.get("source_group"):
                groups[group].append(row["correct"])
    rates = sorted((sum(values) / len(values), key) for key, values in groups.items())
    if len(rates) < 2 or rates[0][0] == rates[-1][0]:
        return {}
    return {
        label: {"task": task, "score": score}
        for label, (score, task) in (("Top", rates[-1]), ("Bottom", rates[0]))
    }


def _cell(value):
    return (
        escape(" ".join(str(value).split()), quote=False)
        .replace("|", "&#124;")
        .replace("`", "&#96;")
    )


def _score(value, unit="fraction"):
    if value is None:
        return "—"
    return f"{value:.2%}" if unit == "fraction" else f"{value:.2f} {unit}"


def _breakdown(row, summary):
    parts = summary.get("breakdown") or {}
    labels = [
        f"{label} {_score(parts[key])}"
        for key, label in (("cv_bench_2d", "2D"), ("cv_bench_3d", "3D"))
        if key in parts
    ]
    for label, entry in row.get("highlights", {}).items():
        labels.append(f"{label} {entry['task']} {_score(entry['score'])}")
    return " · ".join(labels) or "—"


def markdown(snapshot):
    serving, recording = snapshot["serving"], snapshot["recording"]
    thinking = snapshot["enable_thinking"]
    thinking = "model default" if thinking is None else str(thinking).lower()
    if any(row["request"].get("model_protocol") == "eef_delta_cm_rad_v1" for row in snapshot["items"]):
        thinking += " (V4 robot control uses the trained thinking prefix)"
    elif any(row["request"].get("model_protocol") == "eef_delta_cm_rad_v2" for row in snapshot["items"]):
        thinking += " (V5 robot control uses unified non-thinking compact JSON)"
    elif any(row["request"].get("model_protocol") == "eef_delta_cm_rad_v3" for row in snapshot["items"]):
        thinking += " (V6 robot control uses Fast single-step compact JSON)"
    elif any(row["request"].get("model_protocol") == "eef_delta_cm_rad_v4" for row in snapshot["items"]):
        thinking += " (V7 robot control uses adaptive 1–4 step cm/rad actions)"
    elif any(row["request"].get("protocol") == "nanoastra" for row in snapshot["items"]):
        thinking += " (nanoAstra always off)"
    lines = [
        "# Evaluation summary",
        "",
        f"**{snapshot['status'].title()}** · Started {snapshot['started_at']} · Updated {snapshot['updated_at']} (UTC)",
        "",
        f"- Model **{_cell(snapshot['model_name'])}** · Checkpoint `{_cell(snapshot['checkpoint'] or '—')}`",
        f"- run_key `{_cell(snapshot['run_key'])}` · Nodes {snapshot['nnodes']} · enable_thinking {thinking}",
        "- Serving " + " / ".join(f"{k} {_cell(v or '—')}" for k, v in serving.items()),
        "- Recording "
        + " / ".join(
            f"{k.removeprefix('save_').title()} {str(v).lower()}" for k, v in recording.items()
        ),
        "",
    ]
    if "failure" in snapshot:
        lines.extend([f"**Reason** {_cell(snapshot['failure']['error'])}", ""])
    lines.extend(
        [
            "| Benchmark | Protocol / Manifest | Status | Primary metric | Score | Breakdown | Completed / Expected | Duration | Artifacts |",
            "|---|---|---|---|---:|---|---:|---:|---|",
        ]
    )
    for row in snapshot["items"]:
        req, summary = row["request"], row.get("summary", {})
        protocol = " / ".join(str(req[k]) for k in ("protocol", "manifest", "config") if req.get(k))
        if req.get("model_protocol", "native") != "native":
            protocol += " / " + req["model_protocol"]
        seconds = row.get("duration_seconds")
        status = row["status"].title()
        if row["status"] == "skipped":
            status += " · " + row["failure"]["error"]
        cells = [
            req["benchmark"],
            protocol,
            status,
            summary.get("metric", "—"),
            _score(summary.get("score"), summary.get("unit", "fraction")),
            _breakdown(row, summary),
            f"{row['completed']} / {row['expected'] or '—'}",
            f"{seconds:.1f}s" if seconds is not None else "—",
        ]
        link = "—"
        if row.get("artifacts"):
            label = row["artifacts"].rstrip("/").split("/")[-1]
            link = f"[{label}]({row['artifacts']})"
        lines.append("| " + " | ".join(map(_cell, cells)) + f" | {link} |")
    return "\n".join(lines) + "\n"


class RecipeSummary:
    def __init__(self, path, items, options):
        self.path = path
        self.options = options
        self.index = None
        self.started = None
        self.snapshot = {
            "run_key": options.run_id or options.run_key,
            "model_name": items[0][0].get("model") or os.getenv("MODEL", "—"),
            "checkpoint": options.checkpoint_identity or os.getenv("MODEL_DIR"),
            "nnodes": options.nnodes,
            "enable_thinking": enable_thinking(),
            "serving": {
                "backend": os.getenv("BACKEND"),
                "serve_mode": os.getenv("SERVE_MODE"),
                "tp": int(os.environ["TP"]) if os.getenv("TP") else None,
                "mem_fraction": float(os.environ["MEM_FRACTION"])
                if os.getenv("MEM_FRACTION")
                else None,
            },
            "recording": {k: items[0][0][k] for k in RECORDING},
            "started_at": _utc(),
            "status": "running",
            "items": [
                {
                    "request": req,
                    "on_unavailable": policy,
                    "status": "pending",
                    "expected": expected_count(req),
                    "completed": 0,
                }
                for req, policy in items
            ],
        }
        if options.layout == "named":
            self.snapshot.update(
                name=options.name, iter=options.iter, checkpoint=options.checkpoint,
                checkpoint_identity=options.checkpoint_identity,
            )

    def publish(self):
        recipe_layout.check_identity(self.path, self.options)
        self.snapshot["updated_at"] = _utc()
        snapshot = wire(self.snapshot)
        results.atomic(self.path / "summary.json", snapshot)
        results.atomic_text(self.path / "summary.md", markdown(snapshot))
        self.last_write = time.monotonic()
        self.dirty = False

    def _log(self, index):
        """Only the leader owns a report. Keep stdout reserved for the CLI JSON result."""
        rows = self.snapshot["items"]
        row = rows[index]
        req = row["request"]
        name = "/".join(filter(None, (req["benchmark"], req.get("protocol"), req.get("config"))))
        done, total = row["completed"], row["expected"]
        seconds = row.get("duration_seconds", 0)
        status = row["status"]
        filled = min(20, 20 * done // total) if total else 0
        bar = "#" * filled + "-" * (20 - filled)
        line = (
            f"[wm-eval] {index + 1}/{len(rows)} {name} {status} "
            f"[{bar}] {done}/{total or '?'} · {seconds:.0f}s"
        )
        if seconds > 0 and done:
            line += f" · {done * 60 / seconds:.1f} samples/min"
            if status == "running" and total and done < total:
                line += f" · ETA {(total - done) * seconds / done / 60:.1f} min"
        if "failure" in row:
            line += f" · {row['failure']['code']}"
        if sys.stderr.isatty():
            # Clear the previous ETA when the line becomes shorter.
            line = "\r\033[K" + line
            print(line, end="" if status == "running" else "\n", file=sys.stderr, flush=True)
        else:
            print(line, file=sys.stderr, flush=True)

    def start(self, index, expected, run_id):
        self.index = index
        self.started = time.monotonic()
        row = self.snapshot["items"][index]
        row.update(status="running", expected=expected, started_at=_utc(), run_id=run_id)
        if self.options.layout == "named":
            recipe_layout.check_identity(self.path, self.options)
            recipe_layout.link_task(self.path, index, row)
        else:
            row["artifacts"] = f"../../{row['request']['benchmark']}/{run_id}/"
        self.publish()
        self._log(index)

    def progress(self, completed):
        row = self.snapshot["items"][self.index]
        now = time.monotonic()
        if completed > row["completed"]:
            row.update(completed=completed, duration_seconds=now - self.started)
            self._log(self.index)
            self.dirty = True
        # Only throttle the JSON/Markdown writes to shared storage.
        if self.dirty and now - self.last_write >= 2:
            self.publish()

    def finish_item(self, index, item):
        row = self.snapshot["items"][index]
        row.update(item)
        if "summary" in item:
            result = item["summary"]
            row.update(
                completed=result.get("completed", row["completed"]),
                expected=result.get("expected", row["expected"]),
                highlights=_highlights(result),
                duration_seconds=time.monotonic() - self.started,
            )
        else:
            row["failure"] = _failure(item["failure"])
            if self.started is not None:
                row["duration_seconds"] = time.monotonic() - self.started
        self._log(index)
        self.index = None
        self.started = None
        self.publish()

    def fail(self, exc):
        index = getattr(exc, "details", {}).get("item", self.index)
        row = self.snapshot["items"][index] if index is not None else None
        # A deferred item error has already been published. A cancelled child in this
        # mode failed its item, while the rest of the recipe ran to completion.
        if row and row["status"] == "failed":
            self.snapshot.update(status="failed", failure=row["failure"])
            self.publish()
            return
        cancelled = isinstance(exc, KeyboardInterrupt) or getattr(exc, "code", None) == "CANCELLED"
        status = "cancelled" if cancelled else "failed"
        failure = _failure(
            {"error": str(exc) or status, "code": getattr(exc, "code", status.upper())}
        )
        self.snapshot.update(status=status, failure=failure)
        if row and row["status"] in ("pending", "running"):
            row.update(status=status, failure=failure)
            if self.started is not None:
                row["duration_seconds"] = time.monotonic() - self.started
            self._log(index)
        self.publish()


def _failure(data):
    return {"code": data["code"], "error": " ".join(data["error"].split())[:300]}


@contextmanager
def publication(items, options, dry_run):
    if dry_run or options.node_rank:
        yield None
        return
    path = report_dir(options)
    if options.layout == "named":
        recipe_layout.check_identity(path, options, create=True)
    else:
        path.mkdir(parents=True, exist_ok=True)
    with execution.file_lock(path / ".lock"):
        report = RecipeSummary(path, items, options)
        report.publish()
        if options.layout == "named":
            recipe_layout.clear_task_links(path)
        try:
            yield report
        except BaseException as exc:
            report.fail(exc)
            raise
        else:
            report.snapshot["status"] = "completed"
            report.publish()
