"""Build a frozen Nero model and generated RUA program or validate one without refitting."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

from tools.sim import nero_records as data
from tools.sim.nero_eval import evaluate, select_context
from wmllm.agent.rua.nero import learn, render
from wmllm.env.kinematics import PROFILES, asset_sha256, digest
from wmllm.env.nero_twin import URDF, fit_servo
from wmllm.real2sim import dataset_dir

RECIPE = PROFILES.parent / "nero_lab.json"
ROOT = Path(__file__).resolve().parents[2]


def versions():
    import av
    import numpy
    import scipy

    files = [
        "wmllm/env/nero_twin.py",
        "configs/real2sim/robots/nero_dual.urdf",
        *[f"wmllm/agent/rua/{name}.py" for name in ("nero", "driver", "contracts", "tools")],
        *[f"tools/sim/nero_{name}.py" for name in ("eval", "records", "lab")],
    ]
    return {
        "files": {name: asset_sha256(ROOT / name) for name in files},
        "libraries": {"numpy": numpy.__version__, "scipy": scipy.__version__, "av": av.__version__},
    }


def save(path, obj):
    path.write_text(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf8",
    )


def build(root, recipe):
    split = data.partition(data.inventory(root), recipe)
    records = [data.read(root, row, recipe["simplified_head_exports"]) for row in split["train"]]
    bundle = {
        "schema": "nero_lab_v1",
        "recipe": recipe,
        "split": split,
        "versions": versions(),
        "training": {r.episode: {"score": r.score, "inputs": r.evidence} for r in records},
        "servo": fit_servo(records, recipe["command_history"]),
        "tasks": learn(records, recipe),
    }
    return bundle


def frozen(folder):
    for name in ("bundle.json", "identity.json", "policy.py"):
        file = folder / name
        if not file.is_file() or file.resolve() != file:
            raise ValueError("Incomplete or indirect Nero build")
    bundle = json.loads((folder / "bundle.json").read_bytes())
    meta = json.loads((folder / "identity.json").read_bytes())
    if (
        bundle.get("schema") != "nero_lab_v1"
        or digest(bundle) != meta["version"]
        or bundle["versions"] != versions()
        or (folder / "policy.py").read_bytes() != render(bundle["tasks"]).encode()
    ):
        raise ValueError("Frozen build, generated code or runtime has changed")
    return bundle


def hardware_evidence(records, version):
    """Only count external, version-attributed, explicitly judged runs."""
    attributed = [r for r in records if r.policy_version == version]
    judged = [r for r in attributed if r.success is not None]
    return {
        "attributed": len(attributed),
        "judged": len(judged),
        "successes": sum(r.success for r in judged),
        "outcomes": {r.episode: r.success for r in judged},
    }


def experience(bundle, report):
    tasks = {}
    for k, task in bundle["tasks"].items():
        tasks[k] = {
            "examples": len(task["examples"]),
            "stages": [{"name": name, "ticks": task["skills"][name]["ticks"]} for name in task["order"]],
        }
    return {
        "version": report["version"],
        "fold": report["fold"],
        "tasks": tasks,
        "p95": report["p95"],
        "hardware": report["hardware"],
        "excluded_from_skills": [
            name
            for name, r in bundle["training"].items()
            if (r["score"] or 0) < bundle["recipe"]["minimum_skill_score"]
        ],
        "selection": bundle["selection"],
        "errors": report["stages"],
        "checks": report["checks"],
        "limits": report["limits"],
        "scope": "Offline servo and flange imitation only. No task success or hardware clearance.",
    }


def notes(report):
    m = report["p95"]
    lines = [
        "# Nero 训练与复核记录",
        "",
        f"版本 `{report['version']}`，评估组 `{report['fold']}`，共 {len(report['episodes'])} 条实录。",
        "",
        "## 仿真与策略分开验收",
        "",
        f"直接使用控制指令的法兰位置 P95 为 {m['direct']['flange_mm']:.2f} mm，带延迟和限速的仿真为 {m['twin']['flange_mm']:.2f} mm。",
        f"策略按分段对齐后为 {m['policy']['flange_mm']:.2f} mm，按原始时钟对照为 {m['clock']['flange_mm']:.2f} mm。",
        "两臂各自使用基座坐标。记录分数不能替代策略执行结果。当前无杯体碰撞、夹持或米粒模型。",
        "",
    ]
    for name, title in (("twin", "响应仿真"), ("policy", "策略模仿")):
        failed = [k for k, v in report["checks"][name].items() if not v]
        lines.append(
            f"- {title}" + ("未达标，超限项为 " + "、".join(failed) if failed else "满足本次离线阈值")
        )
    lines += [
        "",
        "## 可复用的选择依据",
        "",
        "从原始指令拟合响应。按任务顺序和首帧颜色分布检索示教，在开发集上选择逐条法兰位置 P95 均值最低的颜色权重。",
    ]
    for key, t in report["selection"].items():
        lines.append(
            f"- {key} 杯选用 {t['chosen']['color_weight']}，开发集均值 {t['chosen']['mean_p95_mm']:.2f} mm"
        )
    lines += [
        "",
        "## 优先复核的分段",
        "",
        "| 分段 | 各条 P95 中位数 mm | 最差样例 | 该样例 P95 mm |",
        "|---|---:|---|---:|",
    ]
    for s in report["stages"]:
        lines.append(f"| {s['stage']} | {s['median_mm']:.1f} | {s['episode']} | {s['worst_mm']:.1f} |")
    return "\n".join(lines) + "\n"


def publish(folder, bundle, report):
    (folder / "EXPERIENCE.md").write_text(notes(report), encoding="utf-8")
    save(folder / "identity.json", {"version": report["version"]})
    save(folder / "bundle.json", bundle)
    (folder / "policy.py").write_bytes(render(bundle["tasks"]).encode())
    save(folder / "split.json", bundle["split"])
    save(folder / "report.json", report)
    save(folder / "experience.json", experience(bundle, report))
    with zipfile.ZipFile(folder / "nero.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in (
            "policy.py",
            "bundle.json",
            "identity.json",
            "split.json",
            "report.json",
            "experience.json",
        ):
            archive.write(folder / name, name)
        archive.write(folder / "EXPERIENCE.md", "EXPERIENCE.md")
        archive.write(URDF, URDF.name)
    fold = report["fold"]
    label = {"dev": "构建 · 开发集", "test": "冻结测试", "reserve": "预留集复核", "fresh": "新增实录"}[fold]
    save(
        folder / "replay.json",
        {
            "label": f"Nero · {label} · {report['version'][:10]} · {report['mode']}",
            "mode": "nero",
            "fold": fold,
            "version": report["version"],
            "report": digest(report),
            "archive": asset_sha256(folder / "nero.zip"),
        },
    )


def run(args):
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("Use an empty output directory. Frozen runs are immutable.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = (args.root or dataset_dir({"dataset": "collected_data"}) / "nero_collect_data/replay").resolve()
    if args.stage == "build":
        bundle = build(root, json.loads(RECIPE.read_bytes()))
        fold = "dev"
    else:
        bundle = frozen(Path(os.path.abspath(args.bundle)))
        fold = args.stage
    split = bundle["split"]
    if fold == "fresh":
        rows = data.inventory(root)
        data.independent(rows, split)
        exports = {}
    else:
        if data.partition(data.inventory(root), bundle["recipe"]) != split:
            raise ValueError("Recording inventory has changed since training")
        rows = split[fold]
        exports = bundle["recipe"]["simplified_head_exports"]
    records = [data.read(root, row, exports) for row in rows]
    seen = {r["inputs"]["telemetry"] for r in bundle["training"].values()}
    if any(r.evidence["telemetry"] in seen for r in records):
        raise ValueError("Validation contains duplicated training telemetry")
    if fold == "dev":
        bundle["selection"] = select_context(bundle, records, args.execution_mode)
        bundle["dev_mode"] = args.execution_mode
        bundle["development"] = {r.episode: r.evidence for r in records}
    else:
        dev_telemetry = {d["telemetry"] for d in bundle["development"].values()}
        if any(r.evidence["telemetry"] in dev_telemetry for r in records):
            raise ValueError("Validation contains duplicated development telemetry")
    report = evaluate(bundle, records, args.execution_mode)
    report.update(
        fold=fold,
        version=digest(bundle),
        selection=bundle["selection"],
        counts={k: len(v) for k, v in split.items()},
        groups=len({r["source"] for r in rows}),
        evaluated=rows,
        skills={k: len(t["examples"]) for k, t in bundle["tasks"].items()},
    )
    report["hardware"] = hardware_evidence(records, report["version"]) if fold == "fresh" else None
    report["status"] = {k: all(checks.values()) for k, checks in report["checks"].items()}
    publish(args.out_dir, bundle, report)
    return {
        k: report[k]
        for k in ("version", "fold", "counts", "skills", "transitions", "steps", "p95", "checks", "hardware")
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "test", "reserve", "fresh"])
    parser.add_argument("--bundle", type=Path, help="Frozen build directory")
    parser.add_argument("--root", type=Path, help="Recorder root containing <episode>/meta.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--execution-mode", choices=["rua-sim", "rua-clean"], default="rua-sim")
    args = parser.parse_args(argv)
    if (args.stage == "build") != (args.bundle is None) or (args.stage == "fresh" and not args.root):
        parser.error("Use --bundle for validation only. Fresh also requires a separate --root.")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
