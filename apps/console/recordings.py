"""Console adapter for the Real2Sim CLI. Data paths come from local configuration."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import yaml

from wmllm.api.types import TaskSpec
from wmllm.env.kinematics import PROFILES, digest
from wmllm.real2sim import dataset_dir

ROOT = Path(__file__).resolve().parents[2]


def _profiles():
    return Path(os.getenv("WM_REAL2SIM_PROFILES") or PROFILES).resolve()


def _scenes():
    root = Path(
        os.getenv("WM_REAL2SIM_SCENES") or ROOT / "examples/real2sim"
    ).resolve()
    return {
        p.parent.relative_to(root).as_posix(): p
        for p in sorted(root.rglob("scene.yaml"))
        if p.resolve() == p
        and p.with_name("observation.json").is_file()
        and not p.with_name("observation.json").is_symlink()
    }


def sources():
    profiles = json.loads(_profiles().read_bytes())
    result = {}
    for key, spec in profiles["sources"].items():
        path = dataset_dir(spec)
        default = spec.get("subset")
        choices = [""]
        if default is not None:
            choices = sorted(
                p.parent.parent.name
                for p in path.glob("*/meta/info.json")
                if not p.parent.parent.name.startswith((".", "-"))
            )
            choices.sort(key=lambda k: k != default)
        robot = spec["robot"]
        result[key] = {
            "name": spec.get("title") or Path(spec["dataset"]).name,
            "robot": robot,
            "arms": list(profiles["robots"][robot]["arms"]),
            "layout": spec["layout"],
            "reference": bool(spec.get("reference")),
            "subsets": [
                k
                for k in choices
                if (path / k / "meta/info.json").is_file()
                and (path / k / "meta/episodes").exists()
            ],
        }
    return result


def _audits():
    # Only recipes supported by the existing paired replay evaluator.
    root = Path(os.getenv("WM_REAL2SIM_AUDITS") or ROOT / "configs/headless").resolve()
    result = {}
    for path in sorted(root.rglob("*.yaml")):
        if path.resolve() != path:
            continue
        try:
            spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, yaml.YAMLError):
            continue
        data = spec.get("dataset") if isinstance(spec, dict) else None
        if (
            isinstance(data, dict)
            and data.get("mode") == "real_lerobot_replay"
            and data.get("frame_indices")
        ):
            result[path.relative_to(root).as_posix()] = path
    return result


def catalog(root):
    history = {}
    for f in sorted(root.resolve().glob("*/replay.json"), reverse=True):
        if f.resolve() != f:
            continue
        try:
            history[f.parent.name] = json.loads(f.read_bytes())["label"]
        except (KeyError, OSError, ValueError, TypeError):
            continue
    return {
        "sources": sources(),
        "scenes": list(_scenes()),
        "audits": list(_audits()),
        "history": history,
    }


def plan(data):
    """No CLI arguments, filesystem paths or environment overrides from HTTP."""
    if data.get("mode") == "audit":
        key = data.get("scene")
        path = _audits().get(key) if isinstance(key, str) else None
        if not path:
            raise ValueError("请选择带参考轨迹的回放配置")
        return {"label": key, "args": ["audit", "--spec", str(path)]}
    if data.get("mode") == "observe":
        key = data.get("scene")
        path = _scenes().get(key) if isinstance(key, str) else None
        if not path:
            raise ValueError("请选择有对应观测的场景")
        return {
            "label": key,
            "args": [
                "observe",
                "--scene",
                str(path),
                "--observation",
                str(path.with_name("observation.json")),
            ],
        }
    if data.get("mode") != "sample":
        raise ValueError("请选择回放或初始化")
    key, part = data.get("dataset"), data.get("subset", "")
    item = sources().get(key) if isinstance(key, str) else None
    if not item or not isinstance(part, str) or part not in item["subsets"]:
        raise ValueError("数据源或分区不可用，请检查本地数据目录")
    args = ["sample", "--trace", "--profiles", str(_profiles()), "--source", key]
    spec = json.loads(_profiles().read_bytes())["sources"][key]
    args.extend(["--root", str((dataset_dir(spec) / part).resolve())])
    for name in ("episode", "frame", "count"):
        n = data.get(name)
        if type(n) is not int or n < 0 or (name == "count" and not 1 <= n <= 1000):
            raise ValueError("轨迹和起始帧须为非负整数，界面每次回放 1 至 1000 帧")
        args.extend(["--" + name, str(n)])
    label = f"{key}{'/' + part if part else ''} · EP {data['episode']} · {data['frame']} 起 {data['count']} 帧"
    return {"label": label, "args": args}


def run(job, path):
    proc = subprocess.run(
        [sys.executable, "-m", "wmllm.real2sim", *job["args"], "--out-dir", str(path)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode:
        detail = proc.stderr.strip().splitlines()
        raise ValueError(
            detail[-1][-390:] if detail else "Real2Sim 初始化失败，请检查数据和运行环境"
        )
    entry = {"label": job["label"], "mode": job["args"][0]}
    if entry["mode"] == "audit":
        entry["report"] = digest(json.loads((path / "audit.json").read_bytes()))
    else:
        entry["task"] = digest(json.loads((path / "task.jsonl").read_bytes()))
        if entry["mode"] == "sample":
            entry["trace"] = digest(
                [
                    json.loads((path / f).read_bytes())
                    for f in ("check.json", "trace.json")
                ]
            )
        elif (path / "initial_contacts.json").is_file():
            entry["contacts"] = json.loads(
                (path / "initial_contacts.json").read_bytes()
            )
    (path / "replay.json").write_text(json.dumps(entry), encoding="utf-8")
    return {"status": "completed", "replay": path.name}


def _read(root, key):
    if (
        not isinstance(key, str)
        or not key
        or Path(key).name != key
        or key in (".", "..")
    ):
        raise ValueError("请重新选择记录")
    folder = root.resolve() / key

    def read(name):
        p = folder / name
        if p.resolve() != p or not p.is_file():
            raise ValueError("记录不完整，请重新生成")
        return json.loads(p.read_bytes())

    meta = read("replay.json")
    if meta["mode"] == "audit":
        return meta, None, read
    raw = read("task.jsonl")
    if meta["task"] != digest(raw):
        raise ValueError("任务已变化，请重新生成")
    task = TaskSpec.from_dict(raw)
    model = read("model.json")
    version = model.pop("version")
    if version != task.metadata["model_version"] or digest(model) != version:
        raise ValueError("模型版本与任务不符，请重新生成")
    if "contacts" in meta and read("initial_contacts.json") != meta["contacts"]:
        raise ValueError("接触记录已变化，请重新生成")
    return meta, task, read


def _visual(task):
    from wmllm.workflow.native import stations

    opts = task.init_kwargs
    # The headless binding can have zero views. Render these only for the UI.
    cameras = opts.get("cameras") or opts.get("scene", {}).get("cameras")
    if not stations.uses_rpc(task) or not cameras:
        return None
    return replace(
        task,
        init_kwargs=dict(opts, cameras=cameras, render_init=True, render_steps=True),
    )


def result(root, key):
    meta, task, read = _read(root, key)
    if meta["mode"] == "audit":
        report = read("audit.json")
        if digest(report) != meta["report"]:
            raise ValueError("核验结果已变化，请重新生成")
        return dict(
            meta,
            path=str(root / key),
            audit={
                k: {
                    "summary": m["summary"],
                    "checks": m["checks"],
                    "fidelity": m["real_fidelity"],
                    "version": m["model_version"],
                }
                for k, m in report.items()
            },
        )
    item = dict(
        meta,
        path=str(root / key),
        version=task.metadata["model_version"],
        backend=task.env_name,
    )
    if meta["mode"] == "sample":
        check, track = read("check.json"), read("trace.json")
        if (
            digest([check, track]) != meta.get("trace")
            or not track
            or check["frames"] != len(track)
        ):
            raise ValueError("回放轨迹与记录不一致，请重新生成")
        return dict(item, check=check, track=track)
    visual = _visual(task)
    return dict(
        item,
        instruction=task.instruction,
        views=visual.init_kwargs["cameras"] if visual else [],
        robot=task.init_kwargs["robot"]["profile_id"],
        objects=[
            o["name"] for o in task.init_kwargs.get("scene", {}).get("objects", [])
        ],
    )


def activate(production, key):
    from wmllm.workflow.native import stations
    from wmllm.workflow.native.episode import policies

    meta, task, _ = _read(production.root, key)
    visual = _visual(task) if meta["mode"] == "observe" else None
    if not visual:
        raise ValueError("该回放没有可交互的画面")
    scene = "real2sim/" + meta["task"][:20]
    production.tasks[scene] = visual
    cfg = production.catalog
    cfg["scenes"][scene] = visual.instruction
    cfg["scene_info"][scene] = dict(
        stations.scene_info(visual), group="Real2Sim", name=meta["label"]
    )
    cfg["policies"][scene] = policies(visual)
    return {"scene": scene, "config": cfg}
