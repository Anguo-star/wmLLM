"""Console adapter for the Real2Sim CLI. Data paths come from local configuration."""

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import yaml

from tools.sim import nero_rua
from wmllm.api.types import TaskSpec
from wmllm.env.kinematics import PROFILES, asset_sha256, digest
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


def _batches(root):
    """Expose only completed CLI batches below the same console output root."""
    for index in sorted(root.glob("*/index.json")):
        batch = index.parent
        if index.resolve() != index or not re.fullmatch(r"[\w-]+", batch.name):
            continue
        for subset in nero_rua.SUBSETS:
            for manifest in sorted((batch / subset).glob("ep[0-9][0-9][0-9]/replay.json")):
                if manifest.resolve() == manifest:
                    yield manifest


def catalog(root):
    history = {}
    builds = {}
    folds = {}
    root = root.resolve()
    for f in [*sorted(root.glob("*/replay.json"), reverse=True), *_batches(root)]:
        if f.resolve() != f:
            continue
        try:
            key = f.parent.relative_to(root).as_posix()
            entry = json.loads(f.read_bytes())
            history[key] = entry["label"]
            if entry.get("mode") == "nero" and entry.get("fold") == "dev":
                split = _pour_splits(f.parent)
                builds[key] = entry["label"]
                folds[key] = split
        except (KeyError, OSError, ValueError, TypeError):
            continue
    available = sources()
    subsets = {}
    if available.get("nero", {}).get("robot") == "nero_dual":
        path = dataset_dir(json.loads(_profiles().read_bytes())["sources"]["nero"])
        for part in available["nero"]["subsets"]:
            try:
                subsets[part] = {
                    "episodes": nero_rua.episodes(path / part),
                    "batch": part in nero_rua.SUBSETS,
                }
            except (OSError, KeyError, ValueError, TypeError) as exc:
                subsets[part] = {"error": f"请检查分段和评分。{exc}"}
    return {
        "sources": available,
        "nero": {"builds": builds, "folds": folds, "fresh": _fresh_root().is_dir()},
        "rua": {"modes": nero_rua.MODES, "subsets": subsets},
        "scenes": list(_scenes()),
        "audits": list(_audits()),
        "history": history,
    }


def _pour_splits(folder):
    split = json.loads(_nero_file(folder, "split.json").read_bytes())
    return {k: [row["episode"] for row in split[k]] for k in ("dev", "test")}


def _fresh_root():
    return dataset_dir({"dataset": "nero_validation"})


def _validation_args(root, key, fold):
    if root is None or not isinstance(key, str) or not re.fullmatch(r"[\w-]+", key):
        raise ValueError("请选择本地已冻结的 Nero 构建")
    meta, _, _ = _read(root, key)
    if meta.get("mode") != "nero" or meta.get("fold") != "dev":
        raise ValueError("请选择构建记录")
    folder = root.resolve() / key
    identity = _nero_file(folder, "identity.json")
    if json.loads(identity.read_bytes())["version"] != meta["version"]:
        raise ValueError("构建版本已变化，请重新生成")
    args = ["--bundle", str(folder)]
    if fold == "fresh":
        if not _fresh_root().is_dir():
            raise ValueError("请配置 DATA_DIR/nero_validation")
        args.extend(["--root", str(_fresh_root())])
    return args


def plan(data, root=None):
    """No CLI arguments, filesystem paths or environment overrides from HTTP."""
    if data.get("mode") == "trial":
        from wmllm.agent.rua.nero_instruction import parse_instruction

        instruction = data.get("instruction")
        parse_instruction(instruction)
        args = ["trial", "--instruction=" + instruction, *_validation_args(root, data.get("build"), "dev")]
        return {"label": "Nero · 指令预演", "args": args}
    if data.get("mode") == "pour":
        fold = data.get("fold")
        controller = data.get("controller")
        if fold not in ("dev", "test", "fresh") or controller not in ("recorded", "learned", "cartesian", "ik", "compare"):
            raise ValueError("请检查倒米仿真分组与控制方式")
        build = data.get("build")
        args = ["pour", "--mode", controller, "--fold", fold, *_validation_args(root, build, fold)]
        episode = data.get("episode")
        if episode != "all":
            if (
                fold == "fresh" or not isinstance(episode, str)
                or not re.fullmatch(r"[A-Za-z0-9_]+", episode)
                or episode not in _pour_splits(root.resolve() / build)[fold]
            ):
                raise ValueError("请选择对应分组的真机记录")
            args.extend(["--episode", episode])
        return {"label": "Nero 倒米物理仿真", "args": args}
    if data.get("mode") == "nero":
        stage, mode = data.get("stage"), data.get("execution_mode", "rua-sim")
        if stage not in ("build", "test", "fresh") or mode not in nero_rua.MODES:
            raise ValueError("请选择构建、冻结测试或新增实录")
        args = ["nero", stage, "--execution-mode", mode]
        if stage != "build":
            args.extend(_validation_args(root, data.get("build"), stage))
        return {"label": "Nero · " + stage, "args": args}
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
    if data.get("mode") not in ("sample", "rua"):
        raise ValueError("请选择回放或初始化")
    key, part = data.get("dataset"), data.get("subset", "")
    item = sources().get(key) if isinstance(key, str) else None
    if not item or not isinstance(part, str) or part not in item["subsets"]:
        raise ValueError("数据源或分区不可用，请检查本地数据目录")
    spec = json.loads(_profiles().read_bytes())["sources"][key]
    path = (dataset_dir(spec) / part).resolve()
    location = ["--profiles", str(_profiles()), "--source", key, "--root", str(path)]
    if data["mode"] == "rua":
        if key != "nero" or item["robot"] != "nero_dual":
            raise ValueError("请选择 Nero 双臂采集数据")
        episode, stage = data.get("episode"), data.get("subtask")
        mode = data.get("execution_mode", nero_rua.MODES[0])
        if episode == "all":
            if part not in nero_rua.SUBSETS or stage is not None or mode not in nero_rua.MODES:
                raise ValueError("批量生成需要指定分区、全部子任务和有效的 RUA 模式")
            return {
                "label": f"{part} · 全部分段 · {mode}",
                "args": [
                    "rua", "--profiles", str(_profiles()), "--subset", part,
                    "--all", "--execution-mode", mode,
                ],
            }
        nero_rua.select(nero_rua.episodes(path), episode, stage, mode)
        args = ["rua", *location, "--episode", str(episode), "--execution-mode", mode]
        if stage is not None:
            args.extend(["--subtask", str(stage)])
        return {"label": f"{part} · EP {episode} · {mode}", "args": args}
    args = ["sample", "--trace", *location]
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
    if entry["mode"] in ("rua", "nero", "pour", "trial"):
        # The CLI already published the history manifest, including artifact hashes.
        if "--all" in job["args"]:
            index = json.loads((path / "index.json").read_bytes())
            if not index:
                raise ValueError("该分区没有可生成的示教")
            return {"status": "completed", "rua_batch": path.name, "episodes": len(index)}
        if not (path / "replay.json").is_file():
            raise ValueError("RUA 策略生成结果不完整")
        return {"status": "completed", "replay": path.name}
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
    if not isinstance(key, str) or not key or key in (".", ".."):
        raise ValueError("请重新选择记录")
    folder = root.resolve() / key
    if Path(key).name != key and (
        not re.fullmatch(r"[\w-]+/pour_rice(?:_simplified)?/ep[0-9]{3}", key)
        or not (folder.parents[1] / "index.json").is_file()
    ):
        raise ValueError("请重新选择记录")

    def read(name):
        p = folder / name
        if p.resolve() != p or not p.is_file():
            raise ValueError("记录不完整，请重新生成")
        return json.loads(p.read_bytes())

    meta = read("replay.json")
    if meta["mode"] in ("audit", "nero", "pour", "trial"):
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


def _nero_file(folder, name):
    file = folder / name
    if file.resolve() != file or not file.is_file():
        raise ValueError("Nero 文件缺失，请重新构建")
    return file


def nero_archive(root, key):
    meta, _, _ = _read(root, key)
    if meta["mode"] not in ("nero", "pour", "trial"):
        raise ValueError("该记录没有策略包")
    file = _nero_file(root.resolve() / key, "nero.zip")
    payload = file.read_bytes()
    if hashlib.sha256(payload).hexdigest() != meta["archive"]:
        raise ValueError("策略包已变化，请重新构建")
    return payload


def pour_frames(root, key, index):
    entry = result(root, key)
    if entry["mode"] != "pour" or not index.isdecimal() or len(index) > 4:
        raise ValueError("请选择有效的仿真记录")
    i = int(index)
    cases = entry["pour"]["cases"]
    if i >= len(cases) or "result" not in cases[i]:
        raise ValueError("仿真轨迹不存在")
    file = _nero_file(root.resolve() / key / f"case_{i:03d}", "frames.json")
    payload = file.read_bytes()
    if hashlib.sha256(payload).hexdigest() != cases[i]["result"]["frames_sha256"]:
        raise ValueError("仿真轨迹校验失败")
    return json.loads(payload)


def result(root, key):
    meta, task, read = _read(root, key)
    if meta["mode"] == "pour":
        report = read("pour.json")
        if digest(report) != meta["report"] or report["version"] != meta["version"]:
            raise ValueError("倒米报告已变化，请重新生成")
        return dict(meta, path=str(root / key), pour=report)
    if meta["mode"] in ("nero", "trial"):
        report = read("report.json")
        if digest(report) != meta["report"] or report["version"] != meta["version"]:
            raise ValueError("核验报告已变化，请重新构建")
        if meta["mode"] == "trial":
            from tools.sim.nero_review import review

            evidence = review(root.resolve() / key)
            if evidence["version"] != meta["version"]:
                raise ValueError("试验包版本不匹配")
            return dict(meta, path=str(root / key), trial=report, runs=evidence["runs"])
        return dict(meta, path=str(root / key), nero=report)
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
    if meta["mode"] in ("sample", "rua"):
        check, track = read("check.json"), read("trace.json")
        if (
            digest([check, track]) != meta.get("trace")
            or not track
            or check["frames"] != len(track)
        ):
            raise ValueError("回放轨迹与记录不一致，请重新生成")
        if meta["mode"] == "rua":
            policy = read("rua_policy.json")
            calls = root.resolve() / key / "rua_calls.jsonl"
            if (
                digest(policy) != meta.get("policy")
                or policy["model_version"] != item["version"]
                or calls.resolve() != calls or not calls.is_file()
                or asset_sha256(calls) != meta.get("calls")
            ):
                raise ValueError("RUA 策略或调用记录已变化，请重新生成")
            item["rua_policy"] = policy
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
