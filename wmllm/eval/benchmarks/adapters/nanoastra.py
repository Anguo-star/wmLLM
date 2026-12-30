"""nanoAstra's fixed RoboTwin episodes. The calibrated CLI owns the rollout and judge."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from .. import manifest
from ..availability import ROOT, digest, path_check
from ..distributed import episode_units, selection_units
from ..model_protocol import SPAR_PROTOCOLS
from ..models import api_base, models
from ..recording import require_file
from ..registry import protocol
from ..robotwin_assets import worker_cache_env
from ..types import BenchmarkError, CheckItem, require

SPEC = protocol("robotwin", "nanoastra")
CALIBRATED = ROOT / "scripts/eval/run_robotwin_calibrated.py"


def root():
    return Path(os.getenv("NANOASTRA_ROOT") or ROOT.parent / "nanoAstra").resolve()


def seed_files():
    paths = sorted((root() / "nanoastra/robotwin/seeds").glob("*.json"))
    require(
        len(paths) == SPEC.count, f"nanoAstra 需要 {SPEC.count} 份种子文件，找到 {len(paths)} 份"
    )
    require(all(re.fullmatch("[a-z0-9_]+", p.stem) for p in paths), "nanoAstra 任务名无效")
    return {p.stem: p for p in paths}


def seeds(path):
    data = json.loads(path.read_bytes())
    values = data.get("seeds") if isinstance(data, dict) else None
    count = SPEC.numbers[0].maximum
    require(
        isinstance(values, list)
        and len(values) >= count
        and all(type(s) is int and 0 <= s < 2**32 for s in values[:count])
        and len(set(values[:count])) == count
        and isinstance(data.get("infos"), list)
        and len(data["infos"]) >= count,
        f"nanoAstra 种子或场景信息无效：{path.name}",
    )
    return values[:count]


def checks():
    items = [
        path_check("nanoAstra", root()),
        path_check("eval_robotwin.py", root() / "scripts/eval_robotwin.py"),
        path_check("nanoastra.robotwin", root() / "nanoastra/robotwin/env.py"),
        path_check(CALIBRATED.name, CALIBRATED),
    ]
    try:
        files = seed_files()
        for path in files.values():
            seeds(path)
    except (OSError, ValueError) as exc:
        items.append(CheckItem("nanoAstra seeds", False, str(exc), "INVALID_SEEDS"))
    else:
        items.append(CheckItem("nanoAstra seeds", True, f"{len(files)} JSON"))
    return items


def manifest_rows(key, files):
    rows = manifest.expand(key)
    values = {task: (digest(path), seeds(path)) for task, path in files.items()}
    for row in rows:
        task = row["task"]
        require(
            task in values
            and values[task][0] == row["seed_file_sha256"]
            and values[task][1][row["episode"]] == row["seed"],
            f"nanoAstra 冻结种子不匹配：{task}",
        )
    return rows


def selection_ids(rows):
    return tuple(f"{r['task']}#{r['episode']:03d}:{r['seed']}" for r in rows)


def normalize(req):
    require(req.execution_mode == "native", "nanoAstra 仅支持 native")
    require(req.seed is None, "nanoAstra 使用每任务固定种子")
    require(req.policy in (None, "model"), "nanoAstra 需要模型策略")
    config = req.config or SPEC.configs[0]
    require(config in SPEC.configs, "未知 nanoAstra 配置")
    require(req.model_protocol in ("native", *SPAR_PROTOCOLS), "未知 RoboTwin 模型协议")
    require(req.model_protocol == "native" or config == "paused", "SPAR 模型策略只支持 paused")
    episodes = SPEC.episode_defaults[config] if req.episodes is None else req.episodes
    field = SPEC.numbers[0]
    require(type(episodes) is int and field.minimum <= episodes <= field.maximum, "局数超出范围")
    registered = models(req.benchmark, req.protocol)
    model = req.model or next(iter(registered), None)
    require(model in registered, "请在 WM_BENCHMARK_MODELS 注册 nanoAstra 使用的模型")
    files = seed_files()
    if req.manifest:
        require(config == "paused" and req.manifest in SPEC.manifests, "固定清单仅支持 paused")
        return replace(req, config=config, policy="model", model=model), selection_ids(
            manifest_rows(req.manifest, files)
        )
    task = req.task or (None if req.all else "click_bell")
    require(task is None or task in files, "未知 nanoAstra 任务")
    normalized = replace(
        req, task=task, config=config, episodes=episodes, policy="model", model=model
    )
    return normalized, (task,) if task else tuple(files)


def first_frame_request(req):
    if req.manifest:
        row = manifest.expand(req.manifest)[0]
        return replace(req, task=row["task"], config="demo_randomized", seed=row["seed"])
    task = req.task or "click_bell"
    return replace(req, task=task, config="demo_randomized", seed=seeds(seed_files()[task])[0])


def seed_fingerprint(files):
    # Include the task-to-file binding and the scene info used for instructions.
    hashes = {name: digest(path) for name, path in files.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def fingerprint(robotwin, key=None):
    sources = [
        CALIBRATED,
        root() / "scripts/eval_robotwin.py",
        robotwin / "env_cfg/task_config/demo_randomized.yml",
        *sorted((root() / "nanoastra").rglob("*.py")),
    ]
    source = hashlib.sha256("".join(map(digest, sources)).encode()).hexdigest()
    value = f"nanoastra/{source}/{seed_fingerprint(seed_files())}"
    return value + "/" + manifest.digest(key) if key else value


def samples(output, task, mode, expected, start=0, *, model_protocol="native"):
    for index, seed in enumerate(expected, start):
        path = output / f"episode_{index:03d}/result.json"
        try:
            record = json.loads(path.read_bytes())
        except (OSError, ValueError) as exc:
            raise BenchmarkError(
                f"缺失或损坏的校准结果：{task} #{index}", "EVALUATOR_FAILED", 500
            ) from exc
        require(
            isinstance(record, dict)
            and record.get("task") == task
            and type(record.get("episode")) is int
            and type(record.get("seed")) is int
            and record.get("mode") == mode
            and record.get("model_protocol", "native") == model_protocol
            and record["episode"] == index
            and record["seed"] == seed
            and type(record.get("success")) is bool,
            f"nanoAstra 结果与计划不符：{task} 第 {index + 1} 局",
        )
        if record.get("finished_reason") == "model_error":
            raise BenchmarkError(
                f"nanoAstra 模型服务连续请求失败：{task} 第 {index + 1} 局", "MODEL_UNAVAILABLE", 503
            )
        sample = {
            "id": f"{task}-{seed}",
            "source_group": task,
            "seed": seed,
            "correct": record["success"],
        }
        if "finished_reason" in record:
            sample["finished_reason"] = record["finished_reason"]
        yield sample


def work_units(plan):
    return selection_units(plan) if plan.request.manifest else episode_units(plan)


def run_unit(req, selection, sink, unit):
    from .robotwin import root as robotwin_root

    run(req, selection, sink, robotwin_root(), unit=unit)


def batches(req, selection, files, upstream, unit=None):
    if req.manifest:
        require(
            req.config == "paused" and req.execution_mode == "native",
            "固定清单仅支持 native + paused",
        )
        rows = manifest_rows(req.manifest, files)
        require(tuple(selection) == selection_ids(rows), "清单与执行计划不一致")
        if unit:
            rows = [rows[i] for i in unit.indices]
        for row in rows:
            task = row["task"]
            output = upstream / req.manifest / row["round"] / task
            yield task, output, [row["seed"]], row
    elif unit:
        (task,) = selection
        (episode,) = unit.episodes
        output = upstream / task / f"run_{episode:03d}"
        yield task, output, [seeds(files[task])[episode]], {"episode": episode}
    else:
        for task in selection:
            yield task, upstream / task, seeds(files[task])[: req.episodes], None


def _failure_hint(log):
    # Only surface known library/asset names, never arbitrary stderr or credentials.
    try:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 16384))
            tail = stream.read()
    except OSError:
        tail = b""
    match = re.search(
        rb"(?:ImportError|OSError): (lib[\w.+-]{1,96}\.so(?:\.\d+)*): cannot open shared object file",
        tail,
    )
    if match:
        return f"缺少动态库 {match[1].decode('ascii')}"
    match = re.search(
        rb"FileNotFoundError:[^\n]*/(collision_aloha_(?:left|right)\.yml|arx5_description_isaac\.urdf)'",
        tail,
    )
    if match:
        return f"缺少 RoboTwin 资源 {match[1].decode('ascii')}"
    match = re.search(
        rb"ValueError: (curobo_(?:left|right)\.yml: (?:missing planner config|"
        rb"invalid (?:urdf_path|collision_spheres|robot_cfg\.kinematics)))",
        tail,
    )
    if match:
        return f"RoboTwin 路径无效 {match[1].decode('ascii')}"
    match = re.search(
        rb"UnStableError: Objects is unstable in seed\((\d+)\), unstable objects: ([\w, -]{1,120})",
        tail,
    )
    if match:
        seed_id = match[1].decode("ascii")
        objects = match[2].decode("ascii").strip()
        return f"种子 {seed_id} 初始场景物体失稳 ({objects})"
    return "请检查失败分片的 worker.log"


def _is_signal_exit(returncode):
    return isinstance(returncode, int) and (returncode < 0 or returncode >= 128)


def _wait_for_endpoint(base_url, *, timeout=None, interval=2.0):
    if timeout is None:
        timeout = float(os.getenv("WM_BENCHMARK_ENDPOINT_RECOVERY_TIMEOUT", "300.0"))
    opener = build_opener(ProxyHandler({}))
    root_url = base_url.rstrip("/")
    probes = (root_url.removesuffix("/v1") + "/health", root_url + "/models")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for probe in probes:
            try:
                with opener.open(probe, timeout=5):
                    return True
            except HTTPError as exc:
                if exc.code < 500:
                    return True
            except OSError:
                pass
        time.sleep(interval)
    return False


def run(req, selection, sink, robotwin, *, unit=None):
    files = seed_files()
    sink.environment(
        protocol=SPEC.id,
        model_protocol=req.model_protocol,
        version=SPEC.version,
        config=req.config,
        task_config="demo_randomized",
        seed_fingerprint=seed_fingerprint(files),
    )
    max_attempts = 3
    for task, output, expected, entry in batches(req, selection, files, sink.upstream, unit):
        start = entry["episode"] if entry else 0
        endpoint = api_base()
        child_env = {
            **os.environ,
            **worker_cache_env(),
            "NANOASTRA_ROOT": str(root()),
            "ROBOTWIN_ROOT": str(robotwin),
        }
        rows = None
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                shutil.rmtree(output, ignore_errors=True)
            process = subprocess.run(
                [
                    sys.executable,
                    str(CALIBRATED),
                    "--task",
                    task,
                    "--mode",
                    req.config,
                    "--model_protocol",
                    req.model_protocol,
                    *(["--start_episode", str(start)] if entry else []),
                    "--episodes",
                    str(len(expected)),
                    "--output",
                    str(output),
                    "--api_base",
                    endpoint,
                    "--model",
                    req.model.removeprefix("local:"),
                    *([] if req.save_videos else ["--no_video"]),
                ],
                env=child_env,
                check=False,
            )
            if process.returncode:
                if attempt < max_attempts and _is_signal_exit(process.returncode):
                    delay = float(os.getenv("WM_BENCHMARK_SIGNAL_RETRY_DELAY", "2.0"))
                    time.sleep(delay * attempt)
                    continue
                # Keep the operator's endpoint out of the HTTP error and status journal.
                raise BenchmarkError(
                    f"nanoAstra {task} 校准评测退出（{process.returncode}），"
                    + _failure_hint(sink.upstream / "worker.log"),
                    "EVALUATOR_FAILED",
                    500,
                )
            try:
                rows = list(
                    samples(output, task, req.config, expected, start, model_protocol=req.model_protocol)
                )
                break
            except BenchmarkError as exc:
                if attempt < max_attempts and exc.code == "MODEL_UNAVAILABLE":
                    _wait_for_endpoint(endpoint)
                    continue
                raise
        for index, row in enumerate(rows, start):
            episode = output / f"episode_{index:03d}"
            require(not episode.is_symlink(), "禁止使用符号链接作为录制目录")
            if req.save_videos:
                require_file(episode / "video.mp4")
            if not req.save_trajectories:
                for pattern in ("trace.json", "system_prompt.txt", "turn*.jpg", "*.png"):
                    for path in episode.glob(pattern):
                        path.unlink()
            if req.manifest:
                row.update(episode=start, round=entry["round"], manifest=req.manifest)
            sink.sample(row)
