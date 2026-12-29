"""LIBERO and LIBERO-Plus. Module imports remain safe in the console process."""

import ast
import hashlib
import json
import os
import re
import tempfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import FunctionType, SimpleNamespace

from .. import libero_runtime as lib
from .. import manifest, results
from ..availability import digest, path_check, supported
from ..distributed import episode_units, selection_units
from ..model_protocol import SPAR_PROTOCOLS, policy_fingerprint
from ..models import complete, models
from ..recording import EpisodeRecorder
from ..registry import SUITES
from ..types import BenchmarkError, CatalogNode, CheckItem, Preview, require

STEPS = {
    "openvla-oft": dict(zip(SUITES, (220, 280, 300, 520))),
    "fastwam-long": dict(zip(SUITES, (400, 400, 400, 700))),
}
WARMUP = 10
NOOP = [0, 0, 0, 0, 0, 0, -1]
CAMERAS = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
FORMAT = (
    "7 LIBERO OSC_POSE values in [-1,1]: xyz delta, rotation delta, gripper (-1 open, +1 close)."
)


def paths(protocol):
    return lib.locations("plus" if protocol == "libero_plus" else "original")


def protocol_interpreter(protocol):
    return paths(protocol).python


def _local_temp_dir():
    """Avoid TMPDIR on shared/read-only NFS mounts for node-local configs and caches."""
    return Path("/tmp") if os.name == "posix" else Path(tempfile.gettempdir())


def _local_cache_dir(name, slot=None):
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    base = _local_temp_dir() / f"wm-libero-cache-{uid}"
    if slot and re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", str(slot)):
        base = base / f"slot-{slot}"
    directory = base / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _config_dir(p):
    """Rewrite a node-local LIBERO config when mounted under a different shared prefix."""
    expected = {
        "benchmark_root": str(p.lib),
        "bddl_files": str(p.lib / "bddl_files"),
        "init_states": str(p.lib / "init_files"),
        "assets": str(p.assets),
        "datasets": str(p.base / "datasets"),
    }
    config_file = p.config / "config.yaml"
    if not config_file.is_file():
        return p.config
    try:
        if json.loads(config_file.read_text(encoding="utf8")) == expected:
            return p.config
    except (OSError, ValueError):
        pass
    key = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()[:16]
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    directory = _local_temp_dir() / f"wm-libero-config-{uid}" / key
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "config.yaml"
    if not target.is_file():
        results.atomic(target, expected)
    return directory


def worker_env(protocol, env):
    p = paths(protocol)
    slot = env.get("WM_WORKER_SLOT")
    env.update(
        PYTHONPATH=os.pathsep.join([str(p.root), env["PYTHONPATH"]]),
        LIBERO_CONFIG_PATH=str(_config_dir(p)),
        MPLCONFIGDIR=str(_local_cache_dir("mpl", slot)),
        NUMBA_CACHE_DIR=str(_local_cache_dir("numba", slot)),
    )
    env.setdefault("MUJOCO_GL", "osmesa")
    env["PYOPENGL_PLATFORM"] = env["MUJOCO_GL"]
    # Headless node images may lack both the X11 clients and Mesa. Keep them
    # private to the simulation child, never the training or serving process.
    libraries = [p.base.parent / "x11-jammy/lib"]
    if env["MUJOCO_GL"] == "osmesa":
        libraries.append(p.base.parent / "fineart-mujoco-py310/native/usr/lib/x86_64-linux-gnu")
    paths_found = [str(path) for path in libraries if path.is_dir()]
    if paths_found:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*paths_found, env.get("LD_LIBRARY_PATH")]))
    env.setdefault("LP_NUM_THREADS", "4")


def environment_checks(env_id):
    p = lib.locations("plus" if env_id == "libero-plus" else "original")
    items = [
        path_check(name, file)
        for name, file in (
            ("Python", p.python),
            ("tasks", p.lib / "benchmark/libero_suite_task_map.py"),
            ("config", p.config / "config.yaml"),
            ("states", p.config / "states.json"),
            ("BDDL", p.lib / "bddl_files"),
            ("assets", p.assets / "scenes"),
            ("lock", p.base / "installed.lock"),
        )
    ]
    if p.target == "plus":
        marker = p.assets / ".archive-sha256"
        items.append(
            CheckItem(
                "assets.zip",
                marker.is_file() and marker.read_text() == p.info["sha256"],
                str(marker),
            )
        )
    return tuple(items)


def quick(protocol="libero_spatial", shared=None):
    p = paths(protocol)
    items = environment_checks("libero-" + p.target) if shared is None else shared
    return supported(
        "libero",
        protocol,
        items,
        f"运行 scripts/env/setup_libero_env.sh --target {p.target} --smoke",
    )


@lru_cache(maxsize=4)
def _tasks(file, mtime, expected):
    require(digest(file) == expected, "LIBERO 清单版本不符")
    return ast.literal_eval(ast.parse(file.read_text()).body[0].value)


def catalog(protocol):
    p = paths(protocol)
    root = p.root if p.root.exists() else p.local
    file = root / "libero/libero/benchmark/libero_suite_task_map.py"
    mapping = _tasks(file, file.stat().st_mtime_ns, p.info["tasks"])
    return {
        f"{suite}:{i}": name
        for suite in (SUITES if p.target == "plus" else (protocol,))
        for i, name in enumerate(mapping[suite])
    }


def nodes(protocol, parent):
    return [
        CatalogNode(key, key, "task", description=name) for key, name in catalog(protocol).items()
    ]


def manifest_selection(key, mapping):
    selected = []
    for row in manifest.expand(key):
        task = f"{row['suite']}:{row['task_id']}"
        require(
            mapping.get(task) == row["name"] and source_task(row["name"]) == row["original"],
            f"LIBERO-Plus 任务索引不匹配：{task}",
        )
        selected.append(task)
    return tuple(selected)


def _check_model_protocol(req):
    require(req.model_protocol in ("native", *SPAR_PROTOCOLS), "未知 LIBERO 模型协议")
    if req.model_protocol in SPAR_PROTOCOLS:
        require(
            req.protocol in SUITES and req.execution_mode == "native",
            "SPAR 模型仅支持直接调用模型的 LIBERO 标准套件",
        )


def normalize(req):
    _check_model_protocol(req)
    mapping = catalog(req.protocol)
    require(req.policy in (None, "model"), "需要模型策略")
    episodes = req.episodes or 1
    require(episodes <= (1 if req.protocol == "libero_plus" else 50), "初始状态数量越界")
    model = req.model or next(iter(models("libero")), None)
    require(model, "需要注册模型")
    if req.manifest:
        require(req.protocol == "libero_plus", "固定清单仅支持 LIBERO-Plus")
        return replace(req, policy="model", model=model), manifest_selection(req.manifest, mapping)
    task = req.task or (None if req.all else next(iter(mapping)))
    require(task is None or task in mapping, "任务不属于当前 LIBERO 协议")
    return replace(
        req, policy="model", model=model, seed=42 if req.seed is None else req.seed, episodes=episodes, task=task
    ), (task,) if task else tuple(mapping)


def normalize_check(req):
    return normalize(req)[0]


def fingerprint(req):
    p = paths(req.protocol)
    return "/".join(
        [
            p.info["revision"],
            digest(p.lib / "benchmark/libero_suite_task_map.py"),
            digest(p.config / "states.json"),
            digest(p.base / "installed.lock"),
            req.budget_profile,
            *([req.model_protocol, policy_fingerprint(req)] if req.model_protocol != "native" else []),
            *([manifest.digest(req.manifest)] if req.manifest else []),
        ]
    )


@lru_cache(maxsize=4)
def suite(name):
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[name]()


def source_task(name):
    # "from_table_center" is part of an original task, not a texture variant.
    return re.split(r"_(?:table_\d|tb_\d|view_|add_|light_|language_|level|moved_)", name)[
        0
    ].removesuffix("_moved")


def task_data(protocol, key):
    name, index = key.split(":")
    i = int(index)
    benchmark = suite(name)
    task = benchmark.get_task(i)
    p = paths(protocol)
    if p.target == "plus":
        # Some upstream task.language strings include camera/initial-state
        # suffixes. Only expose the public BDDL instruction.
        from libero.libero.envs.bddl_utils import get_problem_info

        bddl = p.lib / "bddl_files" / name / (task.name.split("_view_")[0] + ".bddl")
        task = task._replace(language=get_problem_info(str(bddl))["language_instruction"])
    # Preserve upstream Plus state routing (language/view/texture/new objects).
    # Bind a private loader to this function only, never patch torch.load.
    method = type(benchmark).get_task_init_states
    loader = SimpleNamespace(load=lambda path: lib.load_state(p, path))
    checked = FunctionType(method.__code__, dict(method.__globals__, torch=loader))
    return task, checked(benchmark, i)


def create_env(task, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=str(file), camera_heights=256, camera_widths=256)
    try:
        env.seed(seed)
        env.reset()
        return env
    except BaseException:
        env.close()
        raise


def proprio(obs):
    return [
        float(x)
        for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
        for x in obs[k]
    ]


def _legacy_frame(rgb):
    return rgb[::-1, ::-1]


def public(obs, *, frame=_legacy_frame):
    from ..rua import rgb

    return {
        "images": {k: rgb(frame(obs[name])) for k, name in CAMERAS.items()},
        "proprio": proprio(obs),
    }


def validate_action(action):
    require(all(-1 <= v <= 1 for v in action), "动作超出 [-1,1]")


def _parse_json_object(reply):
    text = reply.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise
        obj, _ = json.JSONDecoder().raw_decode(text, start)
    require(isinstance(obj, dict), "动作响应必须为 JSON 对象")
    return obj


def native(model, instruction, current, recorder):
    from wmllm.agent.rua.contracts import vector

    from ..rua import multimodal

    text = instruction + "\n" + FORMAT + ' Return only {"action":[...]}'
    recorder.reply = complete(model, multimodal(text, current=current))
    action = vector(_parse_json_object(recorder.reply)["action"], 7)
    validate_action(action)
    return [action]


def shadow_metadata(req):
    from wmllm.agent.rua import tools_for

    if req.execution_mode == "rua-sim" and "simulate" in tools_for(
        req.execution_mode, req.tool_profile
    ):
        return {"shadow_init": "privileged_sim_state"}
    return {}


def _base_pose(env):
    import numpy as np

    from ..libero_delta import BasePose

    if not hasattr(env, "robots") and not hasattr(env, "sim"):
        return None
    try:
        root = env.robots[0].robot_model.root_body
        data = env.sim.data
        origin_cm = np.array(data.get_body_xpos(root), dtype=float, copy=True) * 100.0
        rotation = np.array(data.get_body_xmat(root), dtype=float, copy=True).reshape(3, 3)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Cannot read LIBERO robot base pose") from exc
    return BasePose(origin_cm, rotation)


def _gripper_contact(env):
    if not hasattr(env, "robots") and not hasattr(env, "sim"):
        return False
    try:
        # OffScreenRenderEnv exposes the robots but keeps check_contact on the wrapped task.
        task = getattr(env, "env", env)
        return bool(task.check_contact(env.robots[0].gripper))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Cannot read LIBERO gripper contact") from exc


def rollout(req, key, episode, sink=None, preview_only=False, smoke=False):
    from wmllm.agent.rua import Shadow

    from ..rua import Episode

    _check_model_protocol(req)
    is_delta = req.model_protocol.startswith("eef_delta_")
    if is_delta:
        from ..libero_delta import delta_frame as frame
    else:
        frame = _legacy_frame
    task, states = task_data(req.protocol, key)
    limit = STEPS[req.budget_profile][task.problem_folder]
    sample_id = f"{key}:{episode}"
    env = create_env(task, req.seed)

    def replica():
        other = create_env(task, req.seed)
        try:
            other.set_init_state(env.get_sim_state().copy())
            return other
        except BaseException:
            other.close()
            raise

    try:
        obs = env.set_init_state(states[episode])
        for _ in range(WARMUP):
            obs, _, _, _ = env.step(NOOP)
        if preview_only:
            images = public(obs, frame=frame)["images"]
            return Preview(
                "libero",
                req.protocol,
                key,
                tuple(
                    {"type": "image_url", "camera": k, "image_url": {"url": url}}
                    for k, url in images.items()
                ),
            )
        if smoke:
            obs, _, done, _ = env.step(NOOP)
            return len(public(obs, frame=frame)["images"]) == 2 and bool(done) == bool(env.check_success())
        controller = eef = None
        if req.model_protocol in SPAR_PROTOCOLS:
            from ..libero_delta import Controller

            base = _base_pose(env) if is_delta else None
            eef = Controller(task.language, req.model_protocol, base=base)
        elif req.execution_mode != "native":
            metadata = shadow_metadata(req)
            shadow = (
                Shadow(env, replica, lambda result: public(result[0]), CAMERAS)
                if metadata
                else None
            )
            controller = Episode(
                req,
                sink,
                sample_id,
                task.language,
                FORMAT,
                CAMERAS,
                7,
                limit,
                shadow=shadow,
                validate=validate_action,
                **metadata,
            )
        steps = 0
        success = False
        hold = NOOP
        finished_reason = None
        invalid_error = None
        with EpisodeRecorder(req, sink, sample_id, task.language) as recorder:
            while steps < limit and not success:
                # During feedback the low-level controller needs only fresh proprioception.
                current = (
                    {"proprio": proprio(obs)}
                    if eef and eef.target is not None else public(obs, frame=frame)
                )
                if eef and eef.target is None and is_delta:
                    current["gripper_contact"] = _gripper_contact(env)
                if controller:
                    actions = controller.actions(current, hold)
                    recorder.reply = controller.last_reply
                else:
                    try:
                        if eef:
                            action = eef.action(current, req.model, complete, recorder)
                            if action is None:
                                continue  # query again from this same observation
                            validate_action(action)
                            actions = [action]
                        else:
                            actions = native(req.model, task.language, current, recorder)
                    except (
                        ValueError, KeyError, TypeError, AttributeError, OverflowError, BenchmarkError
                    ) as exc:
                        if isinstance(exc, BenchmarkError) and exc.code in (
                            "MODEL_UNAVAILABLE",
                            "INVALID_RESPONSE",
                        ):
                            raise
                        finished_reason = "invalid_action"
                        invalid_error = str(exc)
                        break
                if not actions:
                    success = bool(env.check_success())
                    break
                for index, action in enumerate(actions):
                    # A chunk uses one model reply, but each executed action has its own state.
                    state = proprio(obs) if index and recorder.trajectory else current["proprio"]
                    if recorder.video:
                        recorder.video.write(frame(obs[CAMERAS["agentview"]]))
                    obs, _, done, _ = env.step(action)
                    hold = [0] * 6 + [action[-1]]
                    steps += 1
                    success = bool(done)
                    recorder.step(steps, state, action, done)
                    if success or steps >= limit:
                        break
            if recorder.video:
                recorder.video.write(frame(obs[CAMERAS["agentview"]]))
            extra = (
                {
                    "finished_reason": finished_reason,
                    "error": invalid_error,
                    "raw_reply": recorder.reply,
                }
                if finished_reason
                else {}
            )
            if eef:
                extra.update(model_protocol=req.model_protocol, model_calls=eef.decisions)
            recorder.finish(steps, success, **extra)
        if controller:
            controller.audit(success)
        base = source_task(task.name)
        row = {
            "id": sample_id,
            "source_group": task.problem_folder + ":" + base,
            "seed": req.seed,
            "correct": success,
            "steps": steps,
        }
        if finished_reason:
            row["finished_reason"] = finished_reason
        if eef:
            row.update(model_protocol=req.model_protocol, model_calls=eef.decisions)
        return row
    finally:
        env.close()


def preview(req):
    return rollout(req, req.task, 0, preview_only=True)


def inspect(req, level):
    import mujoco
    import numpy as np
    from libero.libero import get_libero_path

    p = paths(req.protocol)
    mapping = catalog(req.protocol)
    key = (
        manifest_selection(req.manifest, mapping)[0]
        if req.manifest
        else req.task or next(iter(mapping))
    )
    if req.manifest:
        req = replace(req, seed=0)
    task, states = task_data(req.protocol, key)
    checks = [
        CheckItem("NumPy", int(np.__version__.split(".")[0]) < 2, np.__version__),
        CheckItem("MuJoCo", True, mujoco.__version__),
        CheckItem("isolated assets", get_libero_path("assets") == str(p.assets), str(p.assets)),
        CheckItem("verified initial state", len(states) > 0, task.name),
    ]
    if level == "smoke":
        checks.append(
            CheckItem(
                "reset / warmup / step / judge",
                rollout(req, key, 0, smoke=True),
                os.environ["MUJOCO_GL"],
            )
        )
    return checks


def work_units(plan):
    return selection_units(plan) if plan.request.protocol == "libero_plus" else episode_units(plan)


def run(req, selection, sink):
    run_unit(req, selection, sink, None)


def run_unit(req, selection, sink, unit):
    if req.manifest:
        require(
            tuple(selection) == manifest_selection(req.manifest, catalog(req.protocol)),
            "LIBERO-Plus 清单与执行计划不一致",
        )
        if unit:
            selection = [selection[i] for i in unit.indices]
        req = replace(req, seed=0, episodes=1)
    sink.environment(
        steps=STEPS[req.budget_profile],
        warmup=WARMUP,
        model_protocol=req.model_protocol,
        source=fingerprint(req),
        **shadow_metadata(req),
    )
    episodes = unit.episodes if unit and unit.episodes else range(req.episodes)
    for task in selection:
        for i in episodes:
            row = rollout(req, task, i, sink)
            if req.manifest:
                row["manifest"] = req.manifest
            sink.sample(row)
