"""SIMPLER grids are materialized by the installer from the upstream launchers."""

import ctypes
import json
import multiprocessing
import os
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from ..availability import devices, digest, path_check, runtime, supported
from ..distributed import selection_units
from ..models import complete, models
from ..types import CatalogNode, CheckItem, Preview, require

TASKS = ("pick_coke_can", "drawer", "move_near", "put_in_drawer")
PROTOCOLS = {"visual_matching": (*TASKS, "bridge"), "variant_aggregation": TASKS}
VERSIONS = {"sapien": "2.2.2", "numpy": "1.24.4", "gymnasium": "0.29.1"}
RENDER_TIMEOUT = 45


def root():
    return runtime() / "simulators/simpler"


def interpreter():
    return runtime() / "envs/simpler-py310/bin/python"


def manifest(protocol):
    return interpreter().parents[1] / (protocol + ".json")


def vulkan_dir():
    return runtime() / "native/vulkan"


def worker_env(protocol, env):
    env.pop("LD_PRELOAD", None)
    env.pop("LD_LIBRARY_PATH", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root()), str(root() / "ManiSkill2_real2sim"), env["WM_ROOT"]]
    )
    env["MS2_REAL2SIM_ASSET_DIR"] = str(root() / "ManiSkill2_real2sim/data")
    for key in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_LAYER_PATH"):
        if "robotwin" in env.get(key, "").lower():
            env.pop(key)
    native = vulkan_dir()
    if native.is_dir():
        paths = (native / "lib", native / "nvidia", native)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p) for p in paths if p.is_dir())
        icd = native / "nvidia_icd.json"
        if icd.is_file():
            env.setdefault("VK_ICD_FILENAMES", str(icd))
    env["MPLCONFIGDIR"] = str(interpreter().parents[1] / "mpl")


def environment_checks(env_id):
    checks = [
        path_check(name, path)
        for name, path in (
            ("Python", interpreter()),
            ("ManiSkill2", root() / "ManiSkill2_real2sim/mani_skill2_real2sim"),
            ("evaluator", root() / "simpler_env/evaluation/maniskill2_evaluator.py"),
        )
    ]
    gpu = devices()
    icds = [
        Path(p)
        for p in os.getenv("VK_ICD_FILENAMES", "").split(":")
        if p and "robotwin" not in p.lower()
    ]
    icds.extend(
        [
            vulkan_dir() / "nvidia_icd.json",
            Path("/usr/share/vulkan/icd.d/nvidia_icd.json"),
            Path("/etc/vulkan/icd.d/nvidia_icd.json"),
        ]
    )
    icd = next((p for p in icds if p.is_file()), None)
    checks.extend(
        [
            CheckItem("GPU", gpu, "/dev/nvidiactl", "" if gpu else "MISSING_DEVICE", False),
            CheckItem(
                "Vulkan ICD",
                bool(icd),
                str(icd or "待验证"),
                "" if icd else "MISSING_VULKAN",
                False,
            ),
        ]
    )
    return tuple(checks)


def quick(protocol="visual_matching", shared=None):
    checks = list(environment_checks("simpler") if shared is None else shared)
    checks.append(path_check("matrix", manifest(protocol)))
    check = supported(
        "simpler",
        protocol,
        checks,
        "运行 scripts/env/setup_simpler_env.sh --smoke 验证真实 GPU 和 Vulkan 渲染。",
    )
    if any(c.name == "GPU" and not c.ok for c in checks):
        return replace(check, capabilities=("browse",))
    return check


def nodes(protocol, parent):
    return [CatalogNode(name, name.replace("_", " "), "task") for name in PROTOCOLS[protocol]]


def normalize(req):
    require(req.policy in (None, "model"), "需要模型策略")
    tasks = PROTOCOLS[req.protocol]
    task = req.task or (None if req.all else tasks[0])
    require(task is None or task in tasks, "未知 SIMPLER 任务")
    model = req.model or next(iter(models("simpler")), None)
    require(model, "需要注册模型")
    grid = json.loads(manifest(req.protocol).read_text())
    # One or more initializations per variant. A bare --all runs the entire grid.
    selected = []
    for key in (task,) if task else tasks:
        for i, variant in enumerate(grid[key]):
            n = len(variant["resets"])
            count = req.episodes or (n if req.all else 1)
            require(count <= n, "局数超过该变体的上游初始化数量")
            selected.extend(f"{key}:{i}:{j}" for j in range(count))
            if not req.all and req.purpose == "smoke":
                break
    require(selected, "评测矩阵为空")
    return replace(
        req, model=model, policy="model", task=task, seed=42 if req.seed is None else req.seed
    ), tuple(selected)


def expected(req, selection):
    return len(selection)


def fingerprint(req):
    return (
        digest(manifest(req.protocol))
        + "/"
        + digest(root() / "simpler_env/evaluation/maniskill2_evaluator.py")
    )


def rollout(env, obs, act):
    """Mirror maniskill2_evaluator: final done wins, including the terminating step."""
    steps = 0
    while True:
        action, terminate = act(obs, env.get_language_instruction())
        if terminate and not env.is_final_subtask():
            env.advance_to_next_subtask()
            terminate = False
        obs, _, done, truncated, _ = env.step(action)
        steps += 1
        if terminate or truncated:
            return bool(done), steps


def episode(req, key, grid, *, preview=False, smoke=False):
    import numpy as np
    from simpler_env.utils.env.env_builder import (
        build_maniskill2_env,
        get_robot_control_mode,
    )
    from simpler_env.utils.env.observation_utils import (
        get_image_from_maniskill2_obs_dict,
    )

    from wmllm.agent.rua.contracts import vector

    from ..rua import multimodal, rgb

    task, i, j = key.split(":")
    variant = grid[task][int(i)]
    kwargs = variant["build"]
    env = build_maniskill2_env(
        variant["env"],
        **kwargs,
        obs_mode="rgbd",
        camera_cfgs={"add_segmentation": True},
        control_mode=get_robot_control_mode(kwargs["robot"], "rt1"),
    )

    def image(obs):
        return get_image_from_maniskill2_obs_dict(env, obs, camera_name=variant["camera"])

    def act(obs, text):
        prompt = (
            text
            + '\nReturn only JSON {"action":[dx,dy,dz,rx,ry,rz,gripper],"terminate":false}. Rotation is axis-angle.'
        )
        raw = complete(req.model, multimodal(prompt, rgb=rgb(image(obs)))).strip()
        try:
            reply = json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            if start < 0:
                raise
            reply, _ = json.JSONDecoder().raw_decode(raw, start)
        require(isinstance(reply, dict) and type(reply.get("terminate")) is bool, "终止信号无效")
        return np.asarray(vector(reply["action"], 7)), reply["terminate"]

    try:
        opts = variant["resets"][int(j)]
        options = {
            k: {a: np.asarray(v) if isinstance(v, list) else v for a, v in data.items()}
            for k, data in opts.items()
        }
        obs, _ = env.reset(seed=req.seed, options=options)
        if preview:
            return Preview(
                "simpler",
                req.protocol,
                key,
                (
                    {"type": "text", "text": env.get_language_instruction()},
                    {"type": "image_url", "image_url": {"url": rgb(image(obs))}},
                ),
            )
        if smoke:
            obs, *_ = env.step(np.zeros(7, dtype=np.float32))
            frame = image(obs)
            return frame.ndim == 3 and frame.shape[-1] == 3 and float(frame.std()) > 0
        from ..types import BenchmarkError

        finished_reason = None
        try:
            success, steps = rollout(env, obs, act)
        except (ValueError, KeyError, TypeError, AttributeError, BenchmarkError) as exc:
            if isinstance(exc, BenchmarkError) and exc.code in (
                "MODEL_UNAVAILABLE",
                "INVALID_RESPONSE",
            ):
                raise
            success, steps, finished_reason = False, 0, "invalid_action"
        row = {
            "id": key,
            "source_group": task,
            "seed": req.seed,
            "correct": success,
            "steps": steps,
        }
        if finished_reason:
            row["finished_reason"] = finished_reason
        return row
    finally:
        env.close()


def preview(req):
    req, selected = normalize(req)
    return episode(req, selected[0], json.loads(manifest(req.protocol).read_text()), preview=True)


def _render(req, key):
    ctypes.CDLL("libvulkan.so.1")
    grid = json.loads(manifest(req.protocol).read_text())
    require(episode(req, key, grid, smoke=True), "未获取有效 RGB 帧")


def render_check(req):
    name = "Vulkan RGB / step"
    if not devices():
        return CheckItem(name, False, "未挂载 NVIDIA GPU", "MISSING_DEVICE")
    req, selection = normalize(req)
    # A native Vulkan fence can block Python signal handlers. Never fork SAPIEN.
    child = multiprocessing.get_context("spawn").Process(target=_render, args=(req, selection[0]))
    timeout = min(RENDER_TIMEOUT, max(1, req.timeout - 5))
    hint = "请检查 Vulkan ICD 和容器的 NVIDIA graphics 能力"
    child.start()
    try:
        child.join(timeout)
        if child.is_alive():
            child.kill()
            child.join()
            return CheckItem(
                name,
                False,
                f"渲染超时（{timeout}s，可能阻塞在 Vulkan fence），{hint}",
                "RENDER_TIMEOUT",
            )
        if child.exitcode:
            return CheckItem(
                name, False, f"渲染进程退出（{child.exitcode}），{hint}", "RENDER_FAILED"
            )
        return CheckItem(name, True, selection[0])
    finally:
        child.close()


def inspect(req, level):
    import sapien
    import simpler_env

    checks = [CheckItem(pkg, version(pkg) == pin, version(pkg)) for pkg, pin in VERSIONS.items()]
    checks.append(
        CheckItem(
            "isolated SAPIEN",
            Path(sapien.__file__).is_relative_to(interpreter().parents[1]),
            str(sapien.__file__),
        )
    )
    checks.append(
        CheckItem(
            "SimplerEnv",
            Path(simpler_env.__file__).is_relative_to(root()),
            str(simpler_env.__file__),
        )
    )
    if level == "smoke":
        checks.append(render_check(req))
    return checks


def work_units(plan):
    return selection_units(plan)


def run_unit(req, selection, sink, unit):
    run(req, selection, sink)


def run(req, selection, sink):
    grid = json.loads(manifest(req.protocol).read_text())
    sink.environment(packages=VERSIONS, matrix=fingerprint(req))
    for key in selection:
        sink.sample(episode(req, key, grid))
