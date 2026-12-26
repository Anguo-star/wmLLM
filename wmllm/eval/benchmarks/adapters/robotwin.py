"""Read the checkout's own catalog. Only workers enter the RoboTwin environment."""

import ctypes
import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ..availability import devices, digest, path_check, runtime, supported
from ..distributed import selection_units
from ..models import models
from ..robotwin_assets import (
    install_frozen_seed_hook,
    planner_configs,
    prepare_aloha_root,
)
from ..types import CatalogNode, CheckItem, Preview, require
from . import nanoastra


def root():
    return runtime() / "simulators/robotwin"


def interpreter():
    return runtime() / "envs/robotwin/bin/sim_python.sh"


def worker_env(protocol, env):
    if protocol == "nanoastra":
        # sim_python.sh changes cwd before importing the worker.
        env.update(NANOASTRA_ROOT=str(nanoastra.root()), ROBOTWIN_ROOT=str(root()))


def yaml_data(name):
    import yaml

    return yaml.safe_load((root() / "env_cfg" / (name + ".yml")).read_text())


def tasks():
    names = yaml_data("eval/all_tasks")["tasks"]
    require(
        names
        and all(re.fullmatch("[a-z0-9_]+", n) for n in names)
        and len(set(names)) == len(names),
        "RoboTwin 任务清单无效",
    )
    return names


def instruction(task):
    return json.loads((root() / "description/task_instruction" / (task + ".json")).read_text())


def nodes(protocol, parent):
    names = nanoastra.seed_files() if protocol == "nanoastra" else tasks()
    return [
        CatalogNode(task, task, "task", description=instruction(task)["full_description"])
        for task in names
    ]


def environment_checks(env_id):
    base = Path(
        os.getenv("WM_LOCAL_ENV_ROOT")
        or Path(os.getenv("TMPDIR", "/tmp"))
        / f"wm-local-runtime-{os.getuid() if os.name == 'posix' else 'local'}"
    )
    staged = base / "robotwin-py310/robotwin-env"
    archive = runtime() / "offline/robotwin/robotwin-py310-cu121-linux-x86_64.tar.gz"
    icds = [
        staged / "native/nvidia_icd.json",
        Path("/usr/share/vulkan/icd.d/nvidia_icd.json"),
        Path("/etc/vulkan/icd.d/nvidia_icd.json"),
    ]
    icds.extend(Path(p) for p in os.getenv("VK_ICD_FILENAMES", "").split(":") if p)
    icd = next((path for path in icds if path.is_file()), None)
    items = [
        path_check("sim_python.sh", interpreter()),
        path_check("runtime", staged / "run.sh" if (staged / "run.sh").exists() else archive),
    ]
    for name in ("objects", "embodiments", "background_texture"):
        items.append(path_check(name, root() / "assets" / name))
    gpu = devices()
    items.extend(
        [
            CheckItem("GPU", gpu, "/dev/nvidiactl + GPU", "" if gpu else "MISSING_DEVICE"),
            CheckItem(
                "Vulkan ICD",
                bool(icd),
                str(icd or "需在隔离环境验证"),
                "" if icd else "MISSING_VULKAN",
                False,
            ),
        ]
    )
    return tuple(items)


def quick(protocol="official", shared=None):
    items = list(environment_checks("robotwin-2") if shared is None else shared)
    if protocol == "nanoastra":
        items.extend(nanoastra.checks())
        items.append(
            path_check("demo_randomized", root() / "env_cfg/task_config/demo_randomized.yml")
        )
        try:
            planner_configs(root())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            items.append(CheckItem("cuRobo ALOHA", False, detail, "INVALID_ASSET"))
        else:
            items.append(CheckItem("cuRobo ALOHA", True, "左臂和右臂 URDF 与碰撞配置"))
        guidance = "设置 NANOASTRA_ROOT 和 WM_BENCHMARK_MODELS，启动 OpenAI 兼容模型服务。"
    else:
        items.append(path_check("XPolicyLab", root() / "scripts/eval_policy_xpolicylab.py"))
        items.append(path_check("tasks", root() / "env_cfg/eval/all_tasks.yml"))
        guidance = "运行时启动 XPolicyLab WS 策略服务。"
    if protocol == "official" and (root() / "env_cfg/eval/all_tasks.yml").is_file():
        names = tasks()
        items.append(CheckItem("50 tasks", len(names) == 50, str(len(names))))
        for config in ("demo_clean", "demo_randomized"):
            kind = yaml_data("task_config/" + config)["eval_instruction"]
            valid = sum(
                (root() / "envs" / (name + ".py")).is_file() and bool(instruction(name)[kind])
                for name in names
            )
            items.append(CheckItem(config, valid == len(names), f"{kind} · {valid}"))
    return supported(
        "robotwin",
        protocol,
        items,
        "准备 RoboTwin 2.0 离线环境与资产，挂载 NVIDIA GPU 及 Vulkan ICD。" + guidance,
    )


def normalize(req):
    if req.protocol == "nanoastra":
        return nanoastra.normalize(req)
    names = tasks()
    task = req.task or (None if req.all else "click_bell")
    require(not task or task in names, "未知任务")
    config = req.config or "demo_clean"
    require(config in ("demo_clean", "demo_randomized"), "未知 RoboTwin 配置")
    require(req.policy in (None, "model"), "RoboTwin 需要模型策略")
    seed = 100000 if req.seed is None else req.seed
    require(seed >= 100000 and seed % 100000 == 0, "官方起始种子为 100000 × (1 + seed index)")
    model = req.model or next(iter(models("robotwin")), None)
    require(model is not None, "请配置 XPolicyLab 策略名称")
    return replace(
        req,
        task=task,
        seed=seed,
        config=config,
        episodes=req.episodes or 1,
        policy="model",
        model=model,
    ), (task,) if task else tuple(names)


def fingerprint(req):
    if req.protocol == "nanoastra":
        from ..model_protocol import policy_fingerprint

        value = nanoastra.fingerprint(root(), req.manifest)
        if req.model_protocol != "native":
            value += f"/{req.model_protocol}/{policy_fingerprint(req)}"
        return value
    return "/".join(
        digest(root() / p)
        for p in (
            "scripts/eval_policy_xpolicylab.py",
            "env_cfg/eval/all_tasks.yml",
            "env_cfg/task_config/" + req.config + ".yml",
            "env_cfg/task_config/_eval_step_limit.yml",
        )
    )


def first_frame(req, step=False):
    if req.protocol == "nanoastra":
        install_frozen_seed_hook()
        with TemporaryDirectory(prefix="aloha-agilex-") as scratch:
            cwd = Path.cwd()
            try:
                return _first_frame(req, step, prepare_aloha_root(root(), Path(scratch)))
            finally:
                os.chdir(cwd)
    return _first_frame(req, step, root())


def _first_frame(req, step, simulator):
    from wmllm.api.types import ActionChunk, ActionSpace, TaskSpec
    from wmllm.env.robotwin.worker import RoboTwinWorkerBackend

    worker = RoboTwinWorkerBackend(simulator)
    try:
        task = req.task or "click_bell"
        spec = TaskSpec(
            task,
            instruction(task)["full_description"],
            seed=100000 if req.seed is None else req.seed,
            init_kwargs={"task_config": req.config or "demo_clean"},
        )
        obs = worker.reset(spec)
        frames = tuple(
            {
                "type": "image_url",
                "camera": f.camera,
                "image_url": {"url": "data:" + f.mime_type + ";base64," + f.image_base64},
            }
            for f in obs.frames
        )
        require(len(frames) >= 3, "机器人相机不完整")
        if step:
            # The worker supplies current proprioception for omitted targets.
            action = ActionChunk(space=ActionSpace.JOINT_POS, arm_targets=({},))
            outcome = worker.step(action)
            require(
                outcome.executed_steps == 1
                and not outcome.execution_error
                and isinstance(worker.privileged_state().get("task_success"), bool),
                outcome.execution_error or "未执行关节动作或判分异常",
            )
        return Preview("robotwin", req.protocol, task, frames)
    finally:
        worker.close()


def preview(req):
    if req.protocol == "nanoastra":
        req = nanoastra.first_frame_request(req)
    return first_frame(req)


def inspect(req, level):
    import sapien
    import torch

    ctypes.CDLL("libvulkan.so.1")
    checks = [
        CheckItem("CUDA", torch.cuda.is_available(), torch.__version__),
        CheckItem("SAPIEN", True, sapien.__version__),
        CheckItem("Vulkan loader", True, os.getenv("VK_ICD_FILENAMES", "system")),
    ]
    if req.protocol == "nanoastra":
        sys.path.insert(0, str(nanoastra.root()))
        from nanoastra.agent import MODES

        checks.append(CheckItem("nanoAstra", req.config in MODES, str(MODES)))
        if level == "smoke":
            req = nanoastra.first_frame_request(req)
    else:
        from client_server.ws import WsModelClient

        checks.append(CheckItem("WS", bool(WsModelClient), "XPolicyLab"))
    if level == "smoke":
        frames = first_frame(req, True).content
        checks.append(
            CheckItem("reset / qpos / check_success", len(frames) >= 3, req.task or "click_bell")
        )
    return checks


def work_units(plan):
    if plan.request.protocol == "nanoastra":
        return nanoastra.work_units(plan)
    return selection_units(plan, expected=plan.request.episodes or 1)


def run_unit(req, selection, sink, unit):
    if req.protocol == "nanoastra":
        return nanoastra.run_unit(req, selection, sink, unit)
    run(req, selection, sink)


def run(req, selection, sink):
    if req.protocol == "nanoastra":
        return nanoastra.run(req, selection, sink, root())
    # Keep upstream seed admission, rollout, videos and denominator intact.
    sys.path.insert(0, str(root() / "scripts"))
    import eval_policy_xpolicylab as evaluator

    url = os.getenv("WM_BENCHMARK_XPOLICY_URL", "ws://127.0.0.1:18080")
    sink.environment(action="joint", frequency=30, expert_check=True, source=fingerprint(req))
    for task in selection:
        run_task(evaluator, req, task, url, sink)


def run_task(evaluator, req, task, url, sink):
    """Observe the official evaluator in the dedicated worker.

    notify_trial_end precedes admission into the denominator. A retry writes
    the same slot, so only the last notification per counted trial survives.
    """
    output = sink.upstream / task
    trial_log = []
    slots = {}
    factory = evaluator.class_decorator
    save_dir = evaluator.build_eval_save_dir
    notify = evaluator.notify_trial_end
    env = factory(task)

    def record(client, name, seed, success):
        notify(client, name, seed, success)
        trial = {"id": f"{name}-{seed}", "seed": seed, "correct": bool(success)}
        trial_log.append(trial)
        slots[env.test_num] = trial

    if req.execution_mode == "rua-clean":
        build, query, ended = (
            evaluator.build_policy_client,
            evaluator.query_policy_action_chunk,
            evaluator.is_episode_end,
        )
        client = CleanClient(req, sink, env)

        def get_actions(client):
            try:
                return client.actions()
            except Exception as exc:
                raise evaluator.PolicyEvaluationError("RUA policy error") from exc

        evaluator.build_policy_client = lambda args: client
        evaluator.query_policy_action_chunk = get_actions
        evaluator.is_episode_end = lambda task_env: (
            ended(task_env) or bool(client.episode and client.episode.driver.finished)
        )
    evaluator.class_decorator = lambda name: env
    evaluator.build_eval_save_dir = lambda *_: output
    evaluator.notify_trial_end = record
    try:
        evaluator.main(
            {
                "task_name": task,
                "task_config": req.config,
                "seed": req.seed // 100000 - 1,
                "test_num": req.episodes,
                "policy_name": "wmllm",
                "ckpt_setting": req.model,
                "protocol": "ws",
                "policy_server_url": url,
                "expert_check": True,
                "action_type": "joint",
            }
        )
    finally:
        if req.execution_mode == "rua-clean":
            evaluator.build_policy_client = build
            evaluator.query_policy_action_chunk = query
            evaluator.is_episode_end = ended
        evaluator.notify_trial_end = notify
        evaluator.build_eval_save_dir = save_dir
        evaluator.class_decorator = factory
        sink.raw(task + "-trials", trial_log)
    rate = float((output / "_result.txt").read_text().splitlines()[-1])
    require(
        len(slots) == env.test_num == req.episodes
        and abs(sum(t["correct"] for t in slots.values()) / req.episodes - rate) < 1e-9,
        "上游分母变化，请核查 upstream 日志",
    )
    admitted = {trial["seed"] for trial in slots.values()}
    sink.raw(task + "-skipped", sorted(set(range(req.seed, max(admitted) + 1)) - admitted))
    for trial in slots.values():
        sink.sample(trial)


def normalize_check(req):
    return normalize(req)[0]


class CleanClient:
    """Local policy bridge. The upstream evaluator still owns admission, steps and grade."""

    _robotwin_protocol = "ws"

    def __init__(self, req, sink, env):
        self.req, self.sink, self.env = req, sink, env
        self.episode = None

    def call(self, func_name, obs=None):
        if func_name == "prepare_case":
            self.episode = None
            self.key = f"{obs['task_name']}-{obs['seed']}"
        elif func_name == "update_obs":
            self.observation = obs
        elif func_name == "trial_end" and self.episode:
            self.episode.audit(obs["success"])

    def actions(self):
        from ..rua import Episode, rgb

        cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
        data = self.observation
        state = data["state"]
        current = [
            float(v)
            for side in ("left", "right")
            for part in ("arm", "ee")
            for v in state[f"{side}_{part}_joint_state"]
        ]
        if self.episode is None:
            self.episode = Episode(
                self.req,
                self.sink,
                self.key,
                data["instruction"],
                "Joint targets [left arm, left gripper, right arm, right gripper], as in proprio.",
                cameras,
                len(current),
                self.env.step_lim,
            )
        images = {k: rgb(data["vision"][k]["color"]) for k in cameras if k in data["vision"]}
        return self.episode.actions({"proprio": current, "images": images}, current)
