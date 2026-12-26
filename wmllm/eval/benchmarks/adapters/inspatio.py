"""Use the public contract and its own grade(), independent of local scene judges."""

import json
from dataclasses import replace

from wmllm.real2sim import inspatio_python

from ..availability import digest, isaac, path_check, runtime, supported, unavailable
from ..distributed import selection_units
from ..models import complete, image_part, models
from ..recording import EpisodeRecorder
from ..types import BenchmarkError, CatalogNode, CheckItem, Preview, require

INSTRUCTION = "Pick the product and place it in the basket with the matching arm."
CASES = ("obj_000022-left", "obj_000022-right", "obj_000010-left", "obj_000010-right")


def task_dir():
    return runtime() / "assets/inspatio/piper_public"


def interpreter():
    return inspatio_python()


def environment_checks(env_id):
    if env_id == "inspatio-isaac62":
        return tuple(isaac("6.2"))
    require(env_id == "inspatio-mujoco", "未知 InSpatio 环境")
    root = task_dir()
    files = [
        "task_contract.yaml",
        "backend.py",
        "assets/workcell.xml",
        "assets/cases_public_dev.json",
        "policies/qwen_pickbin.py",
    ]
    items = [
        path_check("Python", interpreter()),
        path_check("SHA256", root.parent / "public.sha256"),
    ]
    items.extend(path_check(name, root / name) for name in files)
    return tuple(items)


def quick(protocol, shared=None):
    from .. import registry

    items = (
        environment_checks(registry.protocol("inspatio", protocol).env_id)
        if shared is None
        else shared
    )
    if protocol == "official-isaac":
        return unavailable(
            "inspatio",
            protocol,
            "quick",
            items,
            "请在受支持的 RTX 主机部署 Isaac Sim 6.2、Isaac Lab 和官方布局。",
        )
    return supported(
        "inspatio",
        protocol,
        items,
        "运行 scripts/env/setup_inspatio_env.py 准备公开工作台，Linux 无头环境使用 MUJOCO_GL=osmesa。",
    )


def nodes(protocol, parent):
    if protocol == "official-isaac":
        return [CatalogNode(k, k, "split") for k in ("ID", "Environment OOD", "Object OOD")]
    return [CatalogNode(case, case, "case", seed=i) for i, case in enumerate(CASES, 1)]


def normalize(req):
    case = req.case or (None if req.all else CASES[0])
    require(case is None or case in CASES, "未知公开布局")
    seed = CASES.index(case) + 1 if case else None
    require(req.seed is None or seed == req.seed, "公开布局的种子由上游固定")
    if req.execution_mode == "rua-clean":
        req = replace(req, model=req.model or next(iter(models("inspatio")), None))
        require(req.model, "需要注册模型")
    policy = req.policy or ("model" if req.model else "reference")
    require(
        policy in ("model", "empty", "reference") and bool(req.model) == (policy == "model"),
        "模型与策略不匹配",
    )
    return replace(req, case=case, seed=seed, policy=policy), (case,) if case else CASES


def fingerprint(req):
    return digest(task_dir().parent / "public.sha256")


def frames(obs):
    from PIL import Image

    return tuple(
        image_part(Image.fromarray(obs.get_camera(role).rgb), role) for role in obs.camera_roles()
    )


def model_action(model, obs, recorder):
    import numpy as np
    from r2s2r.policies.code_policy.interfaces import Action

    state = {k: v.tolist() for k, v in obs.q_pos.items()}
    text = (
        f"{INSTRUCTION} Return only JSON with "
        "joint_targets (left and right arrays of 6 radians), gripper_targets (left and right openings in meters), "
        f"done (boolean). Current joints {state}, grippers {obs.gripper_pos}."
    )
    parts = [{"type": "text", "text": text}]
    for frame in frames(obs):
        parts.extend([{"type": "text", "text": frame.pop("camera")}, frame])
    try:
        recorder.reply = complete(model, parts, 512)
        reply = json.loads(recorder.reply)
        joints = {
            key: np.asarray(value, dtype=float) for key, value in reply["joint_targets"].items()
        }
        grip = {key: float(value) for key, value in reply["gripper_targets"].items()}
        require(
            set(joints) == set(grip) == {"left", "right"}
            and all(q.shape == (6,) and np.isfinite(q).all() for q in joints.values())
            and all(np.isfinite(v) for v in grip.values())
            and type(reply["done"]) is bool,
            "动作格式无效",
        )
        return Action(joint_targets=joints, gripper_targets=grip, done=reply["done"])
    except (TypeError, KeyError, ValueError, AttributeError) as exc:
        if isinstance(exc, BenchmarkError) and exc.code != "INVALID_REQUEST":
            raise
        raise BenchmarkError("模型未返回有效 PiPER 关节动作", "INVALID_ACTION", 422) from exc


def clean_action(controller, obs):
    import numpy as np
    from r2s2r.policies.code_policy.interfaces import Action

    from ..rua import rgb

    sides = ("left", "right")
    state = [float(v) for side in sides for v in (*obs.q_pos[side], obs.gripper_pos[side])]
    images = {camera: rgb(obs.get_camera(camera).rgb) for camera in controller.driver.cameras}
    actions = controller.actions({"images": images, "proprio": state}, state)
    if not actions:
        return None
    values = actions[0]
    return Action(
        joint_targets={k: np.asarray(values[i : i + 6]) for k, i in zip(sides, (0, 7))},
        gripper_targets={"left": values[6], "right": values[13]},
        done=False,
    )


def episode(req, case, preview_only=False, sink=None):
    from r2s2r.code_policy.contract import load_contract
    from r2s2r.code_policy.evaluate import load_backend, load_policy

    td = task_dir()
    contract, _ = load_contract(td)
    backend = load_backend(td, contract)
    policy = None
    try:
        seed = CASES.index(case) + 1
        regime = "public_" + case.split("-")[1]
        backend.list_regimes("dev")
        obs = backend.reset(regime, seed)
        if preview_only:
            return Preview("inspatio", req.protocol, case, frames(obs))
        if req.policy == "reference":
            info = backend.task_info()
            policy, _ = load_policy("policies/qwen_pickbin.py", td, info)
            policy.reset(info)
        controller = None
        if req.execution_mode == "rua-clean" and sink:
            from ..rua import Episode

            controller = Episode(
                req,
                sink,
                case,
                INSTRUCTION,
                "Left then right, each 6 joint radians and gripper opening in meters.",
                ("front", "right_wrist", "left_wrist"),
                14,
                contract["evaluation"]["max_episode_steps"],
            )
        steps = 0
        with EpisodeRecorder(req, sink, case, INSTRUCTION) as recorder:
            limit = 0 if req.policy == "empty" else contract["evaluation"]["max_episode_steps"]
            while steps < limit:
                if controller:
                    action = clean_action(controller, obs)
                    if action is None:
                        break
                    recorder.reply = controller.last_reply
                else:
                    action = policy.act(obs) if policy else model_action(req.model, obs, recorder)
                if recorder.video:
                    recorder.video.write(obs.get_camera("front").rgb)
                if recorder.trajectory:
                    state = {
                        "q_pos": {k: list(map(float, v)) for k, v in obs.q_pos.items()},
                        "gripper_pos": {k: float(v) for k, v in obs.gripper_pos.items()},
                    }
                    targets = {
                        "joint_targets": {
                            k: list(map(float, v)) for k, v in (action.joint_targets or {}).items()
                        },
                        "gripper_targets": {
                            k: float(v) for k, v in (action.gripper_targets or {}).items()
                        },
                        "hold": bool(getattr(action, "hold", False)),
                        "done": bool(action.done),
                    }
                obs, terminated = backend.step(action)
                steps += 1
                if recorder.trajectory:
                    recorder.step(steps, state, targets, terminated)
                if action.done or terminated:
                    break
            result = backend.grade()
            if controller:
                controller.audit(result.success)
            result.steps, result.seed, result.split, result.regime = steps, seed, "dev", regime
            grade = result.to_dict()
            recorder.finish(steps, result.success, grade=grade)
            if recorder.video:
                recorder.video.write(obs.get_camera("front").rgb)
            return grade
    finally:
        if policy:
            policy.close()
        backend.close()


def preview(req):
    return episode(req, req.case, True)


def inspect(req, level):
    import mujoco
    from r2s2r.code_policy.contract import load_contract

    root = task_dir()
    load_contract(root)
    files = (root.parent / "public.sha256").read_text().splitlines()
    valid = all(
        digest(root.parent / name) == sha for sha, name in (line.split(None, 1) for line in files)
    )
    layouts = json.loads((root / "assets/cases_public_dev.json").read_text())["cases"]
    checks = [
        CheckItem("MuJoCo", True, mujoco.__version__),
        CheckItem("SHA256", valid, f"{len(files)} files"),
        CheckItem(
            "cases",
            [(r["case_id"], r["seed"]) for r in layouts] == list(zip(CASES, range(1, 5))),
            "dev",
        ),
    ]
    if level == "smoke":
        case = req.case or CASES[0]
        images = episode(req, case, True).content
        empty = episode(replace(req, policy="empty"), case)
        reference = episode(replace(req, policy="reference"), case)
        checks.extend(
            [
                CheckItem("views", len(images) == 3, ", ".join(i["camera"] for i in images)),
                CheckItem("empty", not empty["success"], "grade"),
                CheckItem(
                    "reference",
                    reference["success"] and reference["safety_passed"],
                    f"{reference['steps']} steps",
                ),
            ]
        )
    return checks


def work_units(plan):
    return selection_units(plan)


def run_unit(req, selection, sink, unit):
    run(req, selection, sink)


def run(req, selection, sink):
    import mujoco

    sink.environment(mujoco=mujoco.__version__, manifest=fingerprint(req))
    for case in selection:
        result = episode(req, case, sink=sink)
        sink.raw(case, result)
        sink.sample(
            {
                "id": case,
                "source_group": case.split("-")[0],
                "correct": result["success"],
                "steps": result["steps"],
                "safety_passed": result["safety_passed"],
            }
        )


def worker_env(protocol, env):
    from wmllm.real2sim import mujoco_environment

    native = mujoco_environment(str(interpreter()), base_env=env)
    for k in (
        "MUJOCO_GL",
        "LD_LIBRARY_PATH",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        if k in native:
            env[k] = native[k]
    env.setdefault("LP_NUM_THREADS", "4")


def normalize_check(req):
    return normalize(req)[0]
