"""Isolated RoboTwin 2.0 worker speaking newline-delimited JSON-RPC over stdio.

Benchmarks use RoboTwin's take_action. Interactive sessions use its planners
and take_dense_action so the benchmark goal cannot stop a custom instruction.
"""

from __future__ import annotations

import base64
import importlib
import io
import os
import random
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

# Ensure WM_ROOT is importable even if wrapper scripts override PYTHONPATH
_THIS_FILE = Path(__file__).resolve()
_WM_ROOT = os.environ.get("WM_ROOT") or str(_THIS_FILE.parents[3])
if _WM_ROOT not in sys.path:
    sys.path.insert(0, _WM_ROOT)

from wmllm.api.protocol import EefDeltaProtocol, compose_arm_step
from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    ActionSpace,
    ArmState,
    CameraFrame,
    Observation,
    StepOutcome,
    TaskSpec,
)
from wmllm.env.rpc.server import StdioJsonRpcServer, isolate_stdout_for_rpc

_GRIPPER_SCALE_MM = 44.0
_CAMERA_ORDER = ("head_camera", "left_camera", "right_camera")


def _encode_rgb_jpeg_b64(rgb_arr: Any, quality: int = 88) -> tuple[str, int, int]:
    import numpy as np
    from PIL import Image

    arr = np.asarray(rgb_arr)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    with Image.fromarray(arr) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii"), w, h


def _wxyz_to_xyzw(q_wxyz: Any) -> tuple[float, float, float, float]:
    return (float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0]))


def _arm_to_robotwin_ee8(arm: ArmState) -> list[float]:
    qx, qy, qz, qw = arm.quaternion_xyzw
    grip_01 = max(0.0, min(1.0, arm.carriage_mm / _GRIPPER_SCALE_MM))
    return [
        arm.position_mm[0] * 0.001,
        arm.position_mm[1] * 0.001,
        arm.position_mm[2] * 0.001,
        qw,
        qx,
        qy,
        qz,
        grip_01,
    ]


def _joint_readings(robot, side):
    """Read physical joints. RoboTwin get_obs() reports drive targets instead."""
    entity = getattr(robot, side + "_entity")
    joints, q = entity.get_active_joints(), entity.get_qpos()
    arm = [q[joints.index(j)] for j in getattr(robot, side + "_arm_joints")]
    finger = getattr(robot, side + "_gripper")[0][0]
    return arm, 1000 * float(q[joints.index(finger)])


def _interactive_step(env, targets, commands, plans) -> float:
    """Preflight the whole waypoint, then return elapsed simulated seconds."""
    import numpy as np

    env.take_action_cnt += 1  # A rejected attempt also spends one benchmark step.
    robot = env.robot
    controls = {}
    status = dict.fromkeys(targets, "Unplanned")
    plans.append(status)
    ticks = 0
    for side, arm in targets.items():
        kinds = {cmd.kind for cmd in commands.get(side, ())}
        status[side] = "Error"
        path = grip = None
        if kinds & {"move", "rotate"}:
            pose = _arm_to_robotwin_ee8(arm)[:7]
            if not np.isfinite(pose).all():
                raise ValueError(f"{side} 目标位姿不是有限数")
            path = getattr(robot, side + "_plan_path")(pose)
            if path["status"] != "Success":
                status[side] = "Fail"
                continue
            pos, vel = path["position"], path["velocity"]
            dof = len(getattr(robot, side + "_arm_joints"))
            if (
                not len(pos)
                or pos.shape != (len(pos), dof)
                or pos.shape != vel.shape
                or not np.isfinite([pos, vel]).all()
            ):
                status[side] = "Invalid trajectory"
                continue
            ticks = max(ticks, len(pos))
        if "grip" in kinds:
            lo, hi = getattr(robot, side + "_gripper_scale")
            absolute = next((c.value for c in commands[side] if c.unit == "target_01"), None)
            if absolute is not None:
                target = absolute
            elif arm.carriage_mm == 0:
                target = 0.0  # The calibrated lower drive limit supplies closing preload.
            else:
                target = (arm.carriage_mm / 1000 - lo) / (hi - lo)
            if not 0 <= target <= 1:
                raise ValueError(f"{side} 夹爪目标超出行程")
            start = getattr(robot, "get_" + side + "_gripper_val")()
            grip = getattr(robot, side + "_plan_grippers")(start, target)
            if (
                not grip["num_step"]
                or grip["num_step"] != len(grip["result"])
                or not np.isfinite(grip["per_step"])
                or not np.isfinite(grip["result"]).all()
            ):
                status[side] = "Invalid trajectory"
                continue
            ticks = max(ticks, grip["num_step"])
        controls[side + "_arm"] = path
        controls[side + "_gripper"] = grip
        status[side] = "Hold" if path is None and grip is None else "Success"

    names = {"left": "左臂", "right": "右臂"}
    failed = [names[s] for s, result in status.items() if result not in ("Hold", "Success")]
    if failed:
        prefix = f"第 {len(plans)} 个目标点，" if len(plans) > 1 else ""
        raise ValueError(f"{prefix}{'、'.join(failed)}规划失败，该点双臂和夹爪都未动作")

    # RoboTwin advances one physics tick per sample of the longest trajectory.
    if ticks:
        env.take_dense_action(controls, save_freq=None)
    else:
        env.scene.step()
    return max(1, ticks) * env.scene.get_timestep()


class RoboTwinWorkerBackend:
    """Thin in-worker adapter around a native RoboTwin 2.0 task environment."""

    name = "robotwin_worker"

    def __init__(self, robotwin_root: str | Path | None = None) -> None:
        resolved = Path(
            robotwin_root
            or os.environ.get("ROBOTWIN_ROOT")
            or Path(_WM_ROOT).parent / "RoboTwin_lawam"
        ).resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"RoboTwin root directory not found: {resolved}")
        self.robotwin_root = resolved
        for sub in (resolved, resolved / "scripts", resolved / "description" / "utils"):
            s = str(sub)
            if s not in sys.path:
                sys.path.insert(0, s)

        self._task_env: Any = None
        self._task_spec: TaskSpec | None = None
        self._episode_count = 0
        self._last_obs: Observation | None = None
        self._eval_success = False
        self._interactive = False
        self._elapsed_s = 0.0
        self._snapshots: dict[str, dict[str, Any]] = {}
        self._snap_seq = 0

    def _load_task_args(self, task_name: str, task_config: str) -> tuple[dict[str, Any], int]:
        import yaml
        from envs import CONFIGS_PATH

        cfg_root = self.robotwin_root / "env_cfg" / "task_config"
        with open(cfg_root / f"{task_config}.yml", "r", encoding="utf-8") as f:
            args: dict[str, Any] = yaml.safe_load(f)

        step_lim_map: dict[str, int] = {}
        step_lim_file = cfg_root / "_eval_step_limit.yml"
        if step_lim_file.is_file():
            with open(step_lim_file, "r", encoding="utf-8") as f:
                step_lim_map = yaml.safe_load(f) or {}

        args["task_name"] = task_name
        args["task_config"] = task_config
        args["ckpt_setting"] = "wmllm"
        args["policy_name"] = "wmllm"
        args["render_freq"] = 0
        args["eval_video_log"] = False
        args["collect_data"] = False
        args["eval_mode"] = True

        dt = args.setdefault("data_type", {})
        dt["rgb"] = True
        dt["endpose"] = True
        dt["qpos"] = True

        with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
            emb_types = yaml.safe_load(f)
        with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), "r", encoding="utf-8") as f:
            cam_cfg = yaml.safe_load(f)

        head_type = args["camera"]["head_camera_type"]
        args["head_camera_h"] = cam_cfg[head_type]["h"]
        args["head_camera_w"] = cam_cfg[head_type]["w"]

        emb_list = args["embodiment"]
        if len(emb_list) == 1:
            rf = emb_types[emb_list[0]]["file_path"]
            args["left_robot_file"] = rf
            args["right_robot_file"] = rf
            args["dual_arm_embodied"] = True
        elif len(emb_list) == 3:
            args["left_robot_file"] = emb_types[emb_list[0]]["file_path"]
            args["right_robot_file"] = emb_types[emb_list[1]]["file_path"]
            args["embodiment_dis"] = emb_list[2]
            args["dual_arm_embodied"] = False
        else:
            raise ValueError(f"Unsupported embodiment spec: {emb_list}")

        for side in ("left", "right"):
            with open(os.path.join(args[f"{side}_robot_file"], "config.yml"), "r", encoding="utf-8") as f:
                args[f"{side}_embodiment_config"] = yaml.safe_load(f)

        default_step_lim = int(step_lim_map.get(task_name, 400))
        return args, default_step_lim

    def _safe_close_task(self, clear_cache: bool = False) -> None:
        if self._task_env is None:
            return
        try:
            self._task_env.close_env(clear_cache=clear_cache)
        except Exception:  # noqa: BLE001, S110 - best-effort simulator cleanup
            pass
        self._task_env = None

    def _extract_observation(self) -> Observation:
        assert self._task_env is not None
        raw_obs = self._task_env.get_obs()
        cam_dict = raw_obs.get("observation", {})
        frames: list[CameraFrame] = []
        for cam_key in _CAMERA_ORDER:
            if cam_key in cam_dict and "rgb" in cam_dict[cam_key]:
                b64, w, h = _encode_rgb_jpeg_b64(cam_dict[cam_key]["rgb"])
                frames.append(
                    CameraFrame(
                        camera=cam_key,
                        image_base64=b64,
                        mime_type="image/jpeg",
                        width=w,
                        height=h,
                    )
                )
        if "third_view_rgb" in raw_obs:
            b64, w, h = _encode_rgb_jpeg_b64(raw_obs["third_view_rgb"])
            frames.append(
                CameraFrame(
                    camera="third_view",
                    image_base64=b64,
                    mime_type="image/jpeg",
                    width=w,
                    height=h,
                )
            )

        endpose = raw_obs.get("endpose", {})
        joint_act = raw_obs.get("joint_action", {})
        arms: dict[str, ArmState] = {}
        for side in ("left", "right"):
            if self._interactive:
                pose7 = endpose[f"{side}_endpose"]
                q_raw, carriage = _joint_readings(self._task_env.robot, side)
            else:
                pose7 = endpose.get(f"{side}_endpose", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
                grip_01 = float(endpose.get(f"{side}_gripper", joint_act.get(f"{side}_gripper", 0.0)))
                q_raw = joint_act.get(f"{side}_arm")
                carriage = max(0.0, min(_GRIPPER_SCALE_MM, grip_01 * _GRIPPER_SCALE_MM))
            qpos = None if q_raw is None else tuple(float(v) for v in q_raw)
            arms[side] = ArmState(
                position_mm=(
                    float(pose7[0]) * 1000.0,
                    float(pose7[1]) * 1000.0,
                    float(pose7[2]) * 1000.0,
                ),
                quaternion_xyzw=_wxyz_to_xyzw(pose7[3:7]),
                carriage_mm=carriage,
                qpos=qpos,
            )

        step_idx = int(getattr(self._task_env, "take_action_cnt", 0))
        obs = Observation(
            step_index=step_idx,
            timestamp_s=self._elapsed_s,
            frames=tuple(frames),
            arms=arms,
            extra={
                "step_lim": int(getattr(self._task_env, "step_lim", 400)),
                "instruction": str(getattr(self._task_env, "instruction", "") or ""),
            },
        )
        self._last_obs = obs
        return obs

    def reset(self, task: TaskSpec) -> Observation:
        os.chdir(self.robotwin_root)
        self._episode_count += 1
        self._safe_close_task(clear_cache=(self._episode_count % 5 == 0))

        task_name = str(task.init_kwargs.get("task_name") or task.task_id)
        task_config = str(task.init_kwargs.get("task_config", "demo_clean"))
        args, default_step_lim = self._load_task_args(task_name, task_config)
        step_lim = int(task.init_kwargs.get("step_lim", default_step_lim))

        envs_mod = importlib.import_module(f"envs.{task_name}")
        env_cls = getattr(envs_mod, task_name)
        task_env = env_cls()
        task_env.step_lim = step_lim

        task_env.setup_demo(
            now_ep_num=int(task.layout_index),
            seed=int(task.seed),
            is_test=True,
            **args,
        )
        instruction = task.instruction.strip() or task_name.replace("_", " ")
        if hasattr(task_env, "set_instruction"):
            task_env.set_instruction(instruction=instruction)

        self._elapsed_s = 0.0
        self._interactive = task.init_kwargs.get("interactive") is True
        self._takeover = self._interactive and task.init_kwargs.get("takeover") is True
        if self._interactive:
            # setup_demo resets this to the benchmark limit. Never extend it.
            task_env.step_lim = min(task_env.step_lim, step_lim)
        self._task_env = task_env
        self._task_spec = task
        self._snapshots.clear()
        self._eval_success = not self._interactive and bool(task_env.check_success())
        return self._extract_observation()

    def rpc_raw_observation(self):
        """Fresh sensor pixels and joint readings. Never use rendered console overlays."""
        from PIL import Image

        from wmllm.env.rpc.client import serialize_observation

        task = self._task_env
        raw = task.get_obs()
        frames, arms, limits = [], {}, {}
        for name, key in zip(("overview", "left_wrist", "right_wrist"), _CAMERA_ORDER):
            rgb = raw["observation"][key]["rgb"].copy()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            frames.append(
                CameraFrame(
                    name,
                    image_base64=base64.b64encode(buf.getvalue()).decode(),
                    mime_type="image/png",
                    width=rgb.shape[1],
                    height=rgb.shape[0],
                )
            )
        for side in ("left", "right"):
            pose = raw["endpose"][side + "_endpose"]
            q, carriage = _joint_readings(task.robot, side)
            joint = getattr(task.robot, side + "_gripper")[0][0]
            limits[side] = [1000 * float(x) for x in joint.get_limits()[0]]
            arms[side] = ArmState(
                tuple(1000 * float(x) for x in pose[:3]),
                _wxyz_to_xyzw(pose[3:]),
                carriage,
                tuple(map(float, q)),
            )
        return serialize_observation(
            Observation(
                task.take_action_cnt,
                tuple(frames),
                arms,
                self._elapsed_s,
                extra={"joint_limits_mm": limits},
            )
        )

    def _task_fields(self):
        import numpy as np

        def plain(v):
            if isinstance(v, (tuple, list)):
                return all(plain(x) for x in v)
            if isinstance(v, dict):
                return all(isinstance(k, str) and plain(x) for k, x in v.items())
            return v is None or isinstance(v, (str, bool, int, float, np.number, np.bool_, np.ndarray))

        return {
            k: v
            for k, v in vars(self._task_env).items()
            if k not in ("now_obs", "left_joint_path", "right_joint_path") and plain(v)
        }

    def _drives(self):
        robot = self._task_env.robot
        return {
            side: [
                (j, j.get_drive_target().copy(), j.get_drive_velocity_target().copy())
                for j in getattr(robot, side + "_entity").get_active_joints()
            ]
            for side in ("left", "right")
        }

    def rpc_physical_state(self):
        from wmllm.eval.benchmarks.track_b.replay import physical_record

        task = self._task_env
        arms = {}
        for side, drives in self._drives().items():
            entity = getattr(task.robot, side + "_entity")
            arms[side] = {
                "qpos": entity.get_qpos(),
                "qvel": entity.get_qvel(),
                "drives": [(p, v) for _, p, v in drives],
                "measured_mm": _joint_readings(task.robot, side)[1],
                "target": getattr(task.robot, "get_" + side + "_gripper_val")(),
            }
        objects = []
        for actor in task.scene.get_all_actors():
            pose = actor.get_pose()
            body = next(
                (c for c in getattr(actor, "components", ()) if hasattr(c, "linear_velocity")), actor
            )
            objects.append(
                {
                    "name": actor.get_name(),
                    "position": pose.p,
                    "quaternion_wxyz": pose.q,
                    "velocity": getattr(body, "linear_velocity", None),
                    "angular_velocity": getattr(body, "angular_velocity", None),
                }
            )
        if getattr(self, "_takeover", False):
            # Keep contacts judge-only. Require opposing fingers, not a single touch.
            touches = {}
            for contact in task.scene.get_contacts():
                a, b = (body.entity.name for body in contact.bodies)
                for obj, finger in ((a, b), (b, a)):
                    if finger in task.robot.gripper_name and contact.points:
                        touches.setdefault(obj, set()).add(finger)
            fingers = {
                side: {joint.child_link.get_name() for joint, *_ in getattr(task.robot, side + "_gripper")}
                | set(getattr(task.robot, side + "_fix_gripper_name"))
                for side in ("left", "right")
            }
            for obj in objects:
                contacts = touches.get(obj["name"], set())
                obj["held"] = any(len(contacts & hand) >= 2 for hand in fingers.values())
        # Doors and drawers are articulations, absent from get_all_actors().
        for model in task.scene.get_all_articulations():
            if model not in (task.robot.left_entity, task.robot.right_entity):
                pose = model.get_root_pose()
                objects.append(
                    {
                        "name": model.get_name(),
                        "position": pose.p,
                        "quaternion_wxyz": pose.q,
                        "qpos": model.get_qpos(),
                        "qvel": model.get_qvel(),
                        "velocity": model.get_root_linear_velocity(),
                        "angular_velocity": model.get_root_angular_velocity(),
                    }
                )
        return physical_record(
            arms=arms,
            objects=objects,
            elapsed_s=self._elapsed_s,
            budget=task.step_lim - task.take_action_cnt,
            success=self._eval_success,
            task=self._task_fields(),
        )

    def rpc_snapshot(self) -> dict[str, Any]:
        """Pack exact SAPIEN 3.0 PhysX + robot state in-memory for mental-sim lookahead."""
        if self._task_env is None:
            raise RuntimeError("Cannot snapshot RoboTwin before reset()")
        import numpy as np

        physx_blob = self._task_env.scene.physx_system.pack()
        self._snap_seq += 1
        snap_id = f"snap_{self._snap_seq}"
        robot = getattr(self._task_env, "robot", None)
        self._snapshots[snap_id] = {
            "physx": physx_blob,
            "task": deepcopy(self._task_fields()),
            "drives": self._drives() if robot is not None else {},
            "rng": (random.getstate(), np.random.get_state()),
            "elapsed_s": self._elapsed_s,
            "take_action_cnt": int(self._task_env.take_action_cnt),
            "eval_success": bool(self._eval_success),
            "left_gripper_val": getattr(robot, "left_gripper_val", None) if robot else None,
            "right_gripper_val": getattr(robot, "right_gripper_val", None) if robot else None,
        }
        return {"snapshot_id": snap_id}

    def rpc_restore(self, snapshot_id: str, drop: bool = True) -> dict[str, Any]:
        """Restore exact SAPIEN 3.0 PhysX + robot state after a lookahead trial."""
        if self._task_env is None:
            raise RuntimeError("Cannot restore RoboTwin before reset()")
        snap = self._snapshots.pop(snapshot_id, None) if drop else self._snapshots.get(snapshot_id)
        if snap is None:
            raise KeyError(f"Unknown RoboTwin snapshot_id: {snapshot_id!r}")
        self._task_env.scene.physx_system.unpack(snap["physx"])
        self._elapsed_s = snap["elapsed_s"]
        self._task_env.take_action_cnt = int(snap["take_action_cnt"])
        self._eval_success = bool(snap["eval_success"])
        if hasattr(self._task_env, "eval_success"):
            self._task_env.eval_success = bool(snap["eval_success"])
        robot = getattr(self._task_env, "robot", None)
        if robot is not None:
            if snap["left_gripper_val"] is not None:
                robot.left_gripper_val = snap["left_gripper_val"]
            if snap["right_gripper_val"] is not None:
                robot.right_gripper_val = snap["right_gripper_val"]
        import numpy as np

        for joints in snap["drives"].values():
            for joint, target, velocity in joints:
                joint.set_drive_target(target)
                joint.set_drive_velocity_target(velocity)
        for key in self._task_fields().keys() - snap["task"].keys():
            delattr(self._task_env, key)
        vars(self._task_env).update(deepcopy(snap["task"]))
        random.setstate(snap["rng"][0])
        np.random.set_state(snap["rng"][1])
        self._extract_observation()
        if not drop:
            from wmllm.eval.benchmarks.track_b.replay import state_digest

            if state_digest(self._task_fields()) != state_digest(snap["task"]):
                raise RuntimeError("restore_state_mismatch")
        return {"restored": True, "privileged_state": self.privileged_state()}

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        import numpy as np

        if self._task_env is None or self._last_obs is None:
            raise RuntimeError("RoboTwinWorkerBackend.step() called before reset()")

        executed = 0
        exec_error: str | None = None
        plans = []

        try:
            if isinstance(action, ActionBatch) or (
                isinstance(action, ActionChunk) and action.batch is not None
            ):
                batch = action if isinstance(action, ActionBatch) else action.batch
                assert batch is not None
                if not self._interactive and any(c.unit == "target_01" for step in batch.steps
                                                 for cmds in step.values() for c in cmds):
                    raise ValueError("Normalized gripper targets require interactive mode")
                curr_left = self._last_obs.arms["left"]
                curr_right = self._last_obs.arms["right"]
                for index, step_cmds in enumerate(batch.steps):
                    if self._eval_success or self._task_env.take_action_cnt >= self._task_env.step_lim:
                        break
                    if index and batch.protocol_id == EefDeltaProtocol.protocol_id:
                        measured = self._extract_observation().arms
                        curr_left, curr_right = measured["left"], measured["right"]
                    curr_left = compose_arm_step(curr_left, step_cmds.get("left", ()))
                    curr_right = compose_arm_step(curr_right, step_cmds.get("right", ()))
                    if self._interactive:
                        targets = {"left": curr_left, "right": curr_right}
                        self._elapsed_s += _interactive_step(self._task_env, targets, step_cmds, plans)
                        executed += 1
                        continue
                    flat_ee = np.asarray(
                        _arm_to_robotwin_ee8(curr_left) + _arm_to_robotwin_ee8(curr_right),
                        dtype=np.float32,
                    )
                    self._task_env.take_action(flat_ee, action_type="ee")
                    executed += 1
                    if self._task_env.check_success():
                        self._eval_success = True
                        break
            elif self._interactive:
                raise ValueError("RoboTwin 交互模式仅接收末端动作")
            elif isinstance(action, ActionChunk):
                if action.space == ActionSpace.JOINT_POS and action.vectors:
                    for row in action.vectors:
                        if self._eval_success or self._task_env.take_action_cnt >= self._task_env.step_lim:
                            break
                        self._task_env.take_action(np.asarray(row, dtype=np.float32), action_type="qpos")
                        executed += 1
                        if self._task_env.check_success():
                            self._eval_success = True
                            break
                elif action.vectors:
                    for row in action.vectors:
                        if self._eval_success or self._task_env.take_action_cnt >= self._task_env.step_lim:
                            break
                        v = list(row)
                        # Convert xyzw -> wxyz if vector is in wmLLM 16D [pos(3), xyzw(4), grip_m(1)] x 2 format
                        if len(v) == 16:
                            l_arm = [v[0], v[1], v[2], v[6], v[3], v[4], v[5], max(0.0, min(1.0, v[7] / 0.044))]
                            r_arm = [v[8], v[9], v[10], v[14], v[11], v[12], v[13], max(0.0, min(1.0, v[15] / 0.044))]
                            flat = np.asarray(l_arm + r_arm, dtype=np.float32)
                        else:
                            flat = np.asarray(v, dtype=np.float32)
                        self._task_env.take_action(flat, action_type="ee")
                        executed += 1
                        if self._task_env.check_success():
                            self._eval_success = True
                            break
                elif action.arm_targets:
                    for step_target in action.arm_targets:
                        if self._eval_success or self._task_env.take_action_cnt >= self._task_env.step_lim:
                            break
                        act_type = str(step_target.get("action_type", action.space.value)).lower()
                        if act_type in ("qpos", "joint", "joint_pos"):
                            l_j = np.asarray(
                                step_target.get("left_arm_joint_state", self._last_obs.arms["left"].qpos or ()),
                                dtype=np.float32,
                            ).reshape(-1)
                            r_j = np.asarray(
                                step_target.get("right_arm_joint_state", self._last_obs.arms["right"].qpos or ()),
                                dtype=np.float32,
                            ).reshape(-1)
                            l_g = float(step_target.get("left_gripper", self._last_obs.arms["left"].carriage_mm / _GRIPPER_SCALE_MM))
                            r_g = float(step_target.get("right_gripper", self._last_obs.arms["right"].carriage_mm / _GRIPPER_SCALE_MM))
                            flat = np.concatenate([l_j, np.array([l_g], dtype=np.float32), r_j, np.array([r_g], dtype=np.float32)])
                            self._task_env.take_action(flat, action_type="qpos")
                        else:
                            l_p = np.asarray(
                                step_target.get("left_ee_pose", _arm_to_robotwin_ee8(self._last_obs.arms["left"])[:7]),
                                dtype=np.float32,
                            ).reshape(-1)
                            r_p = np.asarray(
                                step_target.get("right_ee_pose", _arm_to_robotwin_ee8(self._last_obs.arms["right"])[:7]),
                                dtype=np.float32,
                            ).reshape(-1)
                            l_g = float(step_target.get("left_gripper", self._last_obs.arms["left"].carriage_mm / _GRIPPER_SCALE_MM))
                            r_g = float(step_target.get("right_gripper", self._last_obs.arms["right"].carriage_mm / _GRIPPER_SCALE_MM))
                            flat = np.concatenate([l_p, np.array([l_g], dtype=np.float32), r_p, np.array([r_g], dtype=np.float32)])
                            self._task_env.take_action(flat, action_type="ee")
                        executed += 1
                        if self._task_env.check_success():
                            self._eval_success = True
                            break
        except Exception as exc:  # noqa: BLE001 - preserve worker errors in StepOutcome
            exec_error = f"{type(exc).__name__}: {exc}"

        if self._interactive and executed and isinstance(action, ActionChunk) and action.metadata.get("settle"):
            # Sample after the final trajectory, without requesting another plan.
            scene = self._task_env.scene
            dt = scene.get_timestep()
            count = round(0.4 / dt)
            for _ in range(count):
                scene.step()
            self._elapsed_s += count * dt
        obs = self._extract_observation()
        if not self._interactive or getattr(self, "_takeover", False):
            self._eval_success = self._eval_success or bool(self._task_env.check_success())
        step_cnt = int(self._task_env.take_action_cnt)
        step_lim = int(self._task_env.step_lim)
        truncated = (not self._eval_success) and (step_cnt >= step_lim)

        if self._eval_success:
            feedback = "Task succeeded."
        elif exec_error:
            feedback = f"Controller execution halted after {executed} step(s): {exec_error}"
        elif truncated:
            feedback = f"Episode reached step limit ({step_cnt}/{step_lim}) without task completion."
        else:
            feedback = f"Executed {executed} step(s) ({step_cnt}/{step_lim} simulator steps used)."

        info = {"take_action_cnt": step_cnt, "step_lim": step_lim}
        if self._interactive:
            info["plans"] = plans
        return StepOutcome(
            observation=obs,
            executed_steps=executed,
            terminated=self._eval_success,
            truncated=truncated,
            success=None if self._interactive else self._eval_success,
            execution_error=exec_error,
            feedback=feedback,
            info=info,
        )

    def privileged_state(self) -> dict[str, Any]:
        step_cnt = int(getattr(self._task_env, "take_action_cnt", 0)) if self._task_env else 0
        step_lim = int(getattr(self._task_env, "step_lim", 400)) if self._task_env else 400
        return {
            "task_success": None if self._interactive else self._eval_success,
            "placed": None if self._interactive else self._eval_success,
            "take_action_cnt": step_cnt,
            "step_lim": step_lim,
        }

    def close(self) -> None:
        self._safe_close_task(clear_cache=True)


def main() -> None:
    rpc_out = isolate_stdout_for_rpc()
    server = StdioJsonRpcServer(
        RoboTwinWorkerBackend,
        out_stream=rpc_out,
        redirect_stdout=False,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
