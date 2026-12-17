"""Resident worker for the public InSpatio PiPER pick-bin task."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import replace

import numpy as np
from PIL import Image
from r2s2r.code_policy.evaluate import load_backend
from r2s2r.policies.code_policy.classical import MuJoCoArmKinematics
from r2s2r.policies.code_policy.interfaces import Action
from scipy.spatial.transform import Rotation

from wmllm.api.protocol import compose_arm_step
from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    ActionSpace,
    ArmState,
    CameraFrame,
    Observation,
    StepOutcome,
)
from wmllm.env.rpc import StdioJsonRpcServer

from . import NAME, SCENES, case_tasks, scene_config
from .judges import HOLD, PLACE, lift_task, task_success
from .layouts import batch_path
from .physics import package, reset_case, settled, stable


def _frame(obs, role):
    rgb = obs.get_camera(role).rgb
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", compress_level=1)
    return CameraFrame(
        camera=role,
        image_base64=base64.b64encode(buffer.getvalue()).decode("ascii"),
        mime_type="image/png",
        width=rgb.shape[1],
        height=rgb.shape[0],
        timestamp_s=obs.sim_time_s,
    )


class Unreachable(ValueError):
    def __init__(self, side, index, position_ok=False, limits=(), direction=None):
        self.direction = direction
        self.limits = limits
        self.position_ok = position_ok
        self.side, self.index = side, index
        super().__init__(f"No IK solution for {side} at waypoint {index}. Try a different position or orientation.")


class PiperWorker:
    name = NAME

    def __init__(self, *, on_tick=None, placement=None, high_rate=False):
        self.high_rate = high_rate
        self.placement = placement
        self.on_tick = on_tick
        self.env = self.scene_ref = self.obs = self.result = self.skills = None

    def _load(self, ref, batch):
        # A task can name a registered scene, never a path to executable third-party code.
        name = ref.partition("@")[0]
        if not name.isidentifier():
            raise ValueError("Invalid scene_ref")
        scene = SCENES / f"{name}.yaml"
        cfg = scene_config(scene)
        if cfg["scene_ref"] != ref:
            raise ValueError("Scene version mismatch")
        path = batch_path(batch) if batch is not None else None
        root, contract, manifest = package(cfg, path, batch)
        self.close()
        if self.high_rate or self.placement is not None:
            from .placement import configure

            configure(contract, every_substep=self.high_rate)
        self.env = load_backend(root, contract)
        self.controller_ref = root, cfg.get("policy_sha256")
        cases = manifest["cases"]
        self.cases = {c["seed"]: c for c in cases}
        self.tasks = {t.seed: t for t in case_tasks(cfg, cases, batch=batch)}
        self.regimes = {k: set(v) for k, v in self.env.list_regimes("dev").items()}
        self.roles = {c["role"] for c in contract["sensors"]["cameras"]}
        self.max_steps = contract["evaluation"]["max_episode_steps"]
        robot = self.env.task_info()["robot"]
        self.sides = robot["sides"]
        self.dof = robot["dof_per_arm"]
        self.hz = contract["policy_io"]["control_hz"]
        self.max_delta = robot["max_joint_vel_rad_s"] / self.hz
        self.opening = 1000 * robot["gripper"]["max_opening_m"]
        # The public PiPER actuator ramps at 45 mm/s. Omitting the target on the
        # next tick stops that ramp at the current opening (backend.py).
        self.grip_delta = 45.0 / self.hz
        self.startup = np.radians(robot["startup_q_deg"])
        self.kin = {
            side: MuJoCoArmKinematics(
                robot["kinematics_model_abspath"],
                joint_names=[f"{side}_joint{i + 1}" for i in range(self.dof)],
                ee_site=f"{side}_pinch",
            )
            for side in self.sides
        }
        self.scene_ref = (ref, batch)

    def reset(self, task):
        self.obs = self.result = None
        opts = dict(task.init_kwargs)
        ref = opts.get("scene_ref")
        if task.env_name != NAME or not isinstance(ref, str):
            raise ValueError("Expected an InSpatio task with a scene_ref")
        batch = opts.get("batch")
        if (ref, batch) != self.scene_ref:
            self._load(ref, batch)
        expected = self.tasks.get(task.seed)
        views = opts.pop("views", ["front"])
        if not expected or task.seed not in self.regimes.get(opts.get("regime"), []):
            raise ValueError("Unknown InSpatio environment, regime or seed")
        if opts.get("judge_ref") == HOLD and expected.init_kwargs["judge_ref"] == PLACE:
            expected = lift_task(expected)
        if (task.instruction, task.task_id, task.layout_index) != (
            expected.instruction,
            expected.task_id,
            expected.layout_index,
        ):
            raise ValueError("Layout and instruction must match the registered task")
        if opts != {k: v for k, v in expected.init_kwargs.items() if k != "views"}:
            raise ValueError("Incorrect scene, split, goal or judge for this layout")
        if not isinstance(views, list) or len(set(views)) != len(views) or not set(views) <= self.roles:
            raise ValueError(f"Expected unique camera roles from {sorted(self.roles)}")
        self.judge = opts["judge_ref"]
        self.views = views
        self.skill_mode = False
        self.command = dict.fromkeys(self.sides, self.startup)
        if self.high_rate or self.placement is not None:
            from .placement import IMP_RATIO, STEP_MS

            if self.placement is not None and self.judge != PLACE:
                raise ValueError("Upright placement requires a placement task")
            physics = self.env._get_bundle(self.cases[task.seed]["product"]).model.opt
            physics.timestep = STEP_MS / 1000
            physics.impratio = IMP_RATIO
        self.obs = (
            reset_case(self.env, self.cases[task.seed])
            if batch
            else self.env.reset(opts["regime"], task.seed)
        )
        if self.placement is not None:
            from .trace import PlacementReview

            self.review = PlacementReview(self.env._bundle, self.placement)
        if self.skills is not None:
            self.skills.reset(self.env)
        return self._observe()

    def _arm(self, side, obs=None):
        obs = self.obs if obs is None else obs
        q = obs.q_pos[side]
        pos, rot = self.kin[side].fk(q)
        return ArmState(
            tuple(1000 * pos),
            tuple(Rotation.from_matrix(rot).as_quat()),
            1000 * obs.gripper_pos[side],
            tuple(q),
        )

    def _observe(self):
        obs = self.obs
        return Observation(
            step_index=obs.step,
            timestamp_s=obs.sim_time_s,
            frames=tuple(_frame(obs, name) for name in self.views),
            arms={side: self._arm(side) for side in self.sides},
            control={
                "robot": "PiPER",
                "control_hz": self.hz,
                "opening_mm": [0, self.opening],
                "commands": "Signed deltas, e.g. move z +1 or grip -5. Positive grip opens.",
                "finish": (
                    "Set progress to done while holding the item above the table."
                    if self.judge == HOLD
                    else "Set progress to done after release and returning both arms to rest."
                ),
            },
            extra={"qvel": {s: v.tolist() for s, v in obs.q_vel.items()}},
        )

    def _joint_action(self, row):
        if set(row) != set(self.sides):
            raise ValueError("Expected one joint target per arm")
        joints, grips = {}, {}
        for side, target in row.items():
            q = np.asarray(target["qpos"], dtype=float)
            opening = float(target["carriage_mm"])
            kin = self.kin[side]
            if q.shape != (self.dof,) or not np.all(np.isfinite(q)):
                raise ValueError(f"Expected {self.dof} finite joint angles for {side}")
            if np.any(q < kin.q_min - 1e-3) or np.any(q > kin.q_max + 1e-3):
                raise ValueError(f"Joint limit exceeded for {side}")
            if not 0 <= opening <= self.opening:
                raise ValueError(f"Invalid opening for {side}: {opening} mm")
            joints[side] = q
            grips[side] = opening / 1000
        return Action(joint_targets=joints, gripper_targets=grips)

    def _joints(self, chunk):
        if (
            chunk.space != ActionSpace.JOINT_POS
            or not chunk.horizon
            or (chunk.arm_targets and chunk.vectors)
        ):
            raise ValueError("Use JOINT_POS or an ee_delta batch")
        rows = list(chunk.arm_targets)
        width = self.dof + 1
        for v in chunk.vectors:
            if len(v) != width * len(self.sides):
                raise ValueError("Expected [joint radians..., opening mm] per arm")
            rows.append(
                {
                    side: {
                        "qpos": v[i * width : (i + 1) * width - 1],
                        "carriage_mm": v[(i + 1) * width - 1],
                    }
                    for i, side in enumerate(self.sides)
                }
            )
        return [self._joint_action(row) for row in rows]

    def _solve_pose(self, side, index, pose, previous):
        kin = self.kin[side]
        xyz = np.asarray(pose.position_mm) / 1000
        rot = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
        options = {
            "pos_tol": 0.00025, "rot_tol": 0.003, "nullspace_weight": 0,
            "stagnation_tol": 1e-7, "damping": 0.01, "max_iters": 160,
        }

        def matches(result):
            if not result.success:
                return False
            # The backend can accept a relaxed tolerance on its last iteration.
            pos, actual = kin.fk(result.q)
            angle = Rotation.from_matrix(rot @ actual.T).magnitude()
            return np.linalg.norm(xyz - pos) <= options["pos_tol"] and angle <= options["rot_tol"]

        result = kin.solve_ik(xyz, rot, q_init=previous, **options)
        if not self.high_rate:
            if not result.success:
                raise Unreachable(side, index)
            return result.q
        if matches(result):
            return result.q

        # A position-only solution is a numerical seed, never a commanded pose.
        free = kin.solve_ik(xyz, None, q_init=previous, **options)
        position_ok = free.success and free.pos_err_m <= options["pos_tol"]
        if position_ok:
            result = kin.solve_ik(xyz, rot, q_init=free.q, **options)
            if matches(result):
                return result.q
        limits = [
            f"J{i + 1}={math.degrees(q):.1f}°"
            for i, q in enumerate(result.q)
            if min(q - kin.q_min[i], kin.q_max[i] - q) < 1e-6
        ]
        raise Unreachable(side, index, position_ok, limits, rot[:, 2].round(3).tolist())

    def preview(self, batch):
        """Check the exact same IK and drive limits without advancing simulation."""
        return self._plan(batch, preview=True)

    def _plan(self, batch, *, preview=False):
        # Preflight every waypoint before moving either arm. Use measured pose for
        # the first delta, but limit slew relative to the previous servo command.
        states = {s: self._arm(s) for s in self.sides}
        # The finite-speed drive can be fully closed while an object holds the pads apart.
        # Plan drive time from its setpoint, but interpret deltas against measured openings.
        drive = (
            {s: 1000 * x for s, x in self.env._fidelity._grip_state.items()}
            if self.high_rate else {}
        )
        previous = self.command
        actions = []
        duration = 0
        for index, waypoint in enumerate(batch.steps, 1):
            if set(waypoint) != set(self.sides):
                raise ValueError("Missing or unknown arm")
            target = dict(previous)
            grips = {}
            ticks = 1
            for side, commands in waypoint.items():
                arm = states[side]
                if any(c.kind == "grip" for c in commands):
                    opening = arm.carriage_mm + sum(c.value for c in commands if c.kind == "grip")
                    if not 0 <= opening <= self.opening:
                        raise ValueError(f"Opening outside [0, {self.opening}] mm")
                    grips[side] = opening / 1000
                    start = drive.get(side, arm.carriage_mm)
                    ticks = max(ticks, math.ceil(abs(opening - start) / self.grip_delta))
                    drive[side] = opening
                pose = compose_arm_step(arm, commands)
                if any(c.kind in ("move", "rotate") for c in commands):
                    target[side] = self._solve_pose(side, index, pose, previous[side])
                states[side] = pose
            distance = max(np.max(np.abs(target[s] - previous[s])) for s in self.sides)
            ticks = max(ticks, math.ceil(distance / self.max_delta))
            duration += ticks
            if self.high_rate and duration > self.max_steps - self.obs.step:
                raise ValueError(f"Episode time budget exceeded at waypoint {index}")
            if preview:
                previous = target
                continue
            for tick in range(1, ticks + 1):
                q = {s: previous[s] + (target[s] - previous[s]) * (tick / ticks) for s in self.sides}
                actions.append(Action(joint_targets=q, gripper_targets=grips))
            if self.high_rate:
                actions[-1].metadata["waypoint"] = index
            previous = target
        return duration if preview else actions

    def _tick(self, cmd):
        self.obs, done = self.env.step(cmd)
        self.command = cmd.joint_targets
        if self.placement is not None:
            self.review.sample(self.env._bundle, cmd)
        if self.on_tick is not None:
            self.on_tick(self.env, cmd, self.obs)
        return done

    def _settled(self, previous):
        # The finger encoders can transiently exceed the command range during arm motion.
        # Keep the actual measurement, never clamp it to a fabricated successful grasp.
        return all(
            np.max(np.abs(self.obs.q_vel[s])) < 0.01
            and abs(self.obs.gripper_pos[s] - previous.gripper_pos[s]) < 0.00005
            for s in self.sides
        )

    def step(self, action: ActionBatch | ActionChunk, *, retry_rejected=False):
        if self.obs is None or self.result is not None:
            raise RuntimeError("Reset before stepping a new episode")
        chunk = action if isinstance(action, ActionChunk) else ActionChunk.from_batch(action)
        if "skill" in chunk.metadata:
            from .skills import RetailSkills

            if self.judge != PLACE or chunk.horizon or (self.obs.step and not self.skill_mode):
                raise ValueError("Use a fresh placement task with skills only")
            if self.skills is None:
                self.skills = RetailSkills(*self.controller_ref, self.env)
            self.skill_mode = True
            return self.skills.run(self, chunk.metadata["skill"], retry_rejected=retry_rejected)
        if self.skill_mode or self.placement is not None:
            raise ValueError("Cannot mix joint or delta commands into a skill episode")
        actions = self._plan(chunk.batch) if chunk.batch else self._joints(chunk)
        if not actions:
            raise ValueError("Empty action")
        finish = chunk.metadata.get("done") is True or chunk.progress == "done"
        actions[-1] = replace(actions[-1], done=finish, hold=chunk.metadata.get("hold") is True)
        for count, cmd in enumerate(actions, 1):
            done = self._tick(cmd)
            expired = self.obs.step >= self.max_steps and not done
            if done or expired:
                break
        # Only the language controller owns the duration of a waypoint. Preserve
        # native trajectories and explicit waits tick for tick.
        if (
            chunk.batch
            and not (done or expired)
            and any(c.kind != "wait" for cmds in chunk.batch.steps[-1].values() for c in cmds)
        ):
            stable = 0
            for _ in range(min(round(0.4 * self.hz), self.max_steps - self.obs.step)):
                previous = self.obs
                self._tick(cmd)
                count += 1
                stable = stable + 1 if self._settled(previous) else 0
                if stable == 2:
                    break
            expired = self.obs.step >= self.max_steps
        # Materialize lazy images before grade() advances physics for the settle window.
        obs = self._observe()
        if done or expired:
            self.rpc_finalize()
        return StepOutcome(
            observation=obs,
            executed_steps=count,
            terminated=done,
            truncated=expired,
            success=self.result["task_success"] if self.result else None,
            info={"control_steps": self.obs.step, "evaluated": self.result is not None},
        )

    def rpc_finalize(self):
        if self.obs is None:
            raise RuntimeError("No active episode")
        if self.result is None:
            grade = self.env.grade()
            env = self.env
            grade.metrics.update(
                final_lift_mm=float(1000 * (env._bundle.item_aabb()[0][2] - env._item_z0)),
                end_hold_s=env._lift_run * env._dt,
            )
            complete = task_success(grade, self.judge)
            reason = grade.failure_reason
            if self.judge == HOLD:
                reason = "" if complete else "unsafe" if not grade.safety_passed else "not_held"
            elif complete and self.scene_ref[1] and not stable(*settled(env._bundle)):
                complete, reason = False, "unstable_or_outside_basket"
            if self.placement is not None:
                placement = self.review.result(env._bundle)
                grade.metrics["placement"] = placement
                if complete and not placement["passed"]:
                    complete, reason = False, "placement_tolerance"
            self.result = {
                "evaluated": True,
                "task_success": complete,
                "judge_ref": self.judge,
                "upstream_success": grade.success,
                "safety_passed": grade.safety_passed,
                "violations": grade.safety_violations,
                "subgoals": int(complete) if self.judge == HOLD else grade.subgoals_completed,
                "failure_reason": reason,
                "steps": self.obs.step,
                "metrics": grade.metrics,
            }
        return self.result

    def privileged_state(self):
        return self.result or {"evaluated": False}

    def close(self):
        if self.skills is not None:
            self.skills.controller.close()
            self.skills = None
        if self.env is not None:
            self.env.close()
            self.env = self.scene_ref = None


if __name__ == "__main__":
    StdioJsonRpcServer(PiperWorker).serve_forever()
