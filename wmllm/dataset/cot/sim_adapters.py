"""Lightweight generation contracts. Only the isolated RPC worker loads a simulator.

layouts(scenario, seeds, **binding) and start(scenario, seed, start, **binding)
share the same task binding. execute(actions, final) uses public EEF deltas.
Worker state and outcomes are full-aperture cm, never raw carriage readings.
Use measurement(arms) at the worker boundary. New environments support autonomous
starts with prefix_steps=0 and pair=injected=None. The observation, step_records,
feedback and state hashes follow bimanual_code.generate_worker.

Recipe bindings:
- LIBERO: suite=libero_90, zero-based task_id, scenario=native task name.
- InSpatio: scenario=piper_retail, split=train, seed from the signed training batch.
- RoboTwin: scenario=task name, with embodiment, width_cm and gripper_width_scale
  set once on the collection step and forwarded to both worker RPCs.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from types import MappingProxyType

from wmllm.api.protocol import EefDeltaProtocol, quat_xyzw_to_euler_xyz
from wmllm.api.types import ThinkMode
from wmllm.paths import ROOT, current_paths
from wmllm.protocols.robot_profile import source_part_keys

from .core.codec import canonical_json, sha256_hex
from .validation.forward import (
    CHECKPOINTS,
    HOLDOUT,
    INTERVENTIONS,
    STARTS,
    TROSSEN_CAMERAS,
    VERSION,
    protocol_for,
)

DEFAULT_ENV = "trossen_bimanual"
INSPATIO_BATCH = "a6fe9370fe183cd9b37c213fb0af7c3c97e1a1f360ed4610aed3e6ae320fb5d4"
MANIFESTS = ROOT / "configs/eval/manifests"
RECIPES = ROOT / "configs/data/cot/recipes"
CALIBRATION = ("embodiment", "width_cm", "gripper_width_scale")


def historical_jobs():
    return tuple(
        tuple(json.loads((RECIPES / f"generate_{name}.yaml").read_bytes())["steps"][0]["jobs"])
        for name in ("pilot", "pilot_adaptive_topup", "batch1")
    )


def check_layouts(jobs, hashes, *, history=(), holdout=HOLDOUT, unique_seeds=False):
    """Compare across all families. Legacy experiments may repeat a scene across modes."""
    protected = {}
    blocked = set(holdout)
    for family, lookup in hashes.items():
        for seed in holdout:
            protected[lookup[str(seed)]] = (family, seed)
    for old in history:
        family, seed = old["scenario"], old["seed"]
        blocked.add(seed)
        protected[hashes[family][str(seed)]] = (family, seed)
    seen, seeds, layouts = {}, set(), []
    for job in jobs:
        family, seed = job["scenario"], job["seed"]
        if seed in blocked or (unique_seeds and seed in seeds):
            raise ValueError(f"Duplicate or protected seed: {family} s{seed}")
        seeds.add(seed)
        key = hashes[family][str(seed)]
        if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid layout hash")
        if key in protected:
            other_family, other_seed = protected[key]
            raise ValueError(f"{family} s{seed} holdout layout overlaps {other_family} s{other_seed}")
        prior = seen.setdefault(key, (family, seed))
        if prior != (family, seed):
            raise ValueError(f"Duplicate layout for {family} s{seed} and {prior}")
        layouts.append(key)
    return layouts


@lru_cache
def _libero_tasks(root):
    # Read the native task ordering without importing robosuite or invoking package setup.
    path = root / "simulators/libero/libero/libero/benchmark/libero_suite_task_map.py"
    registry = ast.literal_eval(ast.parse(path.read_text()).body[0].value)
    tasks = tuple(registry["libero_90"])
    excluded = {task for suite, names in registry.items() if suite != "libero_90" for task in names}
    samples = json.loads((MANIFESTS / "libero_plus_v1.json").read_bytes())["samples"]
    excluded.update(sample[k] for sample in samples for k in ("name", "original"))
    if len(set(tasks)) != 90 or len(samples) < 140:
        raise ValueError("Incomplete LIBERO registry")
    return tasks, frozenset(excluded)


@lru_cache
def _inspatio_training(root, scene):
    from wmllm.env.inspatio.layouts import digest

    batch = json.loads((root / f"assets/inspatio/batches/{INSPATIO_BATCH}.json").read_bytes())
    if digest(batch) != INSPATIO_BATCH or batch["scene"] != scene:
        raise ValueError("InSpatio batch or scene digest mismatch")
    return frozenset(case["seed"] for case in batch["cases"] if case["partition"] == "train")


@lru_cache
def robotwin_holdout():
    rounds = json.loads((MANIFESTS / "robotwin_nanoastra_v1.json").read_bytes())["rounds"]
    if len(rounds) != 10 or any(len(records) != 50 for records in rounds.values()):
        raise ValueError("Incomplete RoboTwin evaluation manifest")
    pairs = frozenset((r["task"], r["seed"]) for records in rounds.values() for r in records)
    return pairs, frozenset(seed for _, seed in pairs)


@dataclass(frozen=True)
class SimEnvAdapter:
    env_id: str
    backend: str
    worker_module: str
    embodiment: str
    arms: tuple[str, ...]
    width_cm: float | None
    gripper_width_scale: float | None
    cameras: Mapping[str, str]
    supported_starts: frozenset[str] = frozenset({"autonomous"})
    frame: str = ""
    reference_point: str = ""

    @property
    def python_executable(self):
        if self.backend == "libero":
            return os.environ.get("LIBERO_PY_EXECUTABLE") or str(
                current_paths().runtime / "envs/libero-py310/bin/python"
            )
        if self.backend == "inspatio":
            from wmllm.real2sim import inspatio_python

            return str(inspatio_python())
        if self.backend == "robotwin":
            from wmllm.env.robotwin.env import discover_robotwin_runtime

            return discover_robotwin_runtime()[0]
        from wmllm.real2sim import discover_mujoco_python

        return discover_mujoco_python()

    def factory(self):
        from wmllm.env import create_env

        if self.backend == "inspatio":
            # The evaluation backend fixes the module and dev scene in its constructor.
            from wmllm.env.rpc.client import SubprocessRpcEnvBackend
            from wmllm.real2sim import mujoco_environment

            py = self.python_executable
            env = mujoco_environment(py)
            env.update(WM_RUNTIME=str(current_paths().runtime), PYTHONPATH=env["WM_ROOT"])
            return SubprocessRpcEnvBackend(
                [py, "-m", self.worker_module], cwd=env["WM_ROOT"], env=env, timeout_s=180
            )
        kwargs = {"python_executable": self.python_executable} if self.backend == "libero" else {}
        return create_env(self.backend, worker_module=self.worker_module, timeout_s=180, **kwargs)

    @property
    def metadata(self):
        if self.env_id == DEFAULT_ENV:
            return {}
        result = {"env_id": self.env_id}
        if self.backend == "robotwin":
            result.update({key: getattr(self, key) for key in CALIBRATION})
        return result

    def protocol(self, mode, limit, include_subtask=True, *, version=VERSION):
        if self.env_id == DEFAULT_ENV:
            return protocol_for(mode, limit, include_subtask, version=version)
        if version != VERSION or self.width_cm is None:
            raise ValueError("Expected a calibrated generate_v2 profile")
        return EefDeltaProtocol(
            embodiment=self.embodiment,
            arms=self.arms,
            frame=self.frame,
            reference_point=self.reference_point,
            width_cm=self.width_cm,
            gripper_width_scale=self.gripper_width_scale,
            cameras=dict(self.cameras),
            action_mode="fast" if mode == "action" else mode,
            max_steps_per_turn=limit,
            include_subtask=include_subtask,
        )

    def fingerprint(self, settings):
        protocol = self.protocol(
            "actions", settings.get("max_steps_per_turn", 16), settings.get("include_subtask", True)
        )
        return sha256_hex(
            canonical_json(
                [
                    protocol.protocol_id,
                    protocol.render_system(think_mode=ThinkMode.SLOW_FREE),
                    self.arms,
                    self.gripper_width_scale,
                    protocol.include_subtask,
                    protocol.max_steps_per_turn,
                ]
            )
        )

    def measurement(self, arms):
        """Worker boundary. Preserve unrounded measurements for adjacent-state differences."""
        if self.width_cm is None:
            raise ValueError("Expected calibrated gripper")
        state = {}
        for side in self.arms:
            pose, jaw = source_part_keys(side)
            arm = arms[side]
            values = [*(v / 10 for v in arm.position_mm), *quat_xyzw_to_euler_xyz(arm.quaternion_xyzw)]
            state[pose] = dict(zip(("x", "y", "z", "roll", "pitch", "yaw"), values, strict=True))
            width = arm.carriage_mm * self.gripper_width_scale / 10
            if not 0 <= width <= self.width_cm:
                raise ValueError("Width outside physical range")
            state[jaw] = {"width": width}
        return state

    def binding(self, job):
        """Allowlist the only environment-specific fields accepted by both RPCs."""
        if self.backend == "libero":
            return {"suite": "libero_90", "task_id": job["task_id"]}
        if self.backend == "inspatio":
            return {"split": "train", "batch": INSPATIO_BATCH, "views": list(self.cameras)}
        if self.backend == "robotwin":
            return {key: getattr(self, key) for key in CALIBRATION}
        return {}

    def scene(self, job):
        return {
            **{k: job[k] for k in ("scenario", "seed", "start", "intervention", "checkpoint") if k in job},
            **self.binding(job),
        }

    def validate_job(self, job):
        family, seed, start = job["scenario"], job["seed"], job["start"]
        if (
            not isinstance(family, str)
            or not family
            or type(seed) is not int
            or not 0 <= seed < 2**32
            or not isinstance(start, str)
            or start not in self.supported_starts
        ):
            raise ValueError("Invalid generation scene")
        keys = {"id", "scenario", "seed", "start", "request_mode", "next_mode", "max_turns"}
        if self.env_id == DEFAULT_ENV:
            if family not in CHECKPOINTS:
                raise ValueError("Invalid generation scene")
            if start == "failure_recovery":
                keys.add("intervention")
                if job.get("intervention") not in INTERVENTIONS[family]:
                    raise ValueError("Invalid failure intervention")
            elif start == "checkpoint_takeover":
                keys.add("checkpoint")
                if "checkpoint" in job and job["checkpoint"] not in CHECKPOINTS[family]:
                    raise ValueError("Invalid checkpoint")
        elif self.backend == "libero":
            keys.update(("suite", "task_id"))
            index = job.get("task_id")
            if job.get("suite") != "libero_90" or type(index) is not int or not 0 <= index < 90:
                raise ValueError("Only LIBERO-90 training tasks are allowed")
            tasks, excluded = _libero_tasks(current_paths().runtime)
            if family != tasks[index] or family in excluded:
                raise ValueError("Unknown or held-out LIBERO task")
        elif self.backend == "inspatio":
            from wmllm.env.inspatio import scene_config
            from wmllm.env.inspatio.layouts import digest

            keys.update(("batch", "split", "scene_digest"))
            scene = digest(scene_config())
            if (
                family != "piper_retail"
                or job.get("split") != "train"
                or job.get("batch", INSPATIO_BATCH) != INSPATIO_BATCH
                or job.get("scene_digest", scene) != scene
                or seed not in _inspatio_training(current_paths().runtime, scene)
            ):
                raise ValueError("Expected a matching InSpatio train scene")
        elif self.backend == "robotwin":
            pairs, seeds = robotwin_holdout()
            if (family, seed) in pairs or seed in seeds:
                raise ValueError("Held-out RoboTwin task or seed")
            if family not in {name for name, _ in pairs} or self.width_cm is None:
                raise ValueError("Expected a known RoboTwin task and calibrated embodiment")
        if any(not isinstance(k, str) or (k not in keys and not k.startswith("_")) for k in job):
            raise ValueError("Unexpected job fields")

    def check_layouts(self, jobs, hashes, *, history=(), unique_seeds=False):
        return check_layouts(
            jobs,
            hashes,
            history=history,
            unique_seeds=unique_seeds,
            holdout=HOLDOUT if self.env_id == DEFAULT_ENV else (),
        )


_DUAL = ("left", "right")


def _robotwin_cameras(embodiment=""):
    # SAPIEN camera links use forward/left/up. Express their URDF mounts in
    # Robot._trans_endpose axes after global_trans_matrix and delta_matrix.
    name = embodiment.lower().replace(" ", "-")
    if name in ("aloha", "aloha-agilex"):
        up = "0.389 local +x plus 0.921 local +z"
    elif name == "arx-x5":
        up = "0.342 local +x plus 0.940 local +z"
    elif name == "piper":
        up = "0.443 local +x plus 0.896 local +z"
    elif name in ("franka", "franka-panda", "ur5", "ur5-wsg"):
        up = "local +z"
    else:
        up = "mount-dependent"
    cameras = {
        "head_camera": (
            "Fixed overview looking forward and down. Near image center +x points right, "
            "+y up and away, +z up and toward the camera. Image-up is 0.8 world +y plus 0.6 world +z."
        )
    }
    for side in _DUAL:
        cameras[f"{side}_camera"] = (
            f"Moving {side} wrist camera. At home near image center, world +x projects right, "
            f"+y and +z project up. As the wrist rotates, image-right is local -y and image-up is {up}."
        )
    return MappingProxyType(cameras)


SIM_ENV_ADAPTERS = MappingProxyType(
    {
        DEFAULT_ENV: SimEnvAdapter(
            DEFAULT_ENV,
            "bimanual_code",
            "wmllm.env.bimanual_code.generate_worker",
            "FineART Trossen dual-arm robot",
            _DUAL,
            8.8,
            2.0,
            MappingProxyType(TROSSEN_CAMERAS),
            frozenset(STARTS),
        ),
        "libero": SimEnvAdapter(
            "libero",
            "libero",
            "wmllm.env.libero.generate_worker",
            "Franka Panda",
            ("arm",),
            8.0,
            2.0,
            MappingProxyType(
                {
                    "agentview": (
                        "Fixed camera facing the robot, with its base at the top. On the tabletop "
                        "+x points down the image, +y points right and +z projects up. "
                        "For a target to the right at the same depth, increase y."
                    ),
                    "eye_in_hand": (
                        "Moving wrist camera looking along hand +z. When pointing straight down at "
                        "yaw 0, world +x points up the image, +y left and +z toward the lens. "
                        "Image-right follows hand +y and image-up follows hand +x as the wrist rotates."
                    ),
                }
            ),
            frame=(
                "Fixed right-handed world frame with +x forward away from the robot base, "
                "+y to the robot's left and +z up. Tabletop z is about 90 cm in the kitchen, "
                "43.7 cm in the living room and 88.5 cm in the study."
            ),
            reference_point=(
                "Position is the Panda grip site between the fingers near the grasp center, "
                "9.7 cm along hand +z from the hand origin. Angles describe the hand body. "
                "A downward grasp has roll near +/-3.14 rad and pitch near 0."
            ),
        ),
        "inspatio_mujoco": SimEnvAdapter(
            "inspatio_mujoco",
            "inspatio",
            "wmllm.env.inspatio.generate_worker",
            "PiPER dual-arm robot",
            _DUAL,
            8.9,
            1.0,
            MappingProxyType(
                {
                    "front": (
                        "Fixed camera looking forward and down. Near image center +x projects right "
                        "and slightly down, +y up and slightly right into depth, +z nearly straight up "
                        "toward the camera."
                    ),
                    **{
                        f"{side}_wrist": (
                            f"Moving {side} wrist camera. At startup near image center, world +x "
                            "projects right and slightly up, +y up-right and +z up and slightly left. "
                            f"As the wrist rotates, image-right and image-up in local pinch axes are {axes}."
                        )
                        for side, axes in (
                            ("left", "(0.043,-0.999,0.001) and (-0.933,-0.039,0.358)"),
                            ("right", "(0.050,-0.999,-0.012) and (-0.926,-0.051,0.373)"),
                        )
                    },
                }
            ),
            frame=(
                "Both arms share a fixed right-handed world frame with +x roughly from the left "
                "base to the right base, +y forward across the table and +z up. Tabletop z is near 0 cm."
            ),
            reference_point=(
                "Each pose is measured at the pinch site between the fingers, "
                "13.8 cm along local +z from the gripper base."
            ),
        ),
        "robotwin": SimEnvAdapter(
            "robotwin",
            "robotwin",
            "wmllm.env.robotwin.generate_worker",
            "RoboTwin",
            _DUAL,
            None,
            None,
            _robotwin_cameras(),
            frame=(
                "Both arms share a fixed right-handed world frame with +x to the robot's right, "
                "+y forward across the table and +z up. Tabletop z is typically 74 cm."
            ),
            reference_point=(
                "Each pose is the RoboTwin end-effector pose. The gripper center is 12 cm "
                "ahead of the reported position along that arm's local +x."
            ),
        ),
    }
)


def get_sim_adapter(env_id=DEFAULT_ENV, **calibration):
    if not isinstance(env_id, str) or env_id not in SIM_ENV_ADAPTERS:
        raise ValueError(f"Unsupported online simulator: {env_id}")
    adapter = SIM_ENV_ADAPTERS[env_id]
    if not calibration:
        return adapter
    if (
        env_id != "robotwin"
        or set(calibration) != set(CALIBRATION)
        or not isinstance(calibration["embodiment"], str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}", calibration["embodiment"])
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0
            for v in (calibration["width_cm"], calibration["gripper_width_scale"])
        )
    ):
        raise ValueError("Invalid RoboTwin embodiment calibration")
    return replace(adapter, cameras=_robotwin_cameras(calibration["embodiment"]), **calibration)


def adapter_for(record):
    return get_sim_adapter(
        record.get("env_id", DEFAULT_ENV), **{k: record[k] for k in CALIBRATION if k in record}
    )


def _source(
    env_id, tier, engine, runtime, dof, tasks, holdout, *,
    physics_engine, framework, scene_asset, source_kind, embodiments,
    cameras=(), modes=(),
):
    adapter = SIM_ENV_ADAPTERS.get(env_id)
    return {
        "tier": tier,
        "engine": engine,
        "physics_engine": physics_engine,
        "framework": framework,
        "scene_asset": scene_asset,
        "source_kind": source_kind,
        "embodiments": embodiments,
        "runtime": runtime,
        "dof": dof,
        "tasks": tasks,
        "holdout": holdout,
        "cameras": tuple(adapter.cameras) if adapter else cameras,
        "modes": tuple(sorted(adapter.supported_starts)) if adapter else modes,
    }


SIM_EXPANSION_CATALOG = {
    DEFAULT_ENV: _source(
        DEFAULT_ENV,
        "P0",
        "MuJoCo",
        "fineart-mujoco-py310",
        "VX300s 2 × 6",
        "5 task families",
        "Exclude 114 evaluation seeds, Pilot, Batch 1 and all matching layouts",
        physics_engine="MuJoCo",
        framework="原生 IK / 阻抗控制",
        scene_asset="FineART Bimanual",
        source_kind="自研",
        embodiments=("Trossen VX300s",),
    ),
    "libero": _source(
        "libero",
        "P1",
        "MuJoCo / Robosuite",
        "libero-py310",
        "Franka Panda 7",
        "LIBERO-90 (90 tasks)",
        "Exclude spatial, object, goal, 10 and all LIBERO-Plus variants",
        physics_engine="MuJoCo",
        framework="Robosuite",
        scene_asset="LIBERO-90",
        source_kind="开源",
        embodiments=("Franka Panda",),
    ),
    "inspatio_mujoco": _source(
        "inspatio_mujoco",
        "P1",
        "MuJoCo",
        "inspatio-py312",
        "PiPER 2 × 6",
        "128 training layouts",
        "Require matching retail scene digest, pinned batch and train partition",
        physics_engine="MuJoCo",
        framework="自研控制接口",
        scene_asset="InSpatio Retail",
        source_kind="自研",
        embodiments=("AgileX PiPER",),
    ),
    "robotwin": _source(
        "robotwin",
        "P1",
        "SAPIEN / PhysX / CuRobo",
        "robotwin",
        "Aloha, ARX-X5, PiPER, UR5 2 × 6 or Franka 2 × 7",
        "50 tasks",
        "Exclude NanoAstra seeds and task/seed pairs from all 10 rounds",
        physics_engine="PhysX",
        framework="SAPIEN + CuRobo",
        scene_asset="RoboTwin 2.0",
        source_kind="开源",
        embodiments=("Aloha", "AgileX PiPER", "ARX-X5", "UR5", "Franka Panda"),
    ),
    "simpler": _source(
        "simpler",
        "P2",
        "SAPIEN / ManiSkill2",
        "simpler-py310",
        "WidowX-250S 6 or Google Robot 7",
        "Bridge V2 kitchen and RT-1 drawer / pick-and-place",
        "Independent training scenes, exclude evaluation initializations",
        physics_engine="PhysX",
        framework="SAPIEN + ManiSkill2",
        scene_asset="SimplerEnv",
        source_kind="开源",
        embodiments=("WidowX-250S", "Google Robot"),
        cameras=("external",),
        modes=("planned_online",),
    ),
    "nero_mujoco": _source(
        "nero_mujoco",
        "P2",
        "MuJoCo",
        "swift-py311",
        "AgileX Nero 2 × 7",
        "36 pouring combinations and Foldyard demonstrations",
        "Separate vessels, layouts and demonstration trajectories",
        physics_engine="MuJoCo",
        framework="自研控制与示教接口",
        scene_asset="Nero Granular & Foldyard",
        source_kind="自研",
        embodiments=("AgileX Nero",),
        cameras=("head",),
        modes=("planned_online", "demonstration"),
    ),
    "spar_cosft_sim": _source(
        "spar_cosft_sim",
        "P3",
        "Recorded RoboCasa / CALVIN / RoboDojo",
        "offline",
        "Franka 7 or ARX-X5 2 × 6",
        "24 kitchen classes, 5-subtask sequences and bimanual manipulation",
        "Separate source, original episode and task partitions",
        physics_engine="—",
        framework="录像、状态与控制回放",
        scene_asset="RoboCasa / CALVIN / RoboDojo",
        source_kind="开源离线",
        embodiments=("Franka Panda", "ARX-X5"),
        cameras=("source-specific exterior and wrist",),
        modes=("offline",),
    ),
}
