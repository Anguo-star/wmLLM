"""RoboTwin collection with native SAPIEN measurements, planning and goal checks."""

from dataclasses import replace

from wmllm.api.types import TaskSpec
from wmllm.dataset.cot.sim_adapters import get_sim_adapter, robotwin_holdout
from wmllm.env.libero._generation import AutonomousWorker, Rejected
from wmllm.env.rpc.server import StdioJsonRpcServer
from wmllm.eval.benchmarks.track_b.replay import state_digest

from .worker import RoboTwinWorkerBackend

_EMBODIMENTS = {
    "aloha": "aloha-agilex",
    "aloha-agilex": "aloha-agilex",
    "arx-x5": "ARX-X5",
    "piper": "piper",
    "franka": "franka-panda",
    "franka-panda": "franka-panda",
    "ur5": "ur5-wsg",
    "ur5-wsg": "ur5-wsg",
}


class CalibratedBackend(RoboTwinWorkerBackend):
    def _load_task_args(self, task_name, task_config):
        import yaml

        args, limit = super()._load_task_args(task_name, task_config)
        if args["embodiment"] != [self.model]:
            directory = self.robotwin_root / "assets/embodiments" / self.model
            config = yaml.safe_load((directory / "config.yml").read_text())
            # Separate single-arm assets use two bases 60 cm apart.
            args.update(
                dual_arm_embodied=False,
                embodiment=[self.model, self.model, 0.6],
                embodiment_dis=0.6,
            )
            for side in ("left", "right"):
                args[side + "_robot_file"] = str(directory)
                args[side + "_embodiment_config"] = config
        return args, limit


class GenerateWorker(AutonomousWorker):
    worker = None

    def _bind(
        self, scenario, seed, start, *, embodiment, width_cm, gripper_width_scale
    ):
        pairs, seeds = robotwin_holdout()
        if len(pairs) != 500 or len(seeds) != 44:
            raise ValueError("Incomplete RoboTwin holdout")
        self.adapter = get_sim_adapter(
            "robotwin",
            embodiment=embodiment,
            width_cm=width_cm,
            gripper_width_scale=gripper_width_scale,
        )
        self.adapter.validate_job({"scenario": scenario, "seed": seed, "start": start})
        name = embodiment.lower().replace(" ", "-")
        if name not in _EMBODIMENTS:
            raise ValueError("Unknown RoboTwin embodiment")
        self.model = _EMBODIMENTS[name]

    def _reset(self, scenario, seed):
        if self.worker is None:
            self.worker = CalibratedBackend()
        self.worker.model = self.model
        self.instruction = scenario.replace("_", " ")
        self.obs = self.worker.reset(
            TaskSpec(
                task_id=scenario,
                instruction=self.instruction,
                env_name="robotwin",
                seed=seed,
                init_kwargs={"interactive": True, "takeover": True},
            )
        )
        physical = self.worker.rpc_physical_state()
        return state_digest({"arms": physical["arms"], "objects": physical["objects"]})

    def _arms(self):
        # A closed jaw may have negative preload. UR5's finger axis runs in reverse.
        result = {}
        for side, arm in self.obs.arms.items():
            lo, hi = getattr(self.worker._task_env.robot, side + "_gripper_scale")
            carriage = arm.carriage_mm if hi > lo else -arm.carriage_mm
            limit = self.adapter.width_cm * 10 / self.adapter.gripper_width_scale
            result[side] = replace(arm, carriage_mm=max(0.0, min(limit, carriage)))
        return result

    def _hash(self):
        return self.worker.rpc_physical_state()["state_hash"]

    def _frames(self):
        self.obs = self.worker._extract_observation()
        return {
            f.camera: f.image_base64
            for f in self.obs.frames
            if f.camera in self.adapter.cameras
        }

    def _advance(self, batch, targets, final):
        worker = self.worker
        env = worker._task_env
        commands = {}
        for side, cmds in batch.steps[0].items():
            lo, hi = getattr(env.robot, side + "_gripper_scale")
            opening = targets[side].carriage_mm / 1000
            value = (
                ((opening if hi > lo else -opening) - lo) / (hi - lo)
                if opening
                else 0.0
            )
            if any(c.kind == "grip" for c in cmds) and not 0 <= value <= 1:
                raise Rejected("OUT_OF_RANGE", [side])
            commands[side] = tuple(
                replace(c, value=value, unit="target_01") if c.kind == "grip" else c
                for c in cmds
            )
        t0 = worker._elapsed_s
        result = worker.step(replace(batch, steps=(commands,)))
        self.obs = result.observation
        if result.execution_error:
            plans = result.info["plans"]
            failed = (
                [s for s, v in plans[-1].items() if v not in ("Hold", "Success")]
                if plans
                else []
            )
            if not failed:
                raise RuntimeError(result.execution_error)
            raise Rejected("PLANNING_FAILED", failed)
        self.success = worker._eval_success or env.eval_success
        return round((worker._elapsed_s - t0) / env.scene.get_timestep())

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None


if __name__ == "__main__":
    StdioJsonRpcServer(GenerateWorker).serve_forever()
