"""PiPER language skills. One decision authorizes only one segment of the RGB-D controller."""

from dataclasses import replace
from hashlib import sha256

from wmllm.api import ActionChunk, StepOutcome

# World XY offsets in metres for the calibrated PiPER basket. Front faces the camera.
PLACEMENTS = {"center": (0.0, 0.0), "front_left": (-0.022, -0.052), "front_right": (0.022, -0.052)}
SKILLS = ("left", "right", "grasp", "carry", "release", "park", "loose", "stop")
# The native controller may emit the next trajectory's first tick during a blend.
_SEGMENT = {
    "approach": "approach",
    "close": "grasp",
    "squeeze": "grasp",
    "carry": "carry",
    "lower": "carry",
    "release": "release",
    "retract": "park",
    "park": "park",
    "done": "park",
}


def skill(name):
    if name not in SKILLS:
        raise ValueError(f"Unknown retail skill: {name}")
    return ActionChunk(metadata={"skill": name})


class RetailSkills:
    def __init__(self, root, digest, env):
        from r2s2r.code_policy.evaluate import load_policy

        path = "policies/qwen_pickbin.py"
        if sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError("Unverified RGB-D motion controller")
        self.controller, _ = load_policy(path, root, env.task_info())
        self.reset(env)

    def reset(self, env):
        self.controller.reset(env.task_info())
        self.pending = None
        self.loose = False

    def run(self, worker, name, *, retry_rejected=False):
        if name not in SKILLS:
            raise ValueError(f"Unknown retail skill: {name}")
        count = 0
        done = name == "stop"
        error = None
        cmd = self.pending
        part = {"left": "approach", "right": "approach", "loose": "grasp"}.get(name, name)
        if not done and worker.placement is not None and self.controller.phase == "scan":
            from .placement import plan

            try:
                plan(self.controller, worker.obs, worker.placement)
            except ValueError as exc:
                error = str(exc)
        empty = 0
        while not done and not error and worker.obs.step < worker.max_steps:
            if cmd is None:
                cmd = self.controller.act(worker.obs)
            phase = cmd.metadata["phase"]
            if _SEGMENT.get(phase) != part:
                if not count:
                    error = "no_target" if phase == "scan" else "skill_precondition"
                break
            if part == "approach" and cmd.metadata["arm"] != name:
                error = "no_target_on_selected_side"
                break
            # A light grasp leaves a 79 mm gap. Never silently tighten it during transfer.
            self.loose |= name == "loose"
            if self.loose:
                cmd = replace(
                    cmd, gripper_targets={s: max(g, 0.079) for s, g in cmd.gripper_targets.items()}
                )
            done = worker._tick(cmd)
            count += 1
            cmd = None
            # The upstream guard only covers reach/lower. Catch loss during merged carry too.
            if part == "carry" and worker.placement is not None:
                side = self.controller.arm
                gap = worker.obs.gripper_pos[side]
                empty = empty + 1 if gap < 0.005 else 0
                if empty >= 4:
                    cmd = self.controller._abort_drop(side, gap, worker.obs.sim_time_s)
                    break
        self.pending = cmd
        expired = not done and worker.obs.step >= worker.max_steps
        obs = worker._observe()
        # Only a rejected request with no motion may be reconsidered in place.
        terminated = done or bool(error and (count or not retry_rejected))
        if terminated or expired:
            worker.rpc_finalize()
        return StepOutcome(
            observation=obs,
            executed_steps=count,
            terminated=terminated,
            truncated=expired,
            execution_error=error,
            success=worker.result["task_success"] if worker.result else None,
        )
