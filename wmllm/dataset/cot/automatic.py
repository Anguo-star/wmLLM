"""Record Trossen reference actions and actual simulator receipts, one waypoint at a time."""

import base64
import json
from contextlib import closing
from dataclasses import replace

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.dataset.fineart_fast import CAMERAS

from .review import layout
from .trajectory import write_trajectory

MAX_COUNT = 20


def create_env(*args, **kwargs):
    from wmllm.env import create_env as factory

    return factory(*args, **kwargs)


def validate_range(count, start_seed):
    if type(count) is not int or not 1 <= count <= MAX_COUNT:
        raise ValueError(f"每批自动采集 1 至 {MAX_COUNT} 局")
    if type(start_seed) is not int or not 0 <= start_seed <= 2**32 - count:
        raise ValueError("整批布局种子须在 0 至 4294967295 之间")


def _frame(obs, time):
    return {
        "step": obs.step_index,
        "time": round(time, 6),
        "actual": obs.to_state_payload(),
        "grip": {side: arm.carriage_mm for side, arm in obs.arms.items()},
        "images": {
            f.camera: base64.b64decode(f.image_base64, validate=True)
            for f in obs.frames
            if f.image_base64
        },
    }


def _record(env, task, question, source_layout_id, episodes):
    obs = env.reset(task)
    initial = env.privileged_state()
    before = _frame(obs, initial["time"])
    steps = initial["reference_steps"]
    if not steps:
        raise ValueError("该场景没有参考动作")
    name = task.init_kwargs["scenario_name"]
    scene = f"{name}_s{task.seed:04d}"
    identity = {
        "episode_id": f"reference_{scene}",
        "layout_id": layout(name, initial["world_state"]),
        "source_scene_id": scene,
        "source_layout_id": source_layout_id,
        "question_id": question,
        "seed": task.seed,
    }
    protocol = FineARTEeDeltaProtocol(position_unit="cm")
    executed = 0
    for turn, step in enumerate(steps, 1):
        action = {
            "position_unit": protocol.position_unit,
            "rotation_unit": "deg",
            "grip_unit": "mm",
            "steps": [step],
        }
        outcome = env.step(protocol.parse_response(json.dumps(action)))
        after = _frame(outcome.observation, env.privileged_state()["time"])
        ticks = outcome.executed_steps
        executed += ticks
        error = outcome.execution_error
        yield {
            **identity,
            "environment": "sim",
            "task": task.instruction,
            "turn": turn,
            "action": action,
            "expected_views": [camera for camera, _ in CAMERAS],
            "before": before,
            "after": after,
            "executed": ticks > 0,
            "feedback": {
                "ticks": ticks,
                "error": error,
                "task_success": outcome.success,
                "terminated": outcome.terminated,
                "truncated": outcome.truncated,
            },
        }
        if error or not ticks or outcome.terminated or outcome.truncated:
            break
        before = after
    episodes.append(
        dict(
            identity,
            planned=len(steps),
            recorded=turn,
            executed=executed,
            task_success=outcome.success is True,
            error=error,
        )
    )


def automatic(question, count, out, bank_config=None, start_seed=None) -> dict:
    """Run consecutive seeded layouts without screening or retrying failed trials."""
    from wmllm.env.bimanual_code import ALL_SCENARIO_NAMES
    from wmllm.workflow.native import bank, episode

    tasks = episode.scenes(None)
    items = bank.catalog(tasks, config=bank_config)["items"]
    case = next((item for item in items if item["id"] == question), None)
    if case is None:
        raise ValueError("找不到自动采集对应的题目")
    base = tasks[case["scene"]]
    name = case["task"]
    if (
        base.env_name != "bimanual_code"
        or name not in ALL_SCENARIO_NAMES
        or name != base.init_kwargs.get("scenario_name")
        or case["instruction"] != base.instruction
    ):
        raise ValueError("该题没有配套的 Trossen 参考动作")
    start = case["seed"] if start_seed is None else start_seed
    validate_range(count, start)
    episodes = []

    def rows(env):
        original = tasks[f"bimanual_code/{name}"]
        for seed in range(start, start + count):
            task_id = name if seed == original.seed else f"{name}-{seed}"
            task = replace(
                base,
                task_id=task_id,
                seed=seed,
                init_kwargs=dict(base.init_kwargs, seed=seed),
            )
            yield from _record(
                env, task, question, f"bimanual_code/{task_id}", episodes
            )

    with closing(create_env(base.env_name, worker_module=__name__)) as env:
        trajectory = write_trajectory(out, rows(env))
    successes = sum(e["task_success"] for e in episodes)
    return {
        "question": question,
        "scenario": name,
        "count": count,
        "seed_start": start,
        "seed_end": start + count - 1,
        "successes": successes,
        "failures": count - successes,
        "recorded": sum(e["recorded"] for e in episodes),
        "executed": sum(e["executed"] for e in episodes),
        "trajectory": trajectory.name,
        "episodes": episodes,
    }


if __name__ == "__main__":
    # The ordinary simulator never sends a reference plan to an agent. Only this
    # collection worker compiles one during reset, inside the MuJoCo interpreter.
    from wmllm.api.causal import compile_skill_chain_to_ee_delta_payload
    from wmllm.env.bimanual_code.worker import BimanualCodeWorkerBackend
    from wmllm.env.rpc.server import StdioJsonRpcServer

    class ReferenceWorker(BimanualCodeWorkerBackend):
        def reset(self, task):
            obs = super().reset(task)
            self._last_info["reference_steps"] = (
                compile_skill_chain_to_ee_delta_payload(
                    self._instance.nominal_skills,
                    obs.arms,
                    position_unit="cm",
                    orientation_fn=self._engine.make_6dof_orientation_fn(),
                )["steps"]
            )
            return obs

        def privileged_state(self):
            return dict(super().privileged_state(), time=self._engine.data.time)

    raise SystemExit(StdioJsonRpcServer(ReferenceWorker).serve_forever())
