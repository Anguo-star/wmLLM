"""Judge isolation, physical and virtual budgets and the public model boundary."""

import json
from types import SimpleNamespace

import pytest

from wmllm.agent.rua import CLEAN, SIM, Budget, Driver, Shadow, tools_for
from wmllm.eval.benchmarks import results, rua
from wmllm.eval.benchmarks.types import RunRequest

RAW = {
    "images": {"head": "data:image/png;base64,YQ==", "secret": "data:image/png;base64,Yg=="},
    "proprio": [1, 2],
    "feedback": "secret",
    "success": True,
    "reward": 1,
    "goal": "secret",
    "reference_trajectory": "secret",
    "cameras": {"extra": "secret"},
}


def policy(calls):
    seq = iter(calls)

    def decide(current, reply, tools):
        text = json.dumps([current, reply])
        assert all(
            k not in text
            for k in ("secret", "reward", "success", "goal", "reference_trajectory", "Yg==")
        )
        return next(seq)

    return decide


def test_clean_tools_and_submission():
    driver = Driver("rua-clean", "default", Budget(10, 5), ["head"], 2)
    assert driver.tools == CLEAN == ("capture_scene", "move", "hold", "finish")
    decide = policy(
        [
            {"tool": "capture_scene"},
            {"tool": "move", "action": [0, 1]},
            {"tool": "hold"},
            {"tool": "finish"},
        ]
    )
    assert driver.next_actions(RAW, [2, 3], decide) == [[0, 1]]
    assert driver.next_actions(RAW, [2, 3], decide) == [[2, 3]]
    assert driver.next_actions(RAW, [2, 3], decide) == []
    assert driver.finished and driver.usage.steps == 2 and driver.usage.calls == 4


@pytest.mark.parametrize(
    "invalid",
    [
        "oops",
        None,
        {"tool": "unknown"},
        {"tool": "finish", "success": True},
        {"tool": "move", "action": [False, 0]},
        {"tool": "move", "action": [float("nan"), 0]},
        {"tool": "simulate", "actions": [[1, 1]]},
    ],
)
def test_invalid_calls_cost_budget(invalid):
    driver = Driver("rua-clean", "default", Budget(2, 1), ["head"], 2)
    assert driver.next_actions(RAW, [0, 1], policy([invalid, invalid])) == []
    assert driver.usage.calls == driver.usage.invalid == 2 and not driver.usage.steps


def test_independent_replica_and_sim_budget():
    primary = []
    with pytest.raises(RuntimeError):
        Shadow(primary, lambda: primary, None, ()).simulate([[1, 1]])
    closed = []

    class Replica:
        def step(self, action):
            closed.append(action)
            return RAW

        def close(self):
            closed.append("close")

    shadow = Shadow(primary, Replica, lambda obs: obs, ["head"])
    driver = Driver("rua-sim", "default", Budget(9, 3, 1), ["head"], 2, shadow=shadow)
    assert driver.tools == SIM == ("observe", "estimate_scene", "simulate", "execute_chunk", "compare")
    sample = {"tool": "simulate", "actions": [[0, 1]]}
    decide = policy(
        [
            {"tool": "observe"},
            {"tool": "estimate_scene"},
            sample,
            sample,
            {"tool": "compare"},
            {"tool": "execute_chunk", "actions": [[1, 1], [2, 2]]},
            {"submit": True},
        ]
    )
    assert driver.next_actions(RAW, [], decide) == [[1, 1], [2, 2]]
    assert driver.next_actions(RAW, [], decide) == []
    assert closed == [[0, 1], "close"] and not primary
    assert driver.usage.simulated_steps == driver.usage.invalid == 1 and driver.usage.calls == 7


def test_ablation_no_silent_downgrade():
    with pytest.raises(ValueError):
        Driver("rua-sim", "default", Budget(2, 1), [], 1)
    assert "simulate" not in tools_for("rua-sim", "no-simulate")
    driver = Driver("rua-sim", "no-simulate", Budget(2, 1), [], 1)
    driver.next_actions(RAW, [], policy([{"tool": "simulate", "actions": [[1]]}, {"submit": True}]))
    assert driver.usage.invalid == 1 and driver.usage.simulated_steps == 0


def test_audit_is_posthoc(tmp_path, monkeypatch):
    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    sent = []

    def complete(model, parts, budget):
        sent.append(json.dumps(parts))
        return '{"tool":"finish"}'

    monkeypatch.setattr(rua, "complete", complete)
    episode = rua.Episode(
        RunRequest("inspatio", execution_mode="rua-clean"), sink, "case", "pick", "joint", ["head"], 2, 3
    )
    assert episode.actions(RAW, []) == []
    episode.audit(False)
    assert len(sent) == 1 and "secret" not in sent[0] and "reward" not in sent[0]
    logs = sink.upstream / "rua"
    assert {p.stem for p in logs.iterdir()} == {"audit", "tools", "decisions"}
    assert results.records(logs / "audit.jsonl")[0]["correct"] is False


def test_shadow_sim_no_outcome_or_extra_camera():
    from wmllm.agent.world_model import ShadowSimFutureSimulator
    from wmllm.api.types import CameraFrame

    def frame(camera):
        return CameraFrame(camera=camera, image_base64="YQ==", mime_type="image/png")

    shadow = SimpleNamespace(
        step=lambda _: SimpleNamespace(
            success=True,
            feedback="secret",
            execution_error=None,
            observation=SimpleNamespace(frames=[frame("head"), frame("secret")]),
        )
    )
    restored = []
    simulator = ShadowSimFutureSimulator(
        shadow, snapshot_fn=lambda e: 1, restore_fn=lambda e, s: restored.append(s)
    )
    pred = simulator.simulate(None, SimpleNamespace(frames=[frame("head")]), None)
    assert restored == [1] and [f.camera for f in pred.predicted_frames] == ["head"]
    assert "secret" not in json.dumps(pred.to_dict()) and pred.score is None


def test_estimate_and_compare_use_pixels_only():
    import numpy as np

    from wmllm.agent.rua.tools import compare, estimate_scene

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    a = {"images": {"head": rua.rgb(frame)}, "proprio": [0.25]}
    frame[:16, :16] = 255
    b = {"images": {"head": rua.rgb(frame)}, "proprio": [0.5]}
    assert estimate_scene(b)["contrast_centroid_xy_01"] == {"head": [0.25, 0.25]}
    assert compare(a, b)["mean_absolute_rgb_delta"] == {"head": 0.25}
    assert compare(a, b)["proprio_delta"] == [0.25]


def test_robotwin_clean_client_keeps_judge_private(tmp_path, monkeypatch):
    import numpy as np

    from wmllm.eval.benchmarks.adapters.robotwin import CleanClient

    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    client = CleanClient(
        RunRequest("robotwin", execution_mode="rua-clean"), sink, SimpleNamespace(step_lim=12)
    )
    client.call("prepare_case", {"task_name": "test", "seed": 100000})
    raw = {
        "instruction": "pick",
        "vision": {
            "cam_head": {"color": np.zeros((1, 1, 3), dtype=np.uint8)},
            "cam_third_view": {"color": "secret"},
        },
        "state": {
            f"{side}_{part}_joint_state": [0] for side in ("left", "right") for part in ("arm", "ee")
        },
        "reward": 99,
    }
    client.call("update_obs", raw)
    prompts = []

    def complete(model, parts, budget):
        prompts.append(json.dumps(parts))
        return '{"tool":"finish"}'

    monkeypatch.setattr(rua, "complete", complete)
    assert client.actions() == []
    client.call("trial_end", {"success": False})
    assert len(prompts) == 1 and all(
        k not in prompts[0] for k in ("secret", "cam_third_view", "success", "reward")
    )
    assert results.records(sink.upstream / "rua/audit.jsonl")[0]["correct"] is False
