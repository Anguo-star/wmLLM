"""Check the skill boundary without loading any assets, model weights or simulator."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from wmllm.env.inspatio.skills import RetailSkills, skill


@dataclass
class Tick:
    metadata: dict
    gripper_targets: dict
    joint_targets: dict


def setup_episode():
    phases = iter(["approach", "close", "squeeze", "carry", "lower", "release", "retract", "done"])
    log = []

    def act(obs):
        return Tick({"phase": next(phases), "arm": "left"}, {"left": 0.0}, {})

    def step(action):
        log.append(action)
        worker.obs = SimpleNamespace(step=len(log))
        return action.metadata["phase"] == "done"

    def finalize():
        worker.result = {"task_success": False}

    worker = SimpleNamespace(
        _tick=step,
        placement=None,
        obs=SimpleNamespace(step=0),
        result=None,
        rpc_finalize=finalize,
        max_steps=30,
        _observe=lambda: worker.obs,
    )
    # Bypass only the native policy loader, exercise the actual boundary and physics dispatch.
    engine = RetailSkills.__new__(RetailSkills)
    engine.controller = SimpleNamespace(act=act, reset=lambda _: None)
    engine.pending = None
    engine.loose = False
    return engine, worker, log


@pytest.mark.parametrize("grip", ["loose", "grasp"])
def test_motion_never_auto_completes_the_next_skill(grip):
    engine, w, log = setup_episode()
    for name, count in [("left", 1), (grip, 2), ("carry", 2), ("release", 1), ("park", 2)]:
        tick = engine.run(w, name)
        assert tick.executed_steps == count
        assert tick.terminated == (name == "park")
    assert [a.metadata["phase"] for a in log] == [
        "approach",
        "close",
        "squeeze",
        "carry",
        "lower",
        "release",
        "retract",
        "done",
    ]
    assert log[3].gripper_targets["left"] == (0.079 if grip == "loose" else 0)


@pytest.mark.parametrize(
    "name,reason",
    [("right", "no_target_on_selected_side"), ("park", "skill_precondition"), ("stop", None)],
)
def test_no_target_no_implicit_motion(name, reason):
    engine, w, log = setup_episode()
    tick = engine.run(w, name)
    assert not log and tick.terminated and not tick.success
    assert tick.execution_error == reason
    with pytest.raises(ValueError):
        skill("invalid")


def test_console_can_retry_only_a_rejected_request_without_motion():
    engine, w, log = setup_episode()
    blocked = engine.run(w, "grasp", retry_rejected=True)
    assert blocked.execution_error == "skill_precondition"
    assert not blocked.terminated and not log and w.result is None
    assert engine.run(w, "left", retry_rejected=True).executed_steps == 1
    assert engine.run(w, "stop", retry_rejected=True).terminated
    assert not w.result["task_success"]


def test_skip_blocked_without_moving_and_reset_discards_queued_motion():
    engine, w, log = setup_episode()
    assert engine.run(w, "left").executed_steps == 1
    assert engine.run(w, "carry").execution_error == "skill_precondition"
    assert len(log) == 1
    engine.reset(SimpleNamespace(task_info=dict))
    assert engine.pending is None and not engine.loose


def test_audited_physics_is_required_for_positive_and_negative_examples():
    from examples.real2sim.run_inspatio_episode import consistent

    check = {"success": False, "reward": 0, "safe": True, "penetration_mm": 2.0}
    assert consistent(False, 0, True, 2, check)
    assert not consistent(False, 0, False, 0, check)
    assert not consistent(False, 0, True, 2.001, check)
    for change in ({"success": True}, {"reward": -0.2}, {"safe": False}, {"penetration_mm": 2.001}):
        assert not consistent(False, 0, True, 0, check | change)


def test_exploration_preserves_grasp_probability_and_gradients():
    torch = pytest.importorskip("torch")
    from examples.real2sim.run_inspatio_episode import exploration_logits
    from wmllm.env.inspatio.skills import SKILLS

    strong, weak = SKILLS.index("grasp"), SKILLS.index("loose")
    logits = torch.arange(len(SKILLS), 0, -1, dtype=torch.float32)[None, :].requires_grad_()
    base = exploration_logits(logits, 1).softmax(-1)
    mixed = exploration_logits(logits, 5).softmax(-1)
    others = [i for i in range(len(SKILLS)) if i not in (strong, weak)]
    torch.testing.assert_close(mixed[:, others], base[:, others])
    assert base[0, weak] < mixed[0, weak] < mixed[0, strong]
    (mixed[0, strong].log() - mixed[0, weak].log()).backward()
    assert logits.grad[0, strong] > 0 and logits.grad[0, weak] < 0


def test_a_miss_never_earns_credit_for_beating_an_invalid_command():
    from examples.real2sim.run_inspatio_episode import advantages

    miss = {"reward": 0, "verified": True, "success": False}
    error = {**miss, "reward": -0.2}
    win = {**miss, "reward": 1, "success": True}
    suspect = {**win, "verified": False}
    assert advantages([miss, miss, error, error]) == [0] * 4
    assert advantages([suspect, error, miss, miss]) == [0] * 4
    assert advantages([win] * 4) == [0] * 4
    assert advantages([win, suspect, error, miss]) == pytest.approx([11 / 15, 0, -7 / 15, -4 / 15])


def test_early_drop_during_merged_carry_never_sends_queued_release():
    engine, w, log = setup_episode()
    w.placement = (0, 0)
    engine.controller.phase = "carry"
    engine.controller.arm = "left"
    engine.controller.act = lambda obs: Tick({"phase": "carry"}, {"left": 0}, {})
    engine.controller._abort_drop = lambda *args: Tick({"phase": "release"}, {"left": 0.08}, {})
    tick = w._tick

    def slipping(cmd):
        tick(cmd)
        w.obs.gripper_pos = {"left": 0.0}
        w.obs.sim_time_s = w.obs.step / 250
        return False

    w._tick = slipping
    outcome = engine.run(w, "carry")
    assert outcome.executed_steps == 4 and not outcome.terminated
    assert all(cmd.metadata["phase"] == "carry" for cmd in log)
    assert engine.pending.metadata["phase"] == "release"


def test_skill_rpc_stops_at_boundary_and_rejects_mixed_controls():
    from wmllm.api import ActionChunk
    from wmllm.env import RpcProtocolError, create_env
    from wmllm.env.inspatio import NAME, public_tasks, task_dir
    from wmllm.env.inspatio.judges import lift_task

    if not (task_dir() / "task_contract.yaml").is_file():
        pytest.skip("optional PiPER task")
    task = public_tasks(views=())[0]
    env = create_env(NAME)
    try:
        env.reset(lift_task(task))
        with pytest.raises(RpcProtocolError, match="placement"):
            env.step(skill("left"))
        env.reset(task)
        tick = env.step(skill(task.init_kwargs["regime"].removeprefix("public_")))
        assert not tick.terminated and tick.executed_steps > 0
        assert not env.privileged_state()["evaluated"]
        with pytest.raises(RpcProtocolError, match="mix"):
            env.step(ActionChunk.from_vectors([[0]]))
        rejected = env.step(skill("carry"))
        assert rejected.execution_error == "skill_precondition" and rejected.executed_steps == 0
        assert rejected.terminated and not env.finalize()["task_success"]
        env.reset(task)
        assert env.step(skill("stop")).executed_steps == 0
    finally:
        env.close()
