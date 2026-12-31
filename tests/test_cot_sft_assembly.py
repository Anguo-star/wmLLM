"""Generated examples must preserve the calibrated wire profile in both SFT views."""

import json
from dataclasses import replace

import pytest

from wmllm.api.types import ArmState
from wmllm.dataset.cot.annotate.generate import build_request
from wmllm.dataset.cot.sft_assembly import adapt_generated, assemble_sft
from wmllm.dataset.cot.sim_adapters import get_sim_adapter
from wmllm.dataset.cot.validation.generate import compact, measured_outcome
from wmllm.protocols.robot_profile import source_part_keys


@pytest.mark.parametrize(
    "profile,reading,full",
    [
        (get_sim_adapter(), 44, 8.8),
        (get_sim_adapter("libero"), 40, 8.0),
        (get_sim_adapter("inspatio_mujoco"), 89, 8.9),
        (get_sim_adapter("robotwin", embodiment="Piper", width_cm=8.9, gripper_width_scale=1.0), 89, 8.9),
    ],
    ids=["trossen", "panda", "piper", "robotwin-piper"],
)
def test_generated_profile_projection(profile, reading, full):
    def state(mm):
        return profile.measurement(
            {
                name: ArmState(position_mm=(10, 20, 30), quaternion_xyzw=(0, 0, 0, 1), carriage_mm=mm)
                for name in profile.arms
            }
        )

    before, after = state(reading), state(reading - 5)
    arm, gripper = source_part_keys(profile.arms[0])
    assert before[gripper]["width"] == full
    outcome = measured_outcome(before, after)
    assert outcome[gripper]["width"] == -0.5 * profile.gripper_width_scale
    frames = {name: "ZmFrZQ==" for name in reversed(profile.cameras)}
    obs = {"frames": frames, "state": before}
    history = {"execution": {"feedback": {}, "step_records": [{"advanced": True, "action": {arm: {"z": 1}}}]}}
    request, slow, fast = build_request(
        "Close on the block", obs, [history], mode="action", limit=16, effort="medium", profile=profile
    )
    assert [f.camera for f in request.frames] == list(profile.cameras)
    control = compact({"subtask": "Grip", "action": {gripper: {"width": -1.0}}})
    text = (
        "The block rests on the table between the open fingers. Closing the gripper by 1 cm "
        "will reduce the clearance while keeping the wrist steady so that the block stays supported."
    )
    row = {
        **profile.metadata,
        "observation": obs,
        "messages": slow,
        "request_mode": "action",
        "instruction": "Close on the block",
        "supervision": {"loss": True},
        "feedback_in": {},
        "teacher_reply": {"raw_text": f"<think>\n{text}\n</think>\n\n{control}"},
        "execution": {"measured_outcomes": [outcome]},
        "max_steps_per_turn": 16,
        "include_subtask": True,
        "episode_id": "ep",
        "layout_hash": "a" * 64,
        "turn": 2,
    }
    spec = adapt_generated(row)
    assert assemble_sft(spec)["messages"][:-1] == slow
    sample = assemble_sft(spec, think_mode="fast")
    assert sample["messages"][:-1] == fast
    assert json.loads(sample["messages"][-1]["content"])["rollout"][0]["outcome"] == outcome
    with pytest.raises(ValueError, match="Image count"):
        assemble_sft(replace(spec, images=spec.images[:-1]))
    frames["future"] = "ZmFrZQ=="
    with pytest.raises(ValueError, match="camera"):
        adapt_generated(row)
    with pytest.raises(ValueError, match="Width"):
        state(reading + 1)
