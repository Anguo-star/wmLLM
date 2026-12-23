import hashlib

import pytest

from wmllm.dataset.spar import sample
from wmllm.eval.benchmarks.track_b.prompting import (
    ControlPromptInput,
    CounterfactualPromptInput,
    IdmPromptInput,
    NextStatePromptInput,
    Prompt,
    PublicObservation,
    render_prompt,
)
from wmllm.protocols.robot_profile import robot_profiles
from wmllm.protocols.robot_system_prompt import prompt_revision

NAMES = ["head", "left_wrist", "right_wrist"]
STATE = {
    s: {"position_cm": [1.2, 3, 0], "rpy_deg": [20, 30, 0], "measured_opening": 0.6}
    for s in ("left", "right")
}
STEP = {"left": ["move x +4.0"], "right": ["wait"]}


@pytest.mark.parametrize("view", ["control", "future_action", "next_state", "idm", "transition_idm"])
def test_exact_spar_alignment(view):
    assert prompt_revision() == "242b0ec2f926757b979869c01cf341d604698024618b07ef59ed278417894fcb"
    doc = {
        "embodiment": "dualarm3cam_agibot",
        "width_cm": 8,
        "task": "移动蓝色杯子",
        "cameras": "\n".join(f"- {x}: projected view" for x in NAMES),
    }
    turns = [
        {
            "index": i,
            "state": STATE,
            "frames": [[i * 3 + j, 1, "a" * 64] for j in range(3)],
            "names": NAMES,
            "step": STEP,
            "supervise": True,
        }
        for i in range(3)
    ]
    before = PublicObservation("agibot", dict(zip(NAMES, turns[0]["frames"])), STATE, doc["cameras"])
    if view == "idm" or view == "transition_idm":
        data = IdmPromptInput(before, dict(zip(NAMES, turns[1]["frames"])))
        turns = turns[:2]
        if view == "idm":
            turns = [
                dict(
                    turns[0],
                    frames=turns[0]["frames"] + turns[1]["frames"],
                    names=[f"{phase}:{c}" for phase in ("before", "after") for c in NAMES],
                )
            ]
    elif view == "next_state":
        turns = turns[:2]
        data = NextStatePromptInput(before, doc["task"], STEP)
    else:
        turns = turns[:1] if view == "control" else turns
        data = ControlPromptInput(before, doc["task"], len(turns))
    messages, refs = sample(doc, view, turns)
    prompt = render_prompt(data)
    assert [s.encode() for s in (prompt.system, prompt.user)] == [
        m["content"].encode() for m in messages[:2]
    ]
    assert list(prompt.images) == refs
    if "idm" in view:
        assert "TASK:" not in prompt.user and "COMMAND:" not in prompt.user


@pytest.mark.parametrize(
    "key",
    [
        "answer",
        "ground_truth",
        "after_state",
        "command",
        "reward",
        "success",
        "judge_ref",
        "seed",
        "trajectory_id",
        "future_frame",
    ],
)
def test_leak_rejected(key):
    images = {k: b"x" for k in NAMES}
    obs = PublicObservation("agibot", images, STATE)
    with pytest.raises(TypeError):
        IdmPromptInput(obs, images, **{key: 1})
    with pytest.raises(ValueError):
        PublicObservation("agibot", images, dict(STATE, left={**STATE["left"], key: 1}))
    with pytest.raises(ValueError):
        render_prompt(CounterfactualPromptInput(obs, "move", ([STEP], [{**STEP, key: 1}])))


def test_camera_and_slot_contract():
    profiles = robot_profiles().copy()
    images = dict.fromkeys(["overview", "left_wrist", "right_wrist"], b"x")
    obs = PublicObservation("robotwin", images, STATE)
    assert "120 mm" in render_prompt(IdmPromptInput(obs, images)).system
    assert profiles == robot_profiles()
    with pytest.raises(ValueError):
        render_prompt(IdmPromptInput(obs, dict(reversed(images.items()))))
    with pytest.raises(ValueError):
        render_prompt(ControlPromptInput(obs, "<image>"))
    with pytest.raises(ValueError):
        Prompt("system", "<image>", ())
    with pytest.raises(ValueError):
        PublicObservation("robotwin", dict(images, overview={"answer": "yes"}), STATE)


# SHA-256 of the original system and user UTF-8 bytes separated by NUL.
@pytest.mark.parametrize("profile,names,expected", [
    ("agibot", NAMES, [
        "2b84c78e531d3c2e68c0c43210c7717634364804b3d6c77906d146842da0dbb5",
        "0be734078ebee847e78ccf88a74d17ad818b7c829009af98cefbf817c0f0d5f4",
        "fcf28bae4c5516897538f29c0e34c77db1c0fae4042e7e3169819fcd955366a0",
        "10bc53b792d6cce96c01da2ac75952e7b73333dc709e76107a40280f25353f3e",
    ]),
    ("robotwin", ["overview", "left_wrist", "right_wrist"], [
        "23ec7d6859707efedd35985686dca961404c7fd34d4e12491d074b5556db0b50",
        "404187365108cf013b3c025ff6456dec230e9bef56c14c8437857580c2fbd688",
        "f2b3affea8d4f96b81dfdf0e3153039952bdb68125c2bb643bf16d10a57ef88f",
        "151a40acb11b1f9668f29219b2cd98c754fa8487db46b0303a4b69f43632888f",
    ]),
])
def test_frozen_prompt_bytes(profile, names, expected):
    images = dict.fromkeys(names, b"x")
    before = PublicObservation(profile, images, STATE)
    # Native and transition IDM deliberately share the same projection.
    cases = (ControlPromptInput(before, "Pick"), ControlPromptInput(before, "Pick", 3),
             NextStatePromptInput(before, "Pick", STEP), IdmPromptInput(before, images))
    for data, digest in zip(cases, expected, strict=True):
        prompt = render_prompt(data)
        assert hashlib.sha256((prompt.system + "\0" + prompt.user).encode()).hexdigest() == digest
