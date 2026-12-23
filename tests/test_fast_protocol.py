"""SPAR profile, per-window geometry and task/output contracts."""

import pytest

from tools.data.build_spar_fast import Reject, profile
from wmllm.protocols.robot_system_prompt import render_system_prompt

CAMERAS = (
    "- head: +x toward top, +y toward left\n"
    "- left_wrist: left gripper\n"
    "- right_wrist: right gripper"
)
DOC = {"embodiment": "dualarm3cam_agibot", "width_cm": 8.0, "cameras": CAMERAS, "task": "Private task"}


def test_physical_units_and_source_camera_projection():
    normal = render_system_prompt(DOC, "control")
    rotated = CAMERAS.replace("toward top", "toward upper left")
    changed = render_system_prompt(dict(DOC, cameras=rotated), "control")
    assert normal.replace(CAMERAS, rotated) == changed
    assert "6-DoF end-effector" in normal and "8 cm (0 closed, 1 open)" in normal
    assert "fixed x" in normal and "Do not add to measured Euler angles" in normal
    assert "absolute opening" in normal and "same step acts during motion" in normal
    assert "after arrival, use a separate step" in normal and "in parallel" in normal
    assert "earlier observations" in normal and "unavailable" in normal
    assert DOC["task"] not in normal


@pytest.mark.parametrize("horizon", [2, 3, 4])
def test_task_instruction_matches_actual_horizon(horizon):
    forecast = render_system_prompt(DOC, "future_action", horizon=horizon)
    assert f"next {horizon} expert steps" in forecast and f"array of length {horizon}" in forecast
    assert "array of length 1" in render_system_prompt(DOC, "control", horizon=horizon)
    inverse = render_system_prompt(DOC, "idm")
    assert "BEFORE" in inverse and "AFTER" in inverse and DOC["task"] not in inverse
    forward = render_system_prompt(DOC, "next_state")
    assert "COMMAND" in forward and "next recorded measurements" in forward
    assert '"progress"' not in forward and '"steps"' not in forward


@pytest.mark.parametrize("bad,reason", [
    ({"embodiment": "other"}, "unknown_embodiment"),
    ({"width_cm": 9.0}, "gripper_width_mismatch"),
    ({"cameras": CAMERAS.replace("left_wrist:", "right_wrist:")}, "camera_profile_mismatch"),
    ({"cameras": CAMERAS + "<image>"}, "camera_profile_mismatch"),
])
def test_reject_profile_mismatch(bad, reason):
    with pytest.raises(ValueError, match=reason):
        render_system_prompt({**DOC, **bad}, "control")


SHARED = ("Dual-arm robot sharing one base frame (lengths in cm, angles in rad). "
          "left_arm and right_arm share the same frame")
PARALLEL = ("Dual-arm robot with parallel arm base frames (lengths in cm, angles in rad). "
            "left_arm and right_arm share identical axis orientations")


def environment(frame, cameras):
    return (
        f"## ENVIRONMENT\n\nRobot and frame:\n- {frame}, with +z pointing upward.\n"
        "- Gripper width is in cm (0 closed, 8.0 open); a positive width change opens the gripper "
        "and a negative width change closes it.\n\n"
        f"Cameras:\n{cameras}\n\n## TASK\nPick"
    )


def test_compiler_checks_the_source_and_returns_original_projection():
    system = environment(SHARED, CAMERAS)
    assert profile(system, "control", DOC["embodiment"]) == (
        8, CAMERAS, "Pick", ["head", "left_wrist", "right_wrist"]
    )
    with pytest.raises(Reject, match="gripper_width_mismatch"):
        profile(system.replace("8.0 open", "9.0 open"), "control", DOC["embodiment"])


def test_all_source_profiles_and_strict_parts():
    from wmllm.protocols.robot_profile import (
        robot_profiles,
        source_embodiment_policy,
        source_part_keys,
    )

    sources = {
        "agibotworld-beta": ["dualarm3cam_agibot"],
        "robocoin": ["robocoin_piper", "robocoin_realman", "dualarm3cam_robomind_agilex",
                     "dualarm3cam_agibot", "dualarm3cam_galaxea"],
        "droid": ["oxe_droid"],
        "galaxea-open-world": ["dualarm3cam_galaxea"],
        "let-base": ["dualarm3cam_let"],
        "robomind-v1.2": ["robomind_franka_3rgb", "robomind_agilex", "robomind_franka_1rgb", "robomind_franka_dual"],
    }
    profiles = robot_profiles()
    assert set(profiles) == set().union(*sources.values())
    for source, allowed in sources.items():
        for tag, robot in profiles.items():
            if tag not in allowed:
                with pytest.raises(ValueError):
                    source_embodiment_policy(source, tag)
                continue
            tasks = source_embodiment_policy(source, tag)
            assert ("grounding_2d3d" in tasks) == (source == "droid")
            assert set(tasks) >= {"subtask_multiturn", "rot_multiturn", "idm"}
            cameras = "\n".join(f"- {c['name']}: original" for c in robot["cameras"])
            doc = dict(DOC, embodiment=tag, cameras=cameras)
            system = render_system_prompt(doc, "control")
            if tuple(robot["arms"]) == ("arm",):
                assert "one arm. Control the arm" in system and "each arm" not in system
                assert '"arm"' in render_system_prompt(doc, "next_state")
            if tag == "robomind_franka_dual":
                assert "identical orientations" in system and "Do not assume the origins coincide" in system
    assert source_part_keys("arm") == ("arm", "gripper")
    assert source_part_keys("left") == ("left_arm", "left_gripper")
    with pytest.raises(ValueError):
        source_part_keys("other")


def test_strict_single_arm_commands_and_units():
    from wmllm.protocols.action_primitives import motion, parse_step

    step = {"arm": ["move x +2.5", "gripper close"]}
    (move, grip) = parse_step(step, ("arm",))["arm"]
    assert (move.value, move.unit, grip.value) == (25, "mm", 0)
    assert motion(step) == "Move and close"
    assert motion({"arm": ["rotate yaw -2", "move z +4"]}) == "Rotate and move"
    assert motion({"arm": ["wait"]}) == "Wait"
    for bad in ({}, {"arm": []}, dict(step, right=["wait"]), {"arm": ["wait", "move x +1"]}):
        with pytest.raises(ValueError):
            parse_step(bad, ("arm",))


@pytest.mark.parametrize("tag,frame,cameras", [
    ("dualarm3cam_agibot", SHARED, CAMERAS),
    ("robomind_franka_dual", PARALLEL, "- head: h\n- top: t\n- ext_left: l\n- ext_right: r"),
])
def test_frame_semantics(tag, frame, cameras):
    system = environment(frame, cameras)
    assert profile(system, "control", tag)[1] == cameras
    for original, bad in [(frame, PARALLEL if frame == SHARED else SHARED), ("cm", "mm"), ("rad", "deg"),
                          ("+z", "-z"), ("positive", "negative"), ("closes", "opens")]:
        with pytest.raises(Reject):
            profile(system.replace(original, bad), "control", tag)
