"""No CAN devices, webcams or motion are used by these tests."""

from __future__ import annotations

import io
import time
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from apps.console import recordings
from wmllm.agent.rua.nero_instruction import parse_instruction
from wmllm.agent.rua.nero_trial import Follow, unpack
from wmllm.env.kinematics import asset_sha256, digest

pytest.importorskip("scipy")
from examples.real_robot import nero_edge as edge
from tools.sim import nero_review
from tools.sim import nero_trial as trial


def program():
    q = np.full((3, 16), 0.055)
    q[:, 0] = [0.1, 0.11, 0.12]
    q[:, 8] = [-0.2, -0.21, -0.22]
    return {
        "schema": "nero_trial_v1",
        "instruction": "把蓝杯里的米倒入红杯",
        "colors": ["blue", "red"],
        "example": "training",
        "parent": "build",
        "path": q.tolist(),
        "hz": 20,
        "stages": [{"name": "start", "tick": 0}, {"name": "end", "tick": 2}],
        "layout": {"pixels": [[1170, 140], [260, 240]], "slots": [3, 1], "rgb": [[20, 45, 90], [80, 25, 34]]},
        "self_check": {"flange_mm": 1},
        "runtime": trial.runtime(),
    }


def test_ordered_instruction():
    assert parse_instruction("把蓝色杯子里的米依次倒入红杯、黄杯、绿杯。") == [
        "blue",
        "red",
        "yellow",
        "green",
    ]
    assert parse_instruction(
        "The right arm picks up the blue pouring cup and pours rice into the red receiving cup. "
        "The left arm holds the receiving cup and places it on its matching coaster. "
        "Finally, the blue cup is also placed on the blue coaster."
    ) == ["blue", "red"]
    assert parse_instruction("blue -> green") == ["blue", "green"]
    for s in ("不要从蓝倒到红", "给红杯倒米", "红→红", "蓝→红→绿", "蓝→红 再倒入黄杯", "蓝→紫"):
        with pytest.raises(ValueError):
            parse_instruction(s)


def test_policy_guards():
    p = program()
    version = digest(p)
    packet = {"program": p, "version": version}
    assert unpack(packet, "蓝→红", version) == p
    with pytest.raises(ValueError, match="Instruction"):
        unpack(packet, "红→蓝", version)
    with pytest.raises(ValueError, match="version"):
        unpack(packet, "蓝→红", "other")
    state = p["path"][0]
    with pytest.raises(ValueError, match="Tracking"):
        Follow(p).next(state[8:] + state[:8])
    controller = Follow(p)
    assert controller.next(state) == state
    with pytest.raises(ValueError, match="Tracking"):
        controller.next([0.3, *state[1:]])
    p["path"][2][0] = 0.3
    with pytest.raises(ValueError, match="version"):
        unpack(packet, "蓝→红", version)
    with pytest.raises(ValueError, match="step"):
        Follow(p)
    for bad in (float("nan"), 3.0):
        p["path"][2][0] = bad
        with pytest.raises(ValueError):
            Follow(p)


def test_retime_and_training_only(monkeypatch, tmp_path):
    p = program()
    q = np.asarray(p["path"])
    q[2, 0] = 0.19
    commands = q.copy()
    commands[0, 7] = 0.04
    path, edges, stages = trial.retime(
        SimpleNamespace(state=q, commands=commands, stages={"a": slice(0, 2), "b": slice(2, 3)})
    )
    assert len(path) > len(q) and stages[1]["tick"] == edges[2]
    assert path[edges[1]][7] == 0.04
    p.update(path=path, stages=stages)
    Follow(p)
    episodes = ["low", "order", "ok", "reserve"]
    bundle = {
        "tasks": {
            "1": {
                "examples": [
                    {"episode": n, "colors": p["colors"][::-1] if n == "order" else p["colors"]}
                    for n in episodes
                ]
            }
        },
        "split": {"train": [{"episode": n} for n in episodes[:-1]], "reserve": [{"episode": "reserve"}]},
        "training": {n: {"score": 4 if n == "low" else 5} for n in episodes[:-1]},
    }
    called = []

    def compile_trial(bundle, root, row, instruction, colors):
        called.append(row["episode"])
        return p, None

    monkeypatch.setattr(trial, "compile_trial", compile_trial)
    trial.build(bundle, tmp_path, "蓝→红")
    with pytest.raises(ValueError):
        trial.build(bundle, tmp_path, "蓝→红", "reserve")
    assert called == ["ok"]


def test_unmatched_layout(monkeypatch):
    p = program()
    wrong = {**p["layout"], "pixels": [[1170, 140], [270, 240]]}
    monkeypatch.setattr(trial, "layout", lambda *args: wrong)
    report = trial.alignment(None, p)
    assert report["shift_px"]["red"] == [-10, 0] and not report["matched"]
    with pytest.raises(ValueError, match="mismatch"):
        trial.check_layout(None, p)


def fake_arms(monkeypatch, p):
    state = np.array(p["path"][0])
    events = []

    def arm(offset):
        def move(q):
            events.append(("move", offset))
            state[offset : offset + 7] = q

        def grip(value, force):
            assert force == 3.0
            state[offset + 7] = value

        robot = SimpleNamespace(
            move_j=move,
            set_speed_percent=lambda v: events.append(("speed", v)),
            electronic_emergency_stop=lambda: events.append(("stop", offset)),
        )
        return robot, SimpleNamespace(move_gripper_m=grip)

    monkeypatch.setattr(edge, "observe", lambda arms: (state.copy(), [0, 0]))
    return [arm(0), arm(8)], events


def test_abort_stops_both_and_no_motion_without_consent(monkeypatch):
    p = program()
    arms, events = fake_arms(monkeypatch, p)
    summary = {}

    def attempt():
        edge.stream(p, arms, lambda: (None, 1), lambda: False, io.StringIO(), summary)

    with pytest.raises(RuntimeError, match="released"):
        attempt()
    assert not events
    with pytest.raises(RuntimeError, match="released"):
        edge.stream(p, arms, lambda: (None, 1), lambda: not summary, io.StringIO(), summary)
    assert events[-2:] == [("stop", 0), ("stop", 8)]
    assert summary["steps"] == 1


def test_trial_integration(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    p = program()
    trial.publish(tmp_path / "trial", p, np.zeros((720, 1280, 3), dtype=np.uint8), {})
    payload = recordings.nero_archive(tmp_path, "trial")
    assert set(zipfile.ZipFile(io.BytesIO(payload)).namelist()) == {
        "trial.json",
        "reference.png",
        "report.json",
    }
    assert recordings.result(tmp_path, "trial")["runs"] == []
    root = tmp_path / "nero_trials" / "first"
    root.mkdir(parents=True)
    arms, _ = fake_arms(monkeypatch, p)
    result = {"mode": "execute", "version": digest(p), "parent": "build"}
    with (root / "steps.jsonl").open("w") as log:
        edge.stream(p, arms, lambda: (None, 1), lambda: True, log, result)
    assert result["steps"] == 3 and result["status"] == "completed"
    result["trace"] = asset_sha256(root / "steps.jsonl")
    trial.save(root / "trial_result.json", result)
    runs = recordings.result(tmp_path, "trial")["runs"]
    assert runs[0]["success"] is None and runs[0]["joint_rad_max"] == 0
    trial.save(root / "labels.json", {"version": digest(p), "success": True, "trace": result["trace"]})
    assert nero_review.review(tmp_path / "trial")["runs"][0]["success"] is True
    (root / "steps.jsonl").write_text("altered")
    assert "error" in nero_review.review(tmp_path / "trial")["runs"][0]


def test_console_never_passes_edge_options(monkeypatch, tmp_path):
    monkeypatch.setattr(recordings, "_validation_args", lambda *args: ["--bundle", "verified"])
    data = {"mode": "trial", "instruction": "蓝→红", "command": "execute", "approve": "injected"}
    assert recordings.plan(data, tmp_path)["args"] == ["trial", "--instruction=蓝→红", "--bundle", "verified"]
    with pytest.raises(ValueError):
        recordings.plan({**data, "instruction": "--approve bypass"}, tmp_path)


def test_sdk_can_frames_without_hardware():
    sdk = pytest.importorskip("pyAgxArm")
    import can

    cfg = sdk.create_agx_arm_config(
        robot=sdk.ArmModel.NERO, firmeware_version=sdk.NeroFW.V121, interface="socketcan", channel="unused"
    )
    robot = sdk.AgxArmFactory.create_arm(cfg)
    # No connect. In-memory CAN messages pass through the actual v1.21 decoder and encoder.
    frames = []
    robot.get_context().get_comm = lambda: SimpleNamespace(send=frames.append)
    robot.set_joint_limits_enabled(True)
    claw = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    robot._arm_ctx.fps_monitor()

    def feed(driver, address, data):
        driver._parser.parse_packet(can.Message(timestamp=time.time(), arbitration_id=address, data=data))

    feed(robot, 0x2A1, [1, 0, 1, 0, 0, 0, 0, 0])
    for i in range(0x261, 0x268):
        feed(robot, i, [0, 240, 0, 20, 20, 64, 0, 0])
    for i in (0x2A5, 0x2A6, 0x2A7, 0x2A9):
        feed(robot, i, [0] * 8)
    feed(claw, 0x2A8, [0, 1, 0, 0, 0, 0, 64, 0])
    assert edge.read_arm(robot, claw)[0] == [0] * 7 + [0.065536]
    assert not frames
    robot.set_speed_percent(15)
    robot.move_j([0.1] * 7)
    claw.move_gripper_m(value=0.05, force=3)
    robot.electronic_emergency_stop()
    assert [m.arbitration_id for m in frames][-6:] == [0x155, 0x156, 0x157, 0x170, 0x159, 0x150]
    assert frames[-2].data.hex() == "0000c3500bb80100"
    robot._parser.joint_12.timestamp = 0
    with pytest.raises(RuntimeError, match="stale"):
        edge.read_arm(robot, claw)
