"""Granular scene physics and console contracts. No recorded dataset needed."""

from __future__ import annotations

import json
import os
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from apps.console import recordings
from wmllm.env.kinematics import asset_sha256, digest
from wmllm.real2sim import inspatio_python

pytest.importorskip("scipy")
pour = pytest.importorskip("tools.sim.nero_pour")
physics = pytest.importorskip("wmllm.env.nero_pour")
CONFIG = json.loads(pour.CONFIG.read_bytes())
SCENE = {
    "xy": [[0.33, 0.02], [-0.32, -0.045]],
    "goals": [[0.42, 0.04], [-0.18, 0.04]],
    "colors": ["blue", "green"],
}


def test_conservation_and_free_bodies():
    root = ElementTree.fromstring(physics.scene_xml(CONFIG, SCENE))
    rice = [b for b in root.findall(".//body") if b.get("name").startswith("rice")]
    assert len(rice) == 56
    for b in rice + root.findall(".//body[@name='cup0']") + root.findall(".//body[@name='cup1']"):
        assert b.find("freejoint") is not None
    assert all("cup" not in w.get("body2") for w in root.findall(".//weld"))
    grains = np.array([np.fromstring(b.get("pos"), sep=" ") for b in rice])
    cups = np.c_[SCENE["xy"], [0.043, 0.043]]
    rot = np.tile(np.eye(3), (2, 1, 1))
    assert physics.inventory(cups, rot, grains, CONFIG) == [56, 0, 0]
    grains[:2] = cups[1]
    grains[3] = 0
    assert physics.inventory(cups, rot, grains, CONFIG) == [53, 2, 1]
    with pytest.raises(RuntimeError, match="Overlapping"):
        physics.inventory(cups[[1, 1]], rot, grains, CONFIG)


@pytest.mark.skipif(
    not Path(os.getenv("NERO_PHYSICS_PYTHON", inspatio_python())).is_file(), reason="needs isolated MuJoCo"
)
def test_closed_loop_pour_and_open_handle_control(tmp_path):
    scene = {
        "scene": SCENE,
        "config": CONFIG,
        "mode": "cartesian",
        "control": {"calibration": json.loads(pour.CAMERA.read_bytes()), "servo": None},
    }
    pour.save(tmp_path / "scene.json", scene)
    result = pour.physics(tmp_path)
    assert result["success"] and result["received"][0] >= 50
    assert result["bilateral_contacts"][1][0] > 0
    assert result["bilateral_contacts"][0][1] > 0
    frames = json.loads((tmp_path / "frames.json").read_bytes())
    assert all(sum(r["counts"]) == 56 and len(r["grains"]) == 56 for r in frames)
    assert frames[0]["counts"] == [56, 0, 0]
    control = {**scene, "mode": "recorded", "control": {}}
    pour.save(tmp_path / "scene.json", control)
    tools = np.array([[-0.3, 0, 0.2, 0, 0, 0, 1, 0.1], [0.3, 0, 0.2, 0, 0, 0, 1, 0.1]])
    np.save(tmp_path / "tools.npy", np.tile(tools, (5, 1, 1)))
    baseline = pour.physics(tmp_path)
    assert not baseline["success"] and baseline["remaining"] == 56
    assert not baseline["checks"]["grasped"]


def test_mass_validation_uses_ordered_colors():
    sim = {"remaining": 1, "received": [2, 3, 4], "spilled": 0, "grains": 10}
    colors = ["blue", "green", "red", "yellow"]
    ref = {
        "initial_g": 20,
        "remaining_g": 2,
        "received_g": {"red": 6, "yellow": 8, "green": 4},
        "spilled_g": 0,
    }
    assert sum(pour.mass_error(ref, colors, sim).values()) == 0
    for key, value in [
        ("initial_g", 15),
        ("remaining_g", -1),
        ("received_g", {}),
        ("initial_g", float("nan")),
    ]:
        with pytest.raises(ValueError):
            pour.mass_error({**ref, key: value}, colors, sim)


def test_summary_keeps_detection_failures_and_deduplicates_grasps():
    a = {
        "episode": "a",
        "mode": "learned",
        "grasp_error_mm": [2, 3],
        "result": {"success": False, "spilled": 1, "grains": 56},
    }
    report = pour.summary(
        [a, {**a, "mode": "recorded"}, {"episode": "b", "mode": "learned", "error": "layout"}]
    )
    assert report["modes"]["learned"]["requested"] == 2
    assert report["modes"]["learned"]["simulated"] == 1
    assert report["grasp_count"] == 2
    assert report["mean_abs_fraction_error"] is None


def test_pour_http_restricts_fold_and_files(tmp_path):
    folder = tmp_path / "build"
    folder.mkdir()
    pour.save(folder / "replay.json", {"mode": "nero", "label": "Nero", "fold": "dev", "version": "a"})
    pour.save(folder / "identity.json", {"version": "a"})
    pour.save(
        folder / "split.json",
        {"dev": [{"episode": "scene1"}], "test": [], "reserve": [{"episode": "secret"}]},
    )
    body = {"mode": "pour", "controller": "recorded", "fold": "dev", "episode": "scene1", "build": "build"}
    assert recordings.plan(body, tmp_path)["args"] == [
        "pour",
        "--mode",
        "recorded",
        "--fold",
        "dev",
        "--bundle",
        str(folder),
        "--episode",
        "scene1",
    ]
    for key, bad in [
        ("episode", "secret"),
        ("fold", "reserve"),
        ("controller", "custom"),
        ("build", "../build"),
    ]:
        with pytest.raises(ValueError):
            recordings.plan({**body, key: bad}, tmp_path)
    out = tmp_path / "trial"
    (out / "case_000").mkdir(parents=True)
    f = out / "case_000" / "frames.json"
    pour.save(f, [1])
    report = {"version": "v", "cases": [{"result": {"frames_sha256": asset_sha256(f)}}]}
    pour.save(out / "pour.json", report)
    pour.save(out / "replay.json", {"mode": "pour", "version": "v", "report": digest(report)})
    assert recordings.pour_frames(tmp_path, "trial", "0") == [1]
    for key in ["-1", "../0", "1", "../../"]:
        with pytest.raises(ValueError):
            recordings.pour_frames(tmp_path, "trial", key)
    pour.save(f, [2])
    with pytest.raises(ValueError):
        recordings.pour_frames(tmp_path, "trial", "0")


def test_ik_closure_reach_and_retiming():
    from wmllm.agent.rua.nero_transfer import gripper, initial
    from wmllm.env.nero_ik import JointReplay, OutsideWorkspace

    cal = json.loads(pour.CAMERA.read_bytes())
    start = initial(SCENE)
    servo = {"rate": [0.03] * 16, "weights": [[0.8] * 16, [0.2] * 16]}
    joint = JointReplay(cal, servo, start)
    target = np.stack([gripper([0, 0], 0.18, 0.062, 0), gripper([0.08, 0], 0.304, 0.062, 1, 95)])
    track = joint.convert(target[None])
    assert len(track) > 1 and len(joint.targets) == len(track) + 1
    assert abs(np.diff(joint.targets, axis=0)).max() <= 0.030001
    assert joint.error_mm < 1e-5 and joint.error_deg < 1e-4
    assert joint.tracking_mm > 0 and joint.margin > 0
    target[0, 0] = 2
    with pytest.raises(OutsideWorkspace):
        joint.convert(target[None])


def test_visible_final_cups_excludes_side_occlusions():
    cv2 = pytest.importorskip("cv2")
    image = np.full((720, 1280, 3), 32, np.uint8)
    for x in (100, 450, 1170):
        cv2.rectangle(image, (x - 48, 160), (x + 48, 255), (210, 80, 75), -1)
        cv2.ellipse(image, (x, 160), (52, 44), 0, 0, 360, (184, 180, 168), -1)
        cv2.ellipse(image, (x, 160), (52, 44), 0, 0, 360, (253, 251, 249), 4)
    visible = pour.table.locate(image, ["red", "blue"], final=True)
    assert np.linalg.norm(np.array(visible["red"]) - [450, 160]) < 10
