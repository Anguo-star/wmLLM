"""Lightweight entry point, reconstruction, and interactive replay contracts."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import TaskSpec
from wmllm.env import EnvGuard, create_env
from wmllm.real2sim import discover_mujoco_python
from wmllm.workflow.context import ContextBudget
from wmllm.workflow.driver import AsyncEpisodeDriver, ModelTurn

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs/headless/fineart_real_ep08691_replay.yaml"
SCENES = ROOT / "configs/real2sim/scenes"


def cli(*args, ok=True):
    proc = subprocess.run(
        [sys.executable, "-BS", "-m", "wmllm.real2sim", *map(str, args)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert (proc.returncode == 0) == ok, proc.stdout + proc.stderr
    return proc


def test_cli_without_site_packages():
    help_text = cli("--help").stdout
    for name in ("build", "calibrate", "variant", "observe", "verify", "audit", "review", "benchmark", "demo"):
        assert name in help_text


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires Trossen assets and MuJoCo")
def test_review_keeps_check_frames_out_of_reset(tmp_path):
    import yaml

    data = Path(os.getenv("DATA_DIR", ROOT.parent.parent / "data"))
    if not (data / "lerobot/FineART/data/chunk-000/file-043.parquet").is_file():
        pytest.skip("Requires the FineART recording")
    batch = ROOT / "examples/real2sim/batch_01"
    episode = 8508
    spec = yaml.safe_load((batch / "review.yaml").read_text())[episode]
    review = tmp_path / "review.yaml"
    review.write_text(yaml.safe_dump({episode: spec}))
    mask = f"mask_{episode}.png"
    with Image.open(batch / mask) as image:
        pixels = np.array(image)
    for run in ("original", "shifted"):
        Image.fromarray(pixels).save(tmp_path / mask)
        cli("review", "--review", review, "--out-dir", tmp_path / run)
        pixels[-360:] = np.roll(pixels[-360:], 15, axis=1)
    a, b = (tmp_path / run / str(episode) for run in ("original", "shifted"))
    assert (a / "fit.json").read_bytes() != (b / "fit.json").read_bytes()
    assert (a / "task.jsonl").read_bytes() == (b / "task.jsonl").read_bytes()
    assert json.loads((a / "reference.json").read_text())["frames"][0] == 1320
    assert set(json.loads((a / "observation.json").read_text())) == {"id", "objects", "q14"}
    trials = json.loads((a / "branches.json").read_text())
    assert len(trials) == 2
    for point in trials:
        assert len(point["trials"]) == 4
        assert all(not result["error"] for result in point["trials"].values())
        assert point["trials"]["reference"]["task_success"]


def require_station_episode(shard):
    data = Path(os.getenv("DATA_DIR", ROOT.parent.parent / "data"))
    assets = Path(os.getenv("WM_RUNTIME", ROOT.parent.parent / "wm_runtime")) / "assets"
    model = Path(os.getenv("WM_TROSSEN_MJCF", assets / "fineart_trossen_mujoco_20261207/stationary_ai/stationary_ai.xml"))
    if not model.is_file() or not (data / f"lerobot/FineART/data/chunk-000/file-{shard:03}.parquet").is_file():
        pytest.skip("Requires Stationary AI MJCF and FineART")


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires Trossen assets and MuJoCo")
def test_station_gripper_releases_below_legacy_threshold(tmp_path):
    import yaml

    require_station_episode(42)
    batch = ROOT / "examples/real2sim/batch_01"
    spec = yaml.safe_load((batch / "review.yaml").read_text())[8185]
    review = tmp_path / "review.yaml"
    review.write_text(yaml.safe_dump({8185: spec}))
    (tmp_path / "mask_8185.png").write_bytes((batch / "mask_8185.png").read_bytes())
    calibration = batch / "calibration.yaml"
    out = tmp_path / "run"
    cli("review", "--review", review, "--calibration", calibration, "--out-dir", out)
    scene = out / "8185"
    config = yaml.safe_load((scene / "scene.yaml").read_text())
    assert config["robot"]["physics_profile"] == "assisted_v3"
    assert config["scene"]["table_z_mm"] == -22.6
    assert not json.loads((scene / "empty.json").read_text())["direct_contacts"]["self_frames"]
    cadence = json.loads((scene / "cadence.json").read_text())
    assert set(cadence) == {"1", "3", "6"}
    for run in cadence.values():
        assert run["success"]
        for arm in ("left", "right"):
            assert run["summary"][arm]["waypoint_mm"]["p95"] <= 2
            assert run["summary"][arm]["angle_deg"]["p95"] <= 1.5
    controls = json.loads((scene / "controls.json").read_text())
    assert controls["default"]["success"] and not controls["wait"]["success"] and not controls["prefix"]["success"]
    timing = json.loads(cli("benchmark", "--episode-dir", scene, "--repeats", 1).stdout)
    assert timing["same_dynamics"] and timing["task_success"]
    result = json.loads((scene / "branches.json").read_text())[1]["trials"]["reference"]
    assert result["floor_contact"] and result["task_success"] and not result["held"]
    state = json.loads((scene / "observation.json").read_text())
    opening = state["q14"][6] * 1000
    for step in json.loads((scene / "reference.json").read_text())["compiled_ee_delta_cm"]["steps"]:
        opening += sum(float(cmd.split()[1]) for cmd in step["left"] if cmd.startswith("grip "))
        assert opening < 24
    invalid = yaml.safe_load(calibration.read_text())
    invalid["episodes"][8185]["image_frame"] = spec["window"][1]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(invalid))
    result = cli("review", "--review", review, "--calibration", bad, "--out-dir", tmp_path / "bad", ok=False)
    assert "future frames" in result.stderr


def test_transfer_cohort_keeps_episodes_separate():
    from collections import Counter

    import yaml

    root = ROOT / "examples/real2sim"
    cases = yaml.safe_load((root / "transfer/review.yaml").read_text())
    original = yaml.safe_load((root / "batch_01/review.yaml").read_text())
    marks = yaml.safe_load((root / "transfer/calibration.yaml").read_text())["episodes"]
    assert set(cases).isdisjoint({*original, 8691})
    assert set(marks) == {n for n, spec in cases.items() if "silhouettes" in spec}
    checks = yaml.safe_load((root / "transfer/checks.yaml").read_text())
    assert checks.keys() == marks.keys() and len(checks) == 12
    for task in (26, 67, 96, 104):
        arms = Counter(r["arm"] for r in cases.values() if r["task"] == task)
        assert arms == {"left": 3, "right": 3, "both": 2}
    for n, m in marks.items():
        r = cases[n]
        assert m["image_frame"] <= r["silhouettes"][r["fit"] - 1] < r["decisions"][0]
        assert "floor_frame" not in m
        before, carry, after = checks[n]
        reset = r["silhouettes"][r["fit"] - 1]
        end = r["window"][1] + 18
        assert reset < before < r["decisions"][0] < carry < r["decisions"][1] < after
        assert set(checks[n]) <= {*range(reset, end, 6), end}


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires Trossen assets and MuJoCo")
def test_transfer_history_uses_only_earlier_frames(tmp_path):
    import yaml

    require_station_episode(98)
    batch = ROOT / "examples/real2sim/transfer"
    spec = yaml.safe_load((batch / "review.yaml").read_text())[19926]
    review = tmp_path / "review.yaml"
    review.write_text(yaml.safe_dump({19926: spec}))
    mask = "mask_19926.png"
    (tmp_path / mask).write_bytes((batch / mask).read_bytes())
    args = ("review", "--review", review, "--calibration")
    cal = batch / "calibration.yaml"
    checks = tmp_path / "checks.yaml"
    frames = yaml.safe_load((batch / "checks.yaml").read_text())[19926]
    checks.write_text(yaml.safe_dump({19926: frames}))
    cli(*args, cal, "--use-history", "--out-dir", tmp_path / "run", "--checks", checks)
    scene = tmp_path / "run/19926"
    layout = json.loads((scene / "layout.json").read_text())
    assert 0 <= layout["floor_frame"] < spec["window"][0]
    config = yaml.safe_load((scene / "scene.yaml").read_text())
    assert config["task"]["instruction"] == spec["instruction"]
    assert config["scene"]["objects"][1]["dimensions_mm"] == layout["bin_size"]
    steps = json.loads((scene / "loaded.json").read_text())["contacts"]
    assert any("right" in step["held"] for step in steps)
    assert not steps[-1]["held"]
    quality = json.loads((scene / "precision.json").read_text())
    assert quality["frames"] == frames and quality["nominal"]["matches"]
    assert quality["nominal"]["held"] == [[], ["right"], []]
    assert [p["dz_mm"] for p in quality["probes"]] == [-10, 10]
    gap = json.loads((scene / "clearance.json").read_text())
    assert gap["nearest_frame"] < spec["decisions"][1] and gap["nearest_mm"] == 0
    invalid = yaml.safe_load(cal.read_text())
    invalid["table_z_mm"] = 200
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(invalid))
    err = cli(*args, bad, "--out-dir", tmp_path / "bad", ok=False)
    assert "below the table" in err.stderr
    assert not (tmp_path / "bad/19926/task.jsonl").exists()

    # Synthetic measurements exercise the override. These are not FineART ground truth.
    marks = invalid["episodes"][19926]
    marks.update(
        table_z_mm=-25,
        target_size=[31, 30, 24],
        target_physics={"mass_kg": 0.06},
        bin_physics={"wall_thickness_mm": 5, "floor_thickness_mm": 4},
    )
    bad.write_text(yaml.safe_dump(invalid))
    cli(*args, bad, "--out-dir", tmp_path / "fixed")
    scene = tmp_path / "fixed/19926"
    config = yaml.safe_load((scene / "scene.yaml").read_text())["scene"]
    assert config["table_z_mm"] == -25 and config["objects"][0]["dimensions_mm"] == [31, 30, 24]
    task = json.loads((scene / "task.jsonl").read_text())
    target, tray = task["init_kwargs"]["scene"]["objects"]
    assert target["mass_kg"] == 0.06
    assert tray["wall_thickness_m"] == 0.005 and tray["floor_thickness_m"] == 0.004
    obs = json.loads((scene / "observation.json").read_text())
    assert obs["objects"]["target"]["pos_m"][2] == pytest.approx(-0.013)


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires Trossen assets and MuJoCo")
def test_editable_scene_yaml(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "missing"))
    example = ROOT / "examples/real2sim/fineart_yellow_bin"
    scene = SCENES / "fineart_yellow_bin.yaml"

    def reset(path, out, ok=True):
        return cli(
            "observe", "--scene", path, "--observation", example / "observation.json", "--out-dir", out, ok=ok
        )

    base = tmp_path / "base"
    reset(scene, base)
    for name in ("model.json", "task.jsonl"):
        assert json.loads((base / name).read_text()) == json.loads((example / name).read_text())
    changed = tmp_path / "changed.yml"
    changed.write_text(scene.read_text().replace("[26, 26, 26]", "[24, 26, 26]"))
    reset(changed, tmp_path / "new")
    model = json.loads((tmp_path / "new/model.json").read_text())
    assert model["version"] != json.loads((base / "model.json").read_text())["version"]
    assert model["template"]["scene"]["objects"][0]["size_m"] == [0.012, 0.013, 0.013]

    for extra, error in (
        ("size_m: [1, 1, 1]", "dimensions_mm"),
        ("center_mm: [0, 0, 0]", "movable"),
        ("static: true", "Duplicate YAML key"),
    ):
        changed.write_text(scene.read_text().replace("static: false", f"static: false\n      {extra}"))
        assert error in reset(changed, tmp_path / "bad", ok=False).stderr
        assert not (tmp_path / "bad").exists()


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires an isolated MuJoCo interpreter")
def test_kinematic_scene_yaml(tmp_path):
    obs = {
        "id": "arm",
        "profile_id": "widowx_bridge",
        "arms": {"arm": {"position_m": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1], "gripper": 1}},
    }
    path = SCENES / "bridge_widowx.yaml"
    state = tmp_path / "state.json"
    state.write_text(json.dumps(obs))
    cli("observe", "--scene", path, "--observation", state, "--out-dir", tmp_path / "bridge")
    task = json.loads((tmp_path / "bridge/task.jsonl").read_text())
    assert task["init_kwargs"]["arms"] == obs["arms"]
    assert task["metadata"]["contact_dynamics"] is False


def test_measured_wrist_pose_and_delay():
    from tools.sim.fit_wrist_cube import wrist_views

    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    data = SimpleNamespace(cam=lambda name: SimpleNamespace(id=0), xmat=rotation.reshape(1, 9))
    engine = SimpleNamespace(model=SimpleNamespace(cam_bodyid=[0]), data=data)
    engine.set_joint_state_14d = lambda q: setattr(data, "xpos", np.array([[q[0], 0, 0]]))
    states = {3: [0.1], 4: [0.2], 5: [1.0]}
    transform = np.column_stack((np.eye(3), [10, 20, 30]))

    def view(delay, matrix=transform):
        cal = {"optical_to_mount_mm": matrix, "delay_frames": delay}
        return next(wrist_views(engine, states, [4], "wrist", cal))

    eye, axes = view(0.5)
    np.testing.assert_allclose(eye, [130, 10, 30])
    np.testing.assert_allclose(axes, rotation)
    for delay in (-1, 2, np.nan):
        with pytest.raises(ValueError):
            view(delay)
    with pytest.raises(ValueError, match="rotation"):
        view(0, -transform)


def test_measured_replay_samples():
    from tools.sim.precision import sample_status, score_samples

    xyz = [[4, 0, 0], [4, 3, 10], [4, 0, 0]]
    checks = {
        "frames": [1, 2, 5],
        "held": [False, True, False],
        "target_mm": xyz,
        "tolerance_mm": 5,
        "success": True,
    }
    steps = [
        {"frame": frame, "target_mm": [0, 0, z], "held": ["left"] if z else []}
        for frame, z in ((1, 0), (2, 10), (5, 0))
    ]
    run = {"contacts": steps, "task_success": True}

    def score(**extra):
        return score_samples(run, "left", {**checks, **extra})

    good = score()
    assert good["errors_mm"] == [4, 5, 4] and sample_status([good]) == "matched"
    assert sample_status([good, score(tolerance_mm=4.99)]) == "mismatch"
    assert sample_status([score(success=False)]) == "mismatch"
    assert sample_status([score_samples(run, "left", [1, 2, 5])]) == "unverified"
    assert sample_status([score_samples(run, "right", [1, 2, 5])]) == "mismatch"
    assert not score(held=[False] * 3)["matches"]
    for bad in (
        dict(frames=[1, 3, 5]),
        dict(frames=[1, 1, 5]),
        dict(held=None),
        dict(tolerance_mm=np.inf),
        dict(target_mm=xyz[:2]),
        dict(target_mm=[[np.nan] * 3] * 3),
    ):
        with pytest.raises(ValueError):
            score(**bad)


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires Trossen assets and MuJoCo")
def test_narrow_grasp_requires_opposing_contacts(tmp_path):
    import yaml

    require_station_episode(189)
    batch = ROOT / "examples/real2sim/transfer"
    episodes = (36782, 36795)
    for name in ("review.yaml", "checks.yaml"):
        rows = yaml.safe_load((batch / name).read_text())
        (tmp_path / name).write_text(yaml.safe_dump({n: rows[n] for n in episodes}))
    for n in episodes:
        mask = f"mask_{n}.png"
        (tmp_path / mask).write_bytes((batch / mask).read_bytes())
    args = ("review", "--review", tmp_path / "review.yaml", "--calibration", batch / "calibration.yaml",
            "--checks", tmp_path / "checks.yaml", "--out-dir")
    cli(*args, tmp_path / "fixed")
    result = cli(*args, tmp_path / "history", "--use-history", "--strict", ok=False)
    assert "Missing or mismatched real measurements" in result.stderr
    for mode, episode in (("fixed", 36782), ("history", 36795)):
        steps = json.loads((tmp_path / mode / str(episode) / "loaded.json").read_text())["contacts"]
        assert any(step["touched"] for step in steps) == (episode == 36782)
        assert not any(step["held"] for step in steps)
    quality = json.loads((tmp_path / "history/36782/precision.json").read_text())
    assert quality["sample_status"] == "unverified"
    assert all(score["matches"] for score in quality["cadence"].values())
    assert any(not score["task_success"] for score in quality["cadence"].values())


def test_wrist_plane_requires_parallax_and_agreement():
    from tools.sim.table_plane import estimate_plane

    camera = dict(fx=100, fy=100, cx=120, cy=80, D=[0] * 5)
    # A plane 100 mm below the camera moves exactly one pixel per mm.
    rng = np.random.default_rng(11)
    base = rng.choice([-4.0, 4.0], (160, 240))
    offsets = [80, 64, 48, 32, 16, 0]
    textures = [np.roll(base, -x, axis=1) for x in offsets]
    poses = [(np.array([x, 0, 120]), np.diag([1, -1, -1])) for x in offsets]
    fixed = [poses[-1]] * len(poses)
    z = np.arange(-60, 62, 2)
    result = estimate_plane(textures, {0: fixed, 1: poses}, camera, z)
    assert result == dict(status="accepted", delay_frames=1, z_mm=20, pairs=5, inliers=5)
    assert estimate_plane(textures, {0: fixed}, camera, z)["status"] == "insufficient_support"
    assert estimate_plane(np.zeros_like(textures), {1: poses}, camera, z)["status"] == "insufficient_support"
    assert estimate_plane(textures, {1: poses}, camera, z[z <= 20])["status"] == "search_boundary"
    assert estimate_plane(textures[2:], {1: poses[2:]}, camera, z)["status"] == "insufficient_consensus"


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires Trossen assets and MuJoCo")
def test_wrist_plane_separates_recorded_and_simulated_depth(tmp_path):
    import yaml

    require_station_episode(189)
    data = Path(os.getenv("DATA_DIR", ROOT.parent.parent / "data"))
    videos = data / "lerobot/FineART/videos/observation.images.cam_left_wrist/chunk-036"
    if not (videos / "file-795.mp4").is_file():
        pytest.skip("Requires original FineART wrist video")
    batch = ROOT / "examples/real2sim/transfer"
    for name in ("review.yaml", "checks.yaml"):
        rows = yaml.safe_load((batch / name).read_text())
        (tmp_path / name).write_text(yaml.safe_dump({36795: rows[36795]}))
    mask = "mask_36795.png"
    (tmp_path / mask).write_bytes((batch / mask).read_bytes())
    cli("review", "--review", tmp_path / "review.yaml", "--calibration", batch / "calibration.yaml",
        "--checks", tmp_path / "checks.yaml", "--use-texture", "--out-dir", tmp_path)
    scene = tmp_path / "36795"
    layout = json.loads((scene / "layout.json").read_text())
    assert max(layout["plane"]["frames"]) == 963 and "floor_frame" not in layout
    quality = json.loads((scene / "precision.json").read_text())
    depths = quality["table_check"]
    assert depths["recorded"]["arm"] == "left" and depths["recorded"]["mm"] > 20
    assert 0 < depths["replay_mm"]["6"] < 5
    assert quality["nominal"]["task_success"] and quality["sample_status"] == "mismatch"


def test_branch_stability_compares_pairs_and_rejects_missing_trials():
    from tools.sim.precision import branch_outcomes, branch_stability

    trials = [{"phase": "grasp", "trials": {
        "reference": dict(error=None, finger_table_mm=0.0, task_success=True),
        "shift": dict(error=None, finger_table_mm=0.4, task_success=False),
        "blocked": dict(error=None, finger_table_mm=1.1, task_success=True),
        "failed": dict(error="IK", finger_table_mm=0.0, task_success=False),
    }}]
    same = branch_outcomes(trials)
    assert same["grasp/blocked"] is None and same["grasp/failed"] is None
    result = branch_stability(trials, [same, same])
    assert result["grasp/shift"] == {"status": "unchanged", "valid_pairs": 3, "total_pairs": 3, "contrast": True}
    assert result["grasp/blocked"]["status"] == "incomplete"
    assert branch_stability(trials, [same, {}])["grasp/shift"]["status"] == "incomplete"
    # An unchanged alternative is insufficient if the reference changes.
    for key in ("grasp/reference", "grasp/shift"):
        changed = {**same, key: not same[key]}
        assert branch_stability(trials, [changed, {}])["grasp/shift"]["status"] == "changed"


def test_pair_review_excludes_failed_references_and_noncontrasts():
    from tools.sim.precision import review_pairs

    controls = {k: dict(error=None, success=k == "default") for k in ("default", "wait", "prefix")}
    scores = {
        "sample_status": "unverified",
        "cadence": {stride: {"task_success": True} for stride in (6, 3, 1)},
        "branch_stability": {
            "a": dict(status="unchanged", contrast=True),
            "b": dict(status="incomplete", contrast=True),
            "c": dict(status="unchanged", contrast=False),
        },
    }
    assert review_pairs(scores, controls, False)["inspect"] == ["a"]
    assert not review_pairs(scores, controls, True)["inspect"]
    scores["sample_status"] = "mismatch"
    assert not review_pairs(scores, controls, False)["inspect"]
    scores["sample_status"] = "unverified"
    scores["cadence"][1]["task_success"] = False
    controls["wait"]["success"] = True
    assert review_pairs(scores, controls, False) == {
        "blockers": ["cadence_failure", "control_failure"], "inspect": [],
    }


def test_shape_selection_uses_only_initial_views():
    from tools.sim.fit_wrist_cube import fit_candidates

    camera = dict(fx=300, fy=300, cx=320, cy=180, D=[0] * 5)
    masks = np.zeros((4, 360, 640), dtype=bool)
    masks[:, 165:196, 275:366] = True  # 60 x 20 mm, on a 20 mm block, top 200 mm from the eye.
    fixed = [(np.array([0, 0, 240]), np.diag([1, -1, -1])) for _ in masks]
    poses = {0: fixed, 1: [(eye + [20 * i, 0, 0], rot) for i, (eye, rot) in enumerate(fixed)]}

    def fit(aspect):
        return fit_candidates(masks, poses, camera, 0, 3, aspect=aspect, support=1, probe_mm=10)

    a = fit([2, 3])
    assert a["aspect"] == 3 and a["edge_mm"] == pytest.approx(20, abs=0.5)
    assert a["delay_frames"] == 0 and len(a["candidates"]) == 4
    masks[3] = np.roll(masks[3], 30, axis=1)
    fixed[3][0][0] = 50
    b = fit([2, 3])
    assert a["scene_outline_error_px"][-1] != b["scene_outline_error_px"][-1]
    for key in ("aspect", "delay_frames", "candidates", "edge_mm", "xy_mm", "yaw_rad"):
        assert a[key] == b[key]
    for invalid in ([], [0.9], [np.nan]):
        with pytest.raises(ValueError, match="aspect"):
            fit(invalid)


def test_wrist_scale_ambiguity_and_measured_box():
    from tools.sim.fit_wrist_cube import fit_box

    # Frontal 40 x 20 mm rectangle 200 mm from the lens. Only the second eye has parallax.
    camera = {"fx": 300, "fy": 300, "cx": 160, "cy": 120, "D": [0] * 5}
    eyes = np.array([[0, 0, 230], [40, 0, 230]])
    rotations = np.stack([np.diag([1, -1, -1])] * 2)
    masks = np.zeros((2, 240, 320), bool)
    masks[0, 105:136, 130:191] = True
    masks[1, 105:136, 70:131] = True

    def fit(size):
        return fit_box(
            masks, eyes, rotations, camera, 0, [0, 0, 25, 0], 1, aspect=2, size_mm=size, probe_mm=10
        )

    free = fit(None)
    for probe in free["scale_probes"]:
        assert probe["drift_px"][0] == 0 and probe["drift_px"][1] > 1
    fixed = fit([40, 20, 30])
    assert fixed["dimensions_mm"] == [40, 20, 30]
    assert fixed["xy_mm"] == pytest.approx([0, 0], abs=0.5)
    assert all(p["scale"] == 1 and p["drift_px"][0] > 0.5 for p in fixed["scale_probes"])
    masks[1] = np.roll(masks[1], 20, axis=1)
    changed = fit([40, 20, 30])
    assert changed["fit_outline_error_px"][1] != fixed["fit_outline_error_px"][1]
    assert changed["xy_mm"] == fixed["xy_mm"]
    for size in ([10, 20, 30], [20, 10, 0], [20, 10, np.nan], [20, 10]):
        with pytest.raises(ValueError):
            fit(size)


def test_tabletop_silhouettes():
    from wmllm.env.bimanual_code.vision import _locate

    # Independent pinhole fixture. 40 x 20 mm top face, 200 mm from both lenses.
    obj = {"name": "beam", "size_m": [0.02, 0.01, 0.01]}
    table = SimpleNamespace(pos=np.array([0, 0, -0.01]), size=np.array([0.5, 0.5, 0.01]))
    k = {"fx": 300, "fy": 300, "cx": 160, "cy": 120, "D": [0] * 5}
    views = {key: (np.array([x, 0, 0.22]), np.diag([1, -1, -1]), k) for key, x in (("a", 0), ("b", 0.02))}

    def rectangle(x):
        mask = np.zeros((240, 320), dtype=bool)
        mask[105:136, x - 30 : x + 31] = True
        return mask

    a, b = rectangle(175), rectangle(145)
    a[:50, :50] = True  # unrelated object clipped at the edge
    pose, evidence = _locate(obj, {"b": b, "a": a}, table, views)
    assert pose["pos_m"] == pytest.approx([0.01, 0, 0.01], abs=0.001)
    assert abs(pose["yaw_rad"]) < 0.04 and all("rejected" not in v for v in evidence.values())
    with pytest.raises(ValueError, match="ambiguous"):
        _locate(obj, {"a": a | rectangle(80)}, table, views)
    with pytest.raises(ValueError, match="Conflicting"):
        _locate(obj, {"a": a, "b": rectangle(200)}, table, views)
    with pytest.raises(ValueError, match="resolution"):
        _locate(obj, {"a": rectangle(160)}, table, {"a": (np.array([0, 0, 1.2]), *views["a"][1:])})


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires Trossen assets and MuJoCo")
def test_first_frame_without_dataset(tmp_path, monkeypatch):
    from wmllm.env.bimanual_code.vision import _color_mask

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "absent"))
    folder = ROOT / "examples/real2sim/first_frame"
    model = folder.parent / "fineart_yellow_bin/model.json"
    obs = json.loads((folder / "observation.json").read_text())
    assert set(obs) == {"id", "q14", "images"}
    images = {key: str(folder / path) for key, path in obs["images"].items()}
    wrist = "cam_right_wrist"
    source = tmp_path / "input.json"

    def bind(data, name, error=None):
        source.write_text(json.dumps(data))
        out = tmp_path / name
        result = cli("observe", "--model", model, "--observation", source, "--out-dir", out, ok=not error)
        if error:
            assert error in result.stderr and not out.exists()
            return
        raw = (out / "task.jsonl").read_text()
        assert all(word not in raw for word in (".jpg", "images", "masks", "steps", "q14_end", "parquet"))
        task = json.loads(raw)
        assert task["metadata"]["estimated_objects"] == ["yellow_cube"]
        assert task["metadata"]["real_fidelity"] == "unverified"
        return task["init_kwargs"]["scene"]["objects"][0]

    current = dict(obs, images=images)
    cube = bind(current, "both")
    assert cube["pos_m"] == pytest.approx([-0.0617, 0.133, -0.033], abs=0.0005)
    assert cube["yaw_rad"] == pytest.approx(0.733, abs=0.02)
    views = json.loads((tmp_path / "both/localization.json").read_text())["objects"]["yellow_cube"]["views"]
    assert "rejected" in views["cam_high"] and views[wrist]["outline_error_px"] < 4
    assert bind(dict(obs, images={wrist: images[wrist]}), "one") == cube
    assert bind(dict(obs, images=dict(reversed(images.items()))), "reversed") == cube
    with Image.open(images[wrist]) as img:
        mask = _color_mask(np.array(img), cube["rgba"])
    Image.fromarray(mask).save(tmp_path / "mask.png")
    masked = {"id": obs["id"], "q14": obs["q14"], "masks": {"yellow_cube": {wrist: "mask.png"}}}
    assert bind(masked, "mask") == cube
    bind(dict(obs, images={"cam_high": images["cam_high"]}), "hidden", "No unambiguous view")
    bind(dict(obs, images={"wrong": images[wrist]}), "camera", "camera names")
    bind(dict(current, q14=obs["q14"][:-1]), "joints", "Invalid 14-D")
    Image.new("L", (640, 360), 128).save(tmp_path / "mask.png")
    bind(masked, "invalid", "binary instance mask")


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    root = Path(os.getenv("WM_AG_DATA", ROOT.parent.parent))
    if (
        not discover_mujoco_python()
        or not (
            Path(os.getenv("DATA_DIR", root / "data")) / "lerobot/FineART/data/chunk-000/file-044.parquet"
        ).is_file()
    ):
        pytest.skip("Requires local FineART assets and isolated MuJoCo environment")
    dest = tmp_path_factory.mktemp("replay")
    cli("build", "--spec", SPEC, "--out-dir", dest)
    return dest


def test_observation_and_calibration(episode, tmp_path):
    model = episode / "model.json"
    initial = episode / "observation.json"
    assert "q14_start" not in model.read_text()
    cli("observe", "--model", model, "--observation", initial, "--out-dir", tmp_path / "reset")
    assert (tmp_path / "reset/task.jsonl").read_bytes() == (episode / "task.jsonl").read_bytes()
    cli(
        "observe", "--scene", episode / "scene.yaml", "--observation", initial, "--out-dir", tmp_path / "yaml"
    )
    assert json.loads((tmp_path / "yaml/model.json").read_text()) == json.loads(model.read_text())
    # Synthetic planar landmarks. Holdout checks the solver, not real camera accuracy.
    points = {
        "camera": "cam_high",
        "resolution": [640, 360],
        "z_m": -0.028,
        "fit": [[0, 0, 0, 0], [300, 0, 0.3, 0], [0, 300, 0, 0.3], [300, 300, 0.3, 0.3]],
        "holdout": [[90, 70, 0.09, 0.07]],
    }
    samples = tmp_path / "samples.json"
    samples.write_text(json.dumps(points))
    cli("calibrate", "--model", model, "--samples", samples, "--out-dir", tmp_path / "new")
    changed = tmp_path / "new/model.json"
    calibrated = json.loads(changed.read_text())
    assert calibrated["parent"] == json.loads(model.read_text())["version"]
    assert calibrated["planes"]["cam_high"]["holdout"]["max_mm"] < 1e-6
    obs = json.loads(initial.read_text())
    obs["objects"]["yellow_cube"] = {"camera": "cam_high", "center_px": [100, 150]}
    inp = tmp_path / "obs.json"
    inp.write_text(json.dumps(obs))
    cli("observe", "--model", changed, "--observation", inp, "--out-dir", tmp_path / "next")
    new = json.loads((tmp_path / "next/task.jsonl").read_text())
    scene = tmp_path / "new/scene.yaml"
    cli("observe", "--scene", scene, "--observation", inp, "--out-dir", tmp_path / "calibrated")
    assert json.loads((tmp_path / "calibrated/task.jsonl").read_text()) == new
    scene.write_text(scene.read_text().replace("table_z_mm: -46", "table_z_mm: -48"))
    stale = cli("observe", "--scene", scene, "--observation", inp, "--out-dir", tmp_path / "stale", ok=False)
    assert "Calibration mismatch" in stale.stderr and not (tmp_path / "stale").exists()
    assert new["init_kwargs"]["scene"]["objects"][0]["pos_m"] == pytest.approx([0.1, 0.15, -0.028])
    assert new["metadata"]["estimated_objects"] == ["yellow_cube"]
    obs["objects"].clear()
    inp.write_text(json.dumps(obs))
    assert (
        "Missing current pose"
        in cli(
            "observe", "--model", model, "--observation", inp, "--out-dir", tmp_path / "bad", ok=False
        ).stderr
    )


def test_asset_variant_without_source_recording(episode, tmp_path):
    changes = {
        "yellow_cube": {
            "mass_kg": 0.11,
            "size_m": [0.016, 0.017, 0.017],
            "friction": [0.6, 0.01, 0.002],
            "rgba": [1, 0.8, 0, 1],
        },
        "right_bin": {"wall_thickness_m": 0.012, "floor_thickness_m": 0.006},
    }
    path = tmp_path / "changes.json"
    path.write_text(json.dumps(changes))
    model = episode / "model.json"
    cli("variant", "--model", model, "--properties", path, "--out-dir", tmp_path / "new")
    new = tmp_path / "new/model.json"
    assert json.loads(new.read_text())["parent"] == json.loads(model.read_text())["version"]
    cli(
        "observe",
        "--model",
        new,
        "--observation",
        episode / "observation.json",
        "--out-dir",
        tmp_path / "obs",
    )
    task = json.loads((tmp_path / "obs/task.jsonl").read_text())
    scene = tmp_path / "new/scene.yaml"
    assert "wall_thickness_mm: 12" in scene.read_text()
    cli(
        "observe",
        "--scene",
        scene,
        "--observation",
        episode / "observation.json",
        "--out-dir",
        tmp_path / "yaml",
    )
    assert json.loads((tmp_path / "yaml/task.jsonl").read_text()) == task
    cube, bin_, _ = task["init_kwargs"]["scene"]["objects"]
    assert cube["mass_kg"] == 0.11 and cube["friction"][0] == 0.6 and bin_["floor_thickness_m"] == 0.006
    for invalid in (
        {"friciton": 0.2},
        {"mass_kg": -1},
        {"mass_kg": True},
        {"size_m": [0.01]},
        {"friction": None},
        {"rgba": [1, 2, 0, 1]},
    ):
        path.write_text(json.dumps({"yellow_cube": invalid}))
        proc = cli("variant", "--model", model, "--properties", path, "--out-dir", tmp_path / "bad", ok=False)
        assert "ValueError" in proc.stderr
        assert not (tmp_path / "bad").exists()


@pytest.mark.skipif(not discover_mujoco_python(), reason="Requires Trossen assets and MuJoCo")
def test_changing_observation_matches_fresh_worker():
    folder = ROOT / "examples/real2sim/fineart_yellow_bin"
    task = TaskSpec.from_dict(json.loads((folder / "task.jsonl").read_text()))
    other = TaskSpec.from_dict(json.loads((folder / "task.jsonl").read_text()))
    other.init_kwargs["q14_start"][0] += 0.01
    cube = other.init_kwargs["scene"]["objects"][0]
    cube["pos_m"][0] -= 0.005
    cube["yaw_rad"] += 0.02
    demo = json.loads((folder / "replay_twin_episode.json").read_text())
    action = FineARTEeDeltaProtocol(position_unit="cm").parse_response(
        json.dumps(demo["compiled_ee_delta_cm"])
    )
    warm, fresh = create_env(task.env_name), create_env(task.env_name)
    try:
        warm.reset(task)
        assert warm.step(action).success
        assert warm.reset(other) == fresh.reset(other)
        assert warm.step(action) == fresh.step(action)
        assert warm.privileged_state() == fresh.privileged_state()
        warm.reset(task)
        assert warm.step(action).success
        assert warm.privileged_state()["world_state"] == demo["world_state_after"]
    finally:
        warm.close()
        fresh.close()


def test_interactive_replay_and_branching(episode):
    raw = (episode / "task.jsonl").read_text()
    assert all(k not in raw for k in ("q14_end", "compiled_ee_delta_cm", "world_state_after", "parquet_path"))
    # AReaL batches heterogeneous object records through Arrow, which fills absent fields with null.
    from wmllm.trainer.backends.areal.task_dataset import load_task_manifest

    manifest = load_task_manifest(episode / "task.jsonl", default_env="fineart_replay", as_hf_dataset=True)
    task = TaskSpec.from_dict(manifest[0])
    demo = json.loads((episode / "replay_twin_episode.json").read_text())
    commands = demo["compiled_ee_delta_cm"]["steps"]
    env = create_env(task.env_name)
    protocol = FineARTEeDeltaProtocol(dynamic_views=True)
    try:
        assert not env.reset(task).frames
        snapshot = env.snapshot()
        partial = env.step(protocol.parse_response(json.dumps({"progress": "", "steps": commands[:9]})))
        assert not partial.success
        env.restore(snapshot)
        full = env.step(protocol.parse_response(json.dumps(demo["compiled_ee_delta_cm"])))
        assert full.success and full.executed_steps == 19
        assert env.privileged_state()["world_state"] == demo["world_state_after"]
        cams = ["cam_right_wrist", "cam_high"]
        visual = replace(task, init_kwargs={**task.init_kwargs, "render_init": True, "cameras": cams})
        first = env.reset(visual)
        assert [f.camera for f in first.frames] == cams
        assert env.reset(visual).frames == first.frames
        # The real rollout driver gets current images only. No demo is sent to the worker.
        driver = AsyncEpisodeDriver(EnvGuard(env), protocol, budget=ContextBudget(max_turns=2))

        async def policy(messages, frames, turn):
            assert sum(m["content"].count("<image>") for m in messages) == len(frames)
            assert len(frames) == (2 if turn == 1 else 0)
            steps = commands[:9] if turn == 1 else commands[9:]
            return ModelTurn(text=json.dumps({"progress": "test", "steps": steps}))

        rollout = asyncio.run(driver.run_episode(visual, policy))
        assert rollout.record.success and len(rollout.transitions) == 2
        assert env.privileged_state()["world_state"] == demo["world_state_after"]
    finally:
        env.close()


def test_loaded_tracking_and_release_sampling(episode, tmp_path):
    output = tmp_path / "audit"
    cli("audit", "--spec", SPEC, "--out-dir", output, "--strict")
    audit = json.loads((output / "audit.json").read_text())
    for mode in ("selected", "automatic"):
        run = audit[mode]
        assert all(run["checks"].values())
        assert run["real_fidelity"] == "unverified"
        assert run["recorded_clock"]["task_success"]
        assert run["recorded_clock"]["summary"]["elapsed_offset_s"]["max"] <= 0.001
        assert max(c["penetration_mm"].get("table_top", 0) for c in run["contacts"]) < 1
        assert len(run["trials"]) == 21
    assert 586 in [w["frame"] for w in audit["automatic"]["waypoints"]]
    for name in ("model.json", "observation.json", "task.jsonl", "replay_twin_episode.json"):
        assert (episode / name).read_bytes() == (
            ROOT / "examples/real2sim/fineart_yellow_bin" / name
        ).read_bytes()
