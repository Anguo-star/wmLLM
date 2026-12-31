"""Model-free contract checks and real isolated physics through the collection ledger."""

import base64
import io
import json
import re
from contextlib import closing
from importlib.util import find_spec
from types import SimpleNamespace

import pytest
from PIL import Image

from wmllm.agent.backends import InvokeResult, TokenUsage
from wmllm.dataset.cot import generate
from wmllm.dataset.cot.audit.generate import _verified_collection
from wmllm.dataset.cot.core.codec import iter_jsonl
from wmllm.dataset.cot.sft_assembly import CoTSFTDataset, SFTSpec, adapt_generated
from wmllm.dataset.cot.sim_adapters import (
    INSPATIO_BATCH,
    MANIFESTS,
    SIM_ENV_ADAPTERS,
    SIM_EXPANSION_CATALOG,
    get_sim_adapter,
    robotwin_holdout,
)
from wmllm.dataset.cot.validation.generate import (
    compact,
    measured_outcome,
    public_measurement,
)
from wmllm.env.inspatio import scene_config
from wmllm.env.inspatio.layouts import batch_path, digest
from wmllm.env.rpc.client import RpcProtocolError

PANDA = "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet"
CALIBRATION = {"embodiment": "Aloha", "width_cm": 9.0, "gripper_width_scale": 2.0}
JOBS = {
    "libero": {"scenario": PANDA, "seed": 1, "suite": "libero_90", "task_id": 0},
    "inspatio_mujoco": {
        "scenario": "piper_retail",
        "seed": 20017,
        "split": "train",
        "batch": INSPATIO_BATCH,
    },
    "robotwin": {"scenario": "handover_block", "seed": 1},
}


def profile_for(name):
    return get_sim_adapter(name, **(CALIBRATION if name == "robotwin" else {}))


def test_catalog_and_online_contract():
    assert {key: entry["tier"] for key, entry in SIM_EXPANSION_CATALOG.items()} == {
        "trossen_bimanual": "P0",
        "libero": "P1",
        "inspatio_mujoco": "P1",
        "robotwin": "P1",
        "simpler": "P2",
        "nero_mujoco": "P2",
        "spar_cosft_sim": "P3",
    }
    assert set(SIM_ENV_ADAPTERS) == {"trossen_bimanual", *JOBS}
    for name, source in SIM_EXPANSION_CATALOG.items():
        assert set(source) == {
            "tier",
            "engine",
            "physics_engine",
            "framework",
            "scene_asset",
            "source_kind",
            "embodiments",
            "runtime",
            "dof",
            "tasks",
            "holdout",
            "cameras",
            "modes",
        }
        assert all(source.values())
        if source["runtime"] == "offline":
            assert source["physics_engine"] == "—"
        else:
            assert source["physics_engine"] in {"MuJoCo", "PhysX"}
        assert isinstance(source["embodiments"], tuple)
        if name in SIM_ENV_ADAPTERS:
            profile = profile_for(name)
            assert find_spec(profile.worker_module)
            assert tuple(profile.cameras) == source["cameras"]
            assert set(source["modes"]) == profile.supported_starts
        else:
            with pytest.raises(ValueError):
                get_sim_adapter(name)


@pytest.mark.parametrize("name", JOBS)
@pytest.mark.parametrize("start", ["checkpoint_takeover", "failure_recovery", "feedback_self_correction"])
def test_autonomous_only_sources_reject_unsupported_starts(name, start):
    assert SIM_EXPANSION_CATALOG[name]["modes"] == ("autonomous",)
    with pytest.raises(ValueError, match="Invalid generation scene"):
        profile_for(name).validate_job(dict(JOBS[name], start=start))


def test_training_partitions():
    panda = profile_for("libero")
    valid = dict(JOBS["libero"], start="autonomous")
    panda.validate_job(valid)
    for suite in ("libero_spatial", "libero_goal", "libero_object", "libero_10"):
        with pytest.raises(ValueError):
            panda.validate_job(dict(valid, suite=suite))
    for sample in json.loads((MANIFESTS / "libero_plus_v1.json").read_bytes())[
        "samples"
    ]:
        for field in ("name", "original"):
            with pytest.raises(ValueError):
                panda.validate_job(dict(valid, scenario=sample[field]))

    piper = profile_for("inspatio_mujoco")
    manifest = json.loads(batch_path(INSPATIO_BATCH).read_bytes())
    assert digest(manifest) == INSPATIO_BATCH and manifest["scene"] == digest(
        scene_config()
    )
    assert sum(c["partition"] == "train" for c in manifest["cases"]) == 128
    valid = dict(
        JOBS["inspatio_mujoco"], start="autonomous", scene_digest=manifest["scene"]
    )
    for case in manifest["cases"]:
        job = dict(valid, seed=case["seed"])
        if case["partition"] == "train":
            piper.validate_job(job)
        else:
            with pytest.raises(ValueError):
                piper.validate_job(job)
    for key in ("split", "batch", "scene_digest"):
        with pytest.raises(ValueError):
            piper.validate_job({**valid, key: "invalid"})

    twin = profile_for("robotwin")
    valid = dict(JOBS["robotwin"], start="autonomous")
    twin.validate_job(valid)
    with pytest.raises(ValueError, match="calibrated embodiment"):
        get_sim_adapter("robotwin").validate_job(valid)
    pairs, seeds = robotwin_holdout()
    assert (len(pairs), len(seeds)) == (500, 44)
    for task, seed in pairs:
        with pytest.raises(ValueError, match="Held-out"):
            twin.validate_job(dict(valid, scenario=task, seed=seed))
    for seed in seeds:
        with pytest.raises(ValueError, match="Held-out"):
            twin.validate_job(dict(valid, seed=seed))
    for key in CALIBRATION:
        with pytest.raises(ValueError):
            get_sim_adapter("robotwin", **{**CALIBRATION, key: None})


@pytest.mark.parametrize(
    "name,invalid",
    [
        ("libero", {"suite": "libero_10"}),
        ("inspatio_mujoco", {"split": "dev"}),
        ("robotwin", {"seed": 100000}),
    ],
)
def test_rpc_rejects_holdouts_before_reset(name, invalid):
    profile = profile_for(name)
    params = {**profile.scene(dict(JOBS[name], start="autonomous")), **invalid}
    with closing(profile.factory()) as env:
        assert env._call("ping", {}) == {"status": "ok"}
        with pytest.raises(
            RpcProtocolError,
            match="ValueError: (Only LIBERO|Expected a matching|Held-out)",
        ):
            env._call("start", params)
        params.pop("start")
        params["seeds"] = [params.pop("seed")]
        with pytest.raises(
            RpcProtocolError,
            match="ValueError: (Only LIBERO|Expected a matching|Held-out)",
        ):
            env._call("layouts", params)
        assert env._call("ping", {}) == {"status": "ok"}


def check_views(observation, profile):
    assert re.fullmatch("[0-9a-f]{64}", observation["state_hash"])
    assert observation["frames"].keys() == profile.cameras.keys()
    assert len(set(observation["frames"].values())) == len(profile.cameras)
    for data in observation["frames"].values():
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
            assert image.format == "JPEG" and min(image.size) >= 128
            image.load()
            assert any(hi - lo > 10 for lo, hi in image.getextrema())


def check_piper_rejection(options):
    profile = profile_for("inspatio_mujoco")
    (job,) = options["jobs"]
    with closing(profile.factory()) as env:
        layouts = env._call(
            "layouts",
            {
                "scenario": job["scenario"],
                "seeds": [job["seed"]],
                **profile.binding(job),
            },
        )
        layout = layouts[str(job["seed"])]
        initial = env._call("start", profile.scene(job))
        assert initial["layout_hash"] == layout and initial["prefix_steps"] == 0
        assert initial["injected"] is initial["pair"] is None
        # The first waypoint exceeds the physical stroke. Neither side nor the suffix moves.
        rejection = env._call(
            "execute",
            {
                "actions": [{"left_gripper": {"width": 8.9}}, {"right_arm": {"z": 1}}],
            },
        )
        assert rejection["feedback"]["failed_arms"] == ["left"]
        assert rejection["feedback"]["status"] == "error"
        assert rejection["feedback"]["skipped_steps"] == 2
        assert rejection["stop_state_hash"] == initial["start_state_hash"]
        assert rejection["measured_outcomes"] == []

    return initial["start_state_hash"]


@pytest.mark.parametrize("name", JOBS)
def test_physics_to_ledger_and_sft(tmp_path, name):
    profile = profile_for(name)
    if name == "libero":
        # A reproducible physical positive control for the native drawer judge.
        actions = [
            {"arm": {"x": 20, "y": 4, "yaw": 0.1}, "gripper": {"width": -7.7}},
            {"arm": {"z": -14}},
            {"arm": {"y": -26}},
        ]
        subtask = "Push the top drawer closed"
        think = (
            "The open top drawer projects into the approach. I can move 20 cm across with the fingers "
            "together above it, lower 14 cm in front of the face, then push along negative y. "
            "Contact with the closed cabinet should limit the last 26 cm of travel."
        )
    else:
        actions = [{"left_arm": {"z": 1}, "left_gripper": {"width": -1}}]
        subtask = "Test wrist clearance"
        think = (
            "The left fingers are apart above the workspace. Lifting the left wrist by 1 cm while narrowing "
            "the gap by 1 cm keeps the pads clear of the table. The right hand can hold its position "
            "until the left approach is aligned."
        )

    def fake_teacher(*args, **kwargs):
        def invoke(request):
            assert [f.camera for f in request.frames] == list(profile.cameras)
            data = {
                "think": think,
                "action_json": compact({"subtask": subtask, "actions": actions}),
            }
            # Synthetic metering for the local transport. No provider is instantiated.
            return InvokeResult(
                text=compact(data),
                data=data,
                usage=TokenUsage(input_tokens=1, output_tokens=1),
            )

        return SimpleNamespace(mode="single_call", backend="local", invoke=invoke)

    settings = dict(
        model="codex:local-fixture",
        max_turns=1,
        **profile.metadata,
        jobs=[dict(JOBS[name], start="autonomous", request_mode="actions")],
    )
    out = tmp_path / name
    options = generate.prepare(settings, preflight=False)
    try:
        if name == "inspatio_mujoco":
            initial_hash = check_piper_rejection(options)
        generate.execute(options, out, allow_models=True, factory=fake_teacher)
    except RpcProtocolError as exc:
        if name == "robotwin" and re.search(
            r"failed to find a rendering device|no (available )?cuda gpus|"
            r"vk::.*(ErrorIncompatibleDriver|ErrorInitializationFailed)|"
            r"CUDA driver version is insufficient|Found no NVIDIA driver",
            str(exc),
            re.IGNORECASE,
        ):
            pytest.skip(f"SAPIEN device unavailable: {exc}")
        raise
    (row,) = iter_jsonl(out / "turns.jsonl")
    assert "error" not in row, row.get("error_detail")
    assert row["batch"]["live_calls"] == 1
    assert (out / "report.html").stat().st_size
    if name == "inspatio_mujoco":
        assert row["start_state_hash"] == initial_hash
        assert _verified_collection(out)[0]["layout_batch"] == INSPATIO_BATCH
        manifest = json.loads((out / "manifest.json").read_bytes())
        assert manifest["settings"]["jobs"][0]["batch"] == INSPATIO_BATCH
        assert json.loads((out / "summary.json").read_bytes())["batch"] == row["batch"]
    assert re.fullmatch("[a-f0-9]{64}", row["layout_hash"])
    for key in ("observation", "stop_observation"):
        check_views(row[key], profile)
    run = row["execution"]
    assert run["feedback"]["status"] == "ok" and run["feedback"][
        "executed_steps"
    ] == len(actions)
    assert run["task_success"] is (name == "libero")
    prev = row["start_state_hash"]
    for step, action in zip(run["step_records"], actions, strict=True):
        assert step["action"] == action and step["physics_ticks"] > 0
        assert prev == step["start_state_hash"] != step["end_state_hash"]
        prev = step["end_state_hash"]
        assert step["measured_outcome"] == measured_outcome(
            step["before_state"], step["after_state"]
        )
    assert prev == run["stop_state_hash"] == row["stop_observation"]["state_hash"]
    first = run["step_records"][0]
    if name == "libero":
        assert first["measured_outcome"]["arm"]["x"] > 15
        assert first["after_state"]["arm"]["yaw"] - first["before_state"]["arm"][
            "yaw"
        ] == pytest.approx(0.1, abs=0.02)
        assert first["after_state"]["gripper"]["width"] < 0.3
        spec = adapt_generated(row)
    else:
        assert first["measured_outcome"]["left_arm"]["z"] > 0.5
        assert first["target_state"]["left_gripper"]["width"] == pytest.approx(
            first["before_state"]["left_gripper"]["width"] - 1
        )
        assert first["measured_outcome"]["left_gripper"]["width"] < 0
        if name == "inspatio_mujoco":
            assert first["measured_outcome"]["left_gripper"]["width"] == -1
        assert row["supervision"]["loss"] is False
        with pytest.raises(ValueError, match="Unsupervised"):
            adapt_generated(row)
        # Check the two wire formats in memory only. Never change the failed ledger's mask.
        obs = row["observation"]
        spec = SFTSpec(
            task=row["instruction"],
            state=public_measurement(obs["state"], profile=profile),
            raw_text=row["teacher_reply"]["raw_text"],
            mode=row["request_mode"],
            images=tuple(obs["frames"][key] for key in profile.cameras),
            metadata=profile.metadata,
            measured_outcomes=run["measured_outcomes"],
        )
    for mode, filename in (("cot", "sft_cot"), ("fast", "fast_measured_rollout")):
        sample = CoTSFTDataset([spec], think_mode=mode)[0]
        candidates = list(iter_jsonl(out / "candidates" / f"{filename}.jsonl"))
        assert len(candidates) == int(run["task_success"])
        if candidates:
            assert candidates[0]["messages"] == sample["messages"]
        answer = sample["messages"][-1]["content"]
        if mode == "cot":
            assert answer == row["teacher_reply"]["raw_text"]
        else:
            assert json.loads(answer)["rollout"] == [
                {"action": a, "outcome": o}
                for a, o in zip(actions, run["measured_outcomes"], strict=True)
            ]
