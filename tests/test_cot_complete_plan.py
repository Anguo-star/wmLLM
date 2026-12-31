"""Offline coverage of cross-embodiment global planning. No live model or corpus needed."""

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from wmllm.agent.backends import InvokeResult, TokenUsage
from wmllm.dataset.cot import motion, pipeline, planning
from wmllm.dataset.cot.plan_checks import complete_plan_count

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/data/cot/recipes/fineart_global10.yaml"


def test_global_plan_phase_rule_matches_embodiment():
    sources = motion.load_config_mapping(motion.DEFAULT_CONFIG)["sources"]
    for name, source in sources.items():
        prompt = planning.build_global_plan_system_prompt(source)
        if source["bimanual"]:
            assert "BIMANUAL COORDINATION" in prompt, name
            assert "SINGLE-ARM" not in prompt, name
        else:
            assert "SINGLE-ARM PHASES" in prompt, name
            assert "bimanual" not in prompt.lower(), name
            assert "handover" not in prompt, name
        assert "PRESERVE FAILED ATTEMPTS & RETRIES" in prompt, name
        assert "EXACT COVERAGE" in prompt, name


def test_global_recipe_explicit_models_and_complete_selection(tmp_path):
    recipe = yaml.safe_load(RECIPE.read_text())
    with pytest.raises(ValueError, match="allow-models"):
        list(pipeline._plan(recipe, tmp_path, False))
    steps = list(pipeline._plan(recipe, tmp_path, True))
    assert [s[1] for s in steps] == ["motion", "plan", "synthesize"]
    assert str(tmp_path / "motion/fineart/episodes.jsonl") in steps[1][2]
    assert str(tmp_path / "plan/fineart/frames.jsonl") in steps[2][2]
    assert "--complete-plan" in steps[2][2]
    for field in ("limit", "max_actions_per_episode"):
        with pytest.raises(ValueError, match="sampling limits"):
            list(
                pipeline._plan(
                    {
                        "steps": [
                            *recipe["steps"][:-1],
                            {**recipe["steps"][-1], field: 8},
                        ]
                    },
                    tmp_path,
                    True,
                )
            )


def test_plan_never_fills_missing_motion_with_an_invented_boundary():
    valid = {
        "actions": [
            {"start_frame": 0, "action_end_frame": 5},
            {"start_frame": 9, "action_end_frame": 12},
        ]
    }
    planning.validate_window_plan(valid, [[0, 5], [9, 12]], [0, 10])
    with pytest.raises(ValueError, match="Non-contiguous"):
        planning.validate_window_plan(valid, [[0, 12]], [0])
    with pytest.raises(ValueError, match="inventory"):
        planning.validate_window_plan(
            dict(valid, inventory=[{"id": "cup", "first_observed_frame": 2}]),
            [[0, 5], [9, 12]],
            [0, 10],
        )


class _Planner:
    calls = 0
    mode = "single_call"
    backend = "offline"

    def invoke(self, request):
        self.calls += 1
        assert request.frames and request.schema_name == "global_episode_plan_v1"
        assert "inventory" in request.schema["required"]
        data = {
            "episode_overview": "private-planner-text",
            "inventory": [
                {"id": "private-id", "appearance": "white", "first_observed_frame": 1}
            ],
            "actions": [
                {
                    "start_frame": start,
                    "action_end_frame": start + 5,
                    "rough_phase": "physical_interaction",
                    "plan_note": "private-hindsight",
                }
                for start in range(1, 61, 5)
            ],
        }
        return InvokeResult(
            json.dumps(data),
            data=data,
            usage=TokenUsage(input_tokens=200, output_tokens=50, total_tokens=250),
        )


def test_single_arm_full_plan_no_hindsight_and_missing_opening(tmp_path):
    cfg = motion.load_config_mapping(motion.DEFAULT_CONFIG)
    cfg["planning"]["include_inventory"] = True
    cfg["planning"]["check_opening_frame"] = True
    # A single arm, a 5 Hz stream, a camera boot frame with no observable image.
    cam = cfg["sources"]["bridge"]["fixed_cameras"][0]
    for name, level in [("valid.jpg", 120), ("black.jpg", 0)]:
        Image.new("RGB", (64, 48), (level,) * 3).save(tmp_path / name)
    ep = {
        "group": "bridge:50",
        "source": "bridge",
        "task": "Move the cup",
        "episode_id": 50,
        "fps": 5,
        "length": 62,
        "other_ranges": [],
        "timestamps": [i / 5 for i in range(62)],
        "states": [[i / 500, 0.0, 0.2, 0.0, 0.0, 0.0, 0.8] for i in range(62)],
        "images_by_step": {
            str(i): {cam: "valid.jpg" if i else "black.jpg"} for i in range(62)
        },
    }
    source = tmp_path / "episodes.jsonl"
    source.write_text(json.dumps(ep) + "\n")
    planner = _Planner()
    root = tmp_path / "plan"
    report = planning.run_batch_global_planning(
        source,
        root,
        source="bridge",
        planner=planner,
        motion_cfg=cfg,
        data_dir=tmp_path,
    )
    out = root / "bridge"
    assert report["episodes_planned"] == 1, (out / "quarantine.jsonl").read_text()
    assert report["total_tokens"] == 250 and planner.calls == 1
    assert "private-hindsight" in (out / "planning_audit.jsonl").read_text()
    for name in ["episodes", "windows", "frames", "segments", "holds"]:
        assert "private-" not in (out / (name + ".jsonl")).read_text()
    ep_out = json.loads((out / "episodes.jsonl").read_text())
    assert ep_out["other_ranges"][0]["kind"] == "unobservable_opening"
    packet_path = out / "frames.jsonl"
    assert complete_plan_count(packet_path, "bridge") == 12
    # Drop a transport response on every live call. This must not abort a batch
    # or silently pass when it recorded no annotations.
    from wmllm.dataset.cot import synthesis

    class TimeoutBackend:
        mode = "single_call"
        backend = "offline"

        def invoke(self, request):
            raise TimeoutError("offline timeout probe")

    output = tmp_path / "timeout"
    summary = synthesis.run_batch_cot_synthesis(
        packet_path,
        output,
        source="bridge",
        synthesizer=synthesis.CausalCotSynthesizer(
            TimeoutBackend(), embodiment_cfg=cfg["sources"]["bridge"], strategy="2A"
        ),
        embodiment_cfg=cfg["sources"]["bridge"],
        data_dir=tmp_path,
        limit=12,
        plan_metadata={"complete_plan": True},
    )
    assert summary["records_synthesized"] == 0
    assert summary["quarantined_records"] == summary["unmetered_calls"] == 12
    assert len((output / "progress.jsonl").read_text().splitlines()) == 12
    assert all(
        json.loads(line)["issues"][0]["code"] == "transport_timeout"
        for line in (output / "causal_audit.jsonl").read_text().splitlines()
    )

    packets = packet_path.read_text().splitlines()
    assert json.loads(packets[0])["frame"] == 1
    packet_path.write_text("\n".join(packets[:-1]) + "\n")
    with pytest.raises(ValueError, match="counts"):
        complete_plan_count(packet_path, "bridge")


def test_checkpoint_reuses_only_same_model_input(tmp_path):
    from wmllm.agent.backends import InvokeRequest
    from wmllm.api.types import CameraFrame
    from wmllm.dataset.cot.plan_checkpoint import PlanCheckpoint

    class Backend:
        mode = "single_call"
        backend = "offline"
        calls = 0

        def invoke(self, req):
            assert req.timeout_s == 540
            self.calls += 1
            return InvokeResult(
                '{"ok":true}',
                data={"ok": True},
                reasoning="private-note",
                usage=TokenUsage(input_tokens=10, output_tokens=2, total_tokens=12),
            )

    backend = Backend()
    first = PlanCheckpoint(backend, tmp_path / "a", None, ("model",), 540)
    next_run = PlanCheckpoint(backend, tmp_path / "b", tmp_path / "a", ("model",), 540)
    changed = PlanCheckpoint(backend, tmp_path / "c", tmp_path / "a", ("model-2",), 540)

    def req(msg, img):
        return InvokeRequest(
            messages=[{"role": "user", "content": msg}],
            frames=[CameraFrame(camera="left", image_base64=img)],
        )

    first.invoke(req("original", "aW1hZ2U="))
    replay = next_run.invoke(req("original", "aW1hZ2U="))
    assert (
        backend.calls == 1
        and replay.data == {"ok": True}
        and replay.usage.total_tokens == 12
    )
    stored = next((tmp_path / "b/responses").glob("*.json")).read_text()
    assert json.loads(stored)["replayed"]
    assert all(s not in stored for s in ("original", "private-note", "aW1hZ2U="))
    changed.invoke(req("original", "aW1hZ2U="))
    next_run.invoke(req("modified", "aW1hZ2U="))
    next_run.invoke(req("original", "eA=="))
    assert backend.calls == 4


def test_selection_refuses_missing_or_repeated_episodes(tmp_path):
    cfg = motion.load_config_mapping(motion.DEFAULT_CONFIG)
    f = tmp_path / "episodes.jsonl"
    for count, reason in [(1, "Missing requested"), (2, "Duplicate episode")]:
        f.write_text(
            (json.dumps({"episode_id": 50, "source": "bridge"}) + "\n") * count
        )
        with pytest.raises(ValueError, match=reason):
            planning.run_batch_global_planning(
                f,
                tmp_path / "out",
                source="bridge",
                planner=_Planner(),
                motion_cfg=cfg,
                data_dir=tmp_path,
                episodes_filter=[50, 53],
            )


def test_coverage_checks_generated_records_and_causal_history(tmp_path):
    from wmllm.dataset.cot.plan_checks import verify_plan_output

    packets = tmp_path / "frames.jsonl"
    output = tmp_path / "cot_actions.jsonl"
    source = {"group": "bridge:50", "episode_id": 50}
    packet = {
        **source,
        "action_index": 0,
        "frame": 1,
        "end_frame": 6,
        "confirmed_frame": 7,
    }
    packets.write_text(json.dumps(packet) + "\n")
    output.write_text("")
    with pytest.raises(ValueError, match="Missing 1"):
        verify_plan_output(packets, tmp_path)
    row = {
        "source": source,
        "record_id": "a",
        "action_index": 0,
        "action": {"start_frame": 1},
        "state_before": {"frame": 1, "evidence": [{"frame": 1}], "prior_memory": []},
        "result": {
            "confirmed_frame": 7,
            "action_end_frame": 6,
            "evidence": [{"frame": 7}],
        },
    }
    output.write_text(json.dumps(row) + "\n")
    assert verify_plan_output(packets, tmp_path) == 1
    output.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        verify_plan_output(packets, tmp_path)
    row["state_before"]["prior_memory"].append(
        {"confirmed_frame": 5, "action_index": 0}
    )
    output.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Future"):
        verify_plan_output(packets, tmp_path)


def test_recycling_preserves_in_process_history_and_only_counts_live_calls(tmp_path):
    from wmllm.agent.backends import InvokeRequest
    from wmllm.dataset.cot.plan_checkpoint import PlanCheckpoint

    class Backend:
        mode = "single_call"
        backend = "codex_app_server"

        def __init__(self):
            self.events = []

        def invoke(self, req):
            self.events.append(req.messages[0]["content"])
            return InvokeResult("{}", data={}, usage=TokenUsage(total_tokens=12))

        def close(self):
            self.events.append("reset")

    backend = Backend()

    def req(label):
        return InvokeRequest(messages=[{"role": "user", "content": label}])

    first = PlanCheckpoint(
        backend, tmp_path / "a", None, ("model",), 240, server_max_calls=2
    )
    first.invoke(req("cached"))
    second = PlanCheckpoint(
        backend, tmp_path / "b", tmp_path / "a", ("model",), 240, server_max_calls=2
    )
    for key in ("cached", "1", "2", "3"):
        second.invoke(req(key))
    assert backend.events == ["cached", "1", "2", "reset", "3"]
