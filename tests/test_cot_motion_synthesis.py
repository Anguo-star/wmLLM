"""Unit and adversarial regression tests for cross-embodiment CoT motion indexing, `ljx` v1.3 validation, bridge, and causal synthesis."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from typing import Any, Self

import numpy as np
import pytest
from PIL import Image

from wmllm.agent.backends import InvokeRequest, InvokeResult, TokenUsage
from wmllm.api.types import CameraFrame
from wmllm.dataset.cot import pipeline
from wmllm.dataset.cot.bridge import bridge_published_cot_jsonl
from wmllm.dataset.cot.motion import (
    DEFAULT_CONFIG,
    classify_fineart_aperture_grade,
    detect_visual_passive_settle_frame,
    inspect_rgb_frame_bytes,
    load_config_mapping,
    normalize_task_text,
    regular_frame_times,
    run_batch_motion_pipeline,
    sample_stationary_hold_segments,
    segment_episode_motion,
    validate_worker_count,
)
from wmllm.dataset.cot.synthesis import (
    CausalCotSynthesizer,
    atomic_repair_action_record,
    collect_cot_issues,
    compile_episode_cot,
    run_batch_cot_synthesis,
    validate_object_id,
)

CFG = load_config_mapping(DEFAULT_CONFIG)


def _jpeg_bytes(rgb_value: int, size: tuple[int, int] = (32, 32)) -> bytes:
    arr = np.full((size[1], size[0], 3), rgb_value, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_worker_bounds_task_hygiene_and_float32_clock_rescue() -> None:
    assert validate_worker_count(100) == 100
    assert validate_worker_count(128) == 128
    assert validate_worker_count(160) == 160
    for bad in (0, 99, 161, True):
        with pytest.raises((TypeError, ValueError)):
            validate_worker_count(bad)  # type: ignore[arg-type]

    # DROID / Bridge / HY placeholder task filtering
    for placeholder in (
        "",
        "   ",
        " |  | ",
        "No action | No action | No action",
        "No action | Not action | No action",
        "__UNKNOWN__",
        [" |  | ", "No action"],
    ):
        assert normalize_task_text(placeholder) is None
    assert (
        normalize_task_text("Pour yellow cup | Pour yellow cup | Pour into pink bowl")
        == "Pour yellow cup | Pour into pink bowl"
    )

    # Rescue 88,050-frame FineART float32 `frame_index / 30` grid (`ep36699`)
    long_f32 = (np.arange(88050, dtype=np.float64) / 30.0).astype(np.float32)
    assert regular_frame_times(long_f32.astype(np.float64), 30.0, dtype=np.float32)
    bad_times = long_f32.astype(np.float64).copy()
    bad_times[500] = bad_times[499]
    assert not regular_frame_times(bad_times, 30.0, dtype=np.float32)


def test_cross_embodiment_motion_granularity_idle_stripping_and_soft_windowing() -> (
    None
):
    timing = CFG["timing"]

    # 1) FineART 30 Hz: 1.5s prefix idle + approach + close & micro-lift merge + failed close->reopen NOT merged + 1.5s suffix idle
    fps = 30.0
    n = 300  # 10s
    t = np.arange(n, dtype=np.float64) / fps
    states = np.zeros((n, 14), dtype=np.float64)
    states[:, 6] = 0.036  # left open (36 mm)
    states[:, 13] = 0.015
    # Frames 45..90: left arm smooth reach
    states[45:91, 0] = np.linspace(0.0, 0.45, 46)
    # Frames 90..105: left jaw close (36 mm -> 4 mm) + frames 105..113 (0.26s) micro-lift (`-joint_1` up) -> MUST MERGE!
    states[90:106, 0] = 0.45
    states[90:106, 6] = np.linspace(0.036, 0.004, 16)
    states[105:114, 0] = 0.45
    states[105:114, 6] = 0.004
    states[105:114, 1] = np.linspace(0.0, -0.08, 9)
    # Frames 114..150: 1.2s stationary pause -> routed to `other_ranges`!
    states[114:151] = states[113]
    # Frames 150..175: out-and-back excursion returning to exact start pose -> MUST NOT be classified as stationary!
    ang = np.sin(np.linspace(0.0, np.pi, 26)) * 0.30
    states[150:176] = states[113]
    states[150:176, 7] = ang
    # Frames 176..200: right jaw close then immediate 200..220 reopen (failed grasp -> retry) -> MUST NOT MERGE!
    states[176:201] = states[175]
    states[176:201, 13] = np.linspace(0.035, 0.002, 25)
    states[200:221] = states[200]
    states[200:221, 13] = np.linspace(0.002, 0.035, 21)
    # Frames 221..299: 2.6s suffix idle -> routed to `other_ranges`!
    states[221:] = states[220]

    res = segment_episode_motion(
        "fineart",
        states,
        t,
        fps=fps,
        source_cfg=CFG["sources"]["fineart"],
        timing_cfg=timing,
    )
    assert len(res["other_ranges"]) >= 3
    assert res["other_ranges"][0]["start_frame"] == 0
    assert res["other_ranges"][-1]["end_frame"] == n - 1
    assert any(
        s.get("merged_micro_motion") == "close_plus_lift_verify"
        for s in res["segments"]
    )
    # Verify failed close -> immediate reopen stayed separate and reopen segment is causally flagged (without future-to-past backfill!)
    assert any(s.get("attempt_flag") == "reversal_or_retry" for s in res["segments"])
    assert res["stats"]["posthoc_reopen_pairs"]
    # Verify F3 process_frames are strictly ordered, deduplicated, and within `[start, end]`
    for seg in res["segments"]:
        pf = seg["process_frames"]
        assert pf == sorted(set(pf)) and 2 <= len(pf) <= 4
        assert pf[0] == seg["start_frame"] and pf[-1] == seg["action_end_frame"]
        assert all(lb < seg["start_frame"] for lb in seg["causal_lookback_frames"])

    # 2) Long episode (`75s` at 20 Hz RoboCasa PandaOmron 16D) -> soft-cut `20-45s` windows + `+4.5s` right buffer
    rc_fps = 20.0
    rc_n = 1500  # 75s
    rc_t = np.arange(rc_n, dtype=np.float64) / rc_fps
    rc_st = np.zeros((rc_n, 16), dtype=np.float64)
    rc_st[:, 6] = 1.0  # unit base_quat w
    rc_st[:, 13] = 1.0  # unit eef_quat w
    rc_st[:, 7] = 0.25 + 0.15 * np.sin(rc_t * 1.2)
    rc_st[:, 14] = 0.02 + 0.01 * np.cos(rc_t * 0.8)
    rc_st[:, 15] = -rc_st[:, 14]
    rc_res = segment_episode_motion(
        "robocasa_composite",
        rc_st,
        rc_t,
        fps=rc_fps,
        source_cfg=CFG["sources"]["robocasa_composite"],
        timing_cfg=timing,
    )
    assert len(rc_res["windows"]) >= 2
    for w in rc_res["windows"]:
        dur = (w["end_frame"] - w["start_frame"]) / rc_fps
        assert dur <= 45.5
        assert w["soft_end_frame"] >= w["confirmed_frame"]

    # 3) HY-UMI antipodal quaternion invariance (`q` vs `-q` flip produces 0 false rotation spike)
    hy_n = 60
    hy_t = np.arange(hy_n, dtype=np.float64) / 30.0
    hy_st = np.zeros((hy_n, 16), dtype=np.float64)
    hy_st[:, 6] = 1.0
    hy_st[:, 14] = 1.0
    hy_st[1::2, 3:7] *= -1.0  # flip `q` to `-q` every other frame while stationary!
    hy_res = segment_episode_motion(
        "hy_umi",
        hy_st,
        hy_t,
        fps=30.0,
        source_cfg=CFG["sources"]["hy_umi"],
        timing_cfg=timing,
    )
    assert hy_res["segments"] == []
    assert hy_res["other_ranges"] == [
        {
            "start_frame": 0,
            "end_frame": 59,
            "duration_s": round(59 / 30.0, 4),
            "kind": "stationary_idle",
        }
    ]


def test_rgb_hygiene_and_end_to_end_sharded_pipeline(tmp_path: Path) -> None:
    assert inspect_rgb_frame_bytes(b"\x00")["reason"] == "corrupt_or_truncated_bytes"
    assert inspect_rgb_frame_bytes(_jpeg_bytes(3))["reason"] == "near_black_view"
    ok_rep = inspect_rgb_frame_bytes(_jpeg_bytes(120))
    assert ok_rep["valid"] is True

    # Build a synthetic DROID failure dataset with 1 valid episode and 1 placeholder-task episode
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    ds_root = tmp_path / "nvidia/Cosmos3-DROID/failure"
    (ds_root / "meta/episodes").mkdir(parents=True)
    (ds_root / "data/chunk-000").mkdir(parents=True)
    info = {
        "fps": 15,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state.cartesian_position": {"dtype": "float32", "shape": [6]},
            "observation.state.gripper_position": {"dtype": "float32", "shape": [1]},
        },
    }
    (ds_root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "tasks": [[" |  | "], ["Pick up the blue marker"]],
                "length": [20, 30],
                "data/chunk_index": [0, 0],
                "data/file_index": [0, 0],
                "dataset_from_index": [0, 20],
                "dataset_to_index": [20, 50],
            }
        ),
        ds_root / "meta/episodes/file-000.parquet",
    )
    cart_rows = [[0.2, 0.0, 0.1, 0.0, 0.0, 0.0]] * 20 + [
        [0.2 + 0.01 * i, 0.0, 0.1, 0.0, 0.0, 0.0] for i in range(30)
    ]
    pq.write_table(
        pa.table(
            {
                "episode_index": [0] * 20 + [1] * 30,
                "frame_index": list(range(20)) + list(range(30)),
                "timestamp": [i / 15.0 for i in range(20)]
                + [i / 15.0 for i in range(30)],
                "observation.state.cartesian_position": cart_rows,
                "observation.state.gripper_position": [0.0] * 50,
            }
        ),
        ds_root / "data/chunk-000/file-000.parquet",
    )

    out_dir = tmp_path / "cot_motion_out"
    summary = run_batch_motion_pipeline(
        out_dir,
        data_dir=tmp_path,
        workers=2,
        sources_filter=["droid_failure"],
        media_sample_per_source=0,
        allow_small_workers_for_tests=True,
    )
    assert summary["by_source"]["droid_failure"]["eligible_episodes"] == 1
    assert summary["by_source"]["droid_failure"]["quarantine_reasons"] == {
        "unlabeled_failure": 1
    }
    ep_row = json.loads(
        (out_dir / "droid_failure/episodes.jsonl").read_text().splitlines()[0]
    )
    # Public group ID must NEVER expose "failure" or "success"
    assert "failure" not in ep_row["group"] and ep_row["group"].startswith("droid:")
    assert (out_dir / "SHA256SUMS").is_file()


def _valid_fineart_cot_record() -> dict[str, Any]:
    return {
        "schema_version": "wmllm_action_cot/1.3",
        "record_id": "rec_001",
        "source": {"dataset_id": "FineART", "episode_id": 141, "group": "fineart:141"},
        "task": "Place the red cup onto the tray",
        "action_index": 0,
        "state_before": {
            "frame": 30,
            "prior_memory": [],
            "evidence": [
                {
                    "frame": 30,
                    "camera": "observation.images.cam_high",
                    "video": "v.mp4",
                    "pts_s": 1.0,
                }
            ],
            "summary": "The red cup rests upright on the center of the table with both grippers clear above.",
            "grippers": {
                "left": {
                    "opening_state": "open",
                    "holding": None,
                    "contact_state": "no_contact",
                    "carriage_mm": 35.0,
                    "aperture_grade": "widely_open",
                },
                "right": {
                    "opening_state": "closed",
                    "holding": None,
                    "contact_state": "no_contact",
                    "carriage_mm": 1.5,
                    "aperture_grade": "nearly_closed",
                },
            },
            "objects": [
                {
                    "id": "red_cup",
                    "state": "upright on table center",
                    "held_by": None,
                    "supported_by": "table",
                },
                {
                    "id": "remaining_cups",
                    "state": "clustered near back edge",
                    "held_by": None,
                    "supported_by": "table",
                },
            ],
            "relations": [
                "The left gripper hovers clear above the rim of the red cup."
            ],
        },
        "action": {
            "start_frame": 30,
            "name": "Close left gripper around red cup",
            "phase": "physical_interaction",
            "description": "The left arm descends around the red cup wall and closes its jaws to clamp the body.",
            "effectors": [
                {"id": "left", "parameters": {"grip_delta": -24.0}},
                {"id": "right", "parameters": {"grip_delta": 0.0}},
            ],
        },
        "result": {
            "action_end_frame": 75,
            "confirmed_frame": 82,
            "evidence": [
                {
                    "frame": 82,
                    "camera": "observation.images.cam_high",
                    "video": "v.mp4",
                    "pts_s": 2.733,
                }
            ],
            "summary": "Both jaws of the left gripper remain pressed against the red cup sidewall.",
            "outcome": "succeeded",
            "state_changes": [
                "The left gripper now holds the red cup sidewall in part-to-stable contact."
            ],
            "transition_reasoning": "Because the open left jaws aligned around the cup center before closing, inward jaw travel established opposing sidewall contact without tipping the cup.",
            "memory_update": {
                "memory_status": "confirmed",
                "text": "The left gripper clamped the red cup on the table.",
            },
        },
        "object_inventory": {
            "objects": ["red_cup", "remaining_cups"],
            "supports": ["table", "plastic_tray"],
            "ignored_background": ["wall_poster"],
        },
    }


def test_ljx_pitfall_validators_atomic_repair_compiler_synthesizer_and_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wmllm.dataset.cot.synthesis as cot_synth

    monkeypatch.setattr(cot_synth, "DEFAULT_GATE_MODE", "strict")
    fa_cfg = CFG["sources"]["fineart"]
    droid_cfg = CFG["sources"]["droid_success"]

    clean = _valid_fineart_cot_record()
    assert collect_cot_issues(clean, embodiment_cfg=fa_cfg) == []

    # Object ID hygiene (`remaining_*` allowed; opaque `obj_1`, structural `table`, transient `cup_in_hand` rejected)
    assert validate_object_id("remaining_toothbrushes") is None
    assert validate_object_id("obj_1") is not None
    assert validate_object_id("table") is not None
    assert validate_object_id("cup_in_hand") is not None

    # Inject comprehensive `ljx` violations and verify every issue code fires
    bad = json.loads(json.dumps(clean))
    bad["state_before"]["summary"] = (
        "cam_high shows at frame 60 the left arm will retry grasping at [12.0, 34.0, 56.0]."
    )
    bad["state_before"]["grippers"]["left"]["aperture_grade"] = (
        "slightly_open"  # wrong for 35.0 mm (`widely_open`)
    )
    bad["state_before"]["grippers"]["left"]["holding"] = None
    bad["state_before"]["objects"][0]["id"] = "obj_1"
    bad["state_before"]["objects"][0]["held_by"] = (
        "left"  # conflicts with holding=None!
    )
    bad["state_before"]["objects"][0]["supported_by"] = "new_drifted_counter"
    bad["action"]["name"] = "Try to grasp the red cup"
    bad["action"]["rationale"] = "Fabricated retrospective intent."
    bad["result"]["memory_update"]["text"] = "left gripper closed"

    issues = collect_cot_issues(
        bad,
        embodiment_cfg=fa_cfg,
        locked_supports={"table", "plastic_tray"},
        measured_kinematics={
            "grip_delta": [20.0, 0.0],
            "gripper_event_delta": 2.0,
            "z_delta_mm": 25.0,
        },
    )
    codes = {i.code for i in issues}
    for expected_code in (
        "future_frame_citation",
        "state_before_future_spoiler",
        "camera_narration",
        "raw_coordinate_array",
        "aperture_grade_mismatch",
        "opaque_or_transient_object_id",
        "gripper_object_holding_conflict",
        "support_alias_drift",
        "action_outcome_spoiler",
        "unexpected_rationale_field",
        "memory_copies_subjectless_gripper",
        "jaw_direction_conflict",
        "z_direction_conflict",
    ):
        assert expected_code in codes, (
            f"Missing expected ljx issue {expected_code} in {codes}"
        )

    # Uncalibrated embodiment (DROID) must reject millimeter claims and mismatched effector count
    uncal_bad = json.loads(json.dumps(clean))
    uncal_issues = collect_cot_issues(uncal_bad, embodiment_cfg=droid_cfg)
    uncal_codes = {i.code for i in uncal_issues}
    assert "effector_set_mismatch" in uncal_codes
    assert "uncalibrated_millimeter_claim" in uncal_codes

    # Atomic repair: fixes `aperture_grade_mismatch` deterministically, fixes `z_direction_conflict` deterministically, and rolls back if a rewriter introduces a new error!
    grade_only = json.loads(json.dumps(clean))
    grade_only["state_before"]["grippers"]["left"]["aperture_grade"] = "slightly_open"
    repaired, rem_issues, changed = atomic_repair_action_record(
        grade_only, embodiment_cfg=fa_cfg
    )
    assert changed is True and rem_issues == []
    assert (
        repaired["state_before"]["grippers"]["left"]["aperture_grade"] == "widely_open"
    )

    z_conflict_only = json.loads(json.dumps(clean))
    z_conflict_only["action"]["description"] = (
        "The left arm rises straight up while keeping the red cup clear."
    )
    z_rep, z_rem, z_changed = atomic_repair_action_record(
        z_conflict_only,
        embodiment_cfg=fa_cfg,
        measured_kinematics={"z_delta_mm": [-22.0, 0.0], "dominant_arm": "left"},
    )
    assert z_changed is True and z_rem == []
    assert "downward" in z_rep["action"]["description"]

    warn_rec = json.loads(json.dumps(clean))
    warn_rec["result"]["memory_update"]["text"] = "left gripper closed"

    def _bad_rewriter(cand: dict[str, Any], _iss: list[Any]) -> None:
        cand["action"]["description"] = "cam_high shows [1, 2, 3]"

    rolled_back, rb_issues, _ = atomic_repair_action_record(
        warn_rec, embodiment_cfg=fa_cfg, single_field_rewriter=_bad_rewriter
    )
    assert rolled_back["action"]["description"] == clean["action"]["description"]
    assert [i.code for i in rb_issues] == ["memory_copies_subjectless_gripper"]

    # Causal `prior_memory` compilation: excludes `uncertain` and future `confirmed_frame > start_frame`
    act0 = json.loads(json.dumps(clean))
    act1 = json.loads(json.dumps(clean))
    act1["action_index"] = 1
    act1["state_before"]["frame"] = (
        80  # < act0 confirmed_frame (82)! Must NOT receive act0 memory!
    )
    act1["action"]["start_frame"] = 80
    act1["result"]["action_end_frame"] = 110
    act1["result"]["confirmed_frame"] = 115
    act1["result"]["memory_update"] = {
        "memory_status": "uncertain",
        "text": "Slippage uncertain on tray.",
    }
    act2 = json.loads(json.dumps(clean))
    act2["action_index"] = 2
    act2["state_before"]["frame"] = (
        120  # >= 82 (gets act0), >= 115 (act1 excluded because uncertain!)
    )
    act2["action"]["start_frame"] = 120
    act2["result"]["action_end_frame"] = 150
    act2["result"]["confirmed_frame"] = 155
    compiled = compile_episode_cot([act2, act0, act1])
    assert compiled[1]["state_before"]["prior_memory"] == []
    assert len(compiled[2]["state_before"]["prior_memory"]) == 1
    assert compiled[2]["state_before"]["prior_memory"][0]["confirmed_frame"] == 82

    # CausalCotSynthesizer 2C: verifies Stage 1 ONLY sees frames <= start_frame (input-blind pre-state)
    # and Stage 2 sees frames <= visible_until_frame (never > visible_until_frame!)
    seen_requests: list[InvokeRequest] = []

    class _MockCotInvoker:
        mode = "single_call"
        backend = "mock_cot"

        def invoke(self, request: InvokeRequest) -> InvokeResult:
            seen_requests.append(request)
            if request.schema_name == "cot_stage1_pre_state":
                payload: dict[str, Any] = {
                    "state_before": {
                        "summary": "The blue marker lies flat on the table below the open gripper.",
                        "grippers": {
                            "arm": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                            }
                        },
                        "objects": [
                            {
                                "id": "blue_marker",
                                "state": "flat on table surface",
                                "held_by": None,
                                "supported_by": "table",
                                "contact_note": None,
                            }
                        ],
                        "relations": [
                            "The gripper fingers straddle the blue marker barrel."
                        ],
                    },
                    "object_inventory": {
                        "objects": ["blue_marker"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
            else:
                payload = {
                    "state_before": {
                        "summary": "Overwritten summary that MUST be ignored in 2C in favor of Stage-1 blind state.",
                        "grippers": {
                            "arm": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                            }
                        },
                        "objects": [
                            {
                                "id": "blue_marker",
                                "state": "flat on table surface",
                                "held_by": None,
                                "supported_by": "table",
                                "contact_note": None,
                            }
                        ],
                        "relations": [
                            "The gripper fingers straddle the blue marker barrel."
                        ],
                    },
                    "action": {
                        "name": "Grasp blue marker barrel",
                        "phase": "physical_interaction",
                        "description": "The arm lowers over the blue marker and closes the gripper fingers.",
                    },
                    "result": {
                        "summary": "The blue marker is held between the closed gripper fingers.",
                        "outcome": "succeeded",
                        "state_changes": [
                            "The gripper now holds the blue marker barrel."
                        ],
                        "transition_reasoning": "Closing the aligned fingers around the stationary barrel established opposing pad retention.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": "The gripper grasped the blue marker from the table.",
                        },
                    },
                    "object_inventory": {
                        "objects": ["blue_marker"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
            return InvokeResult(
                text=json.dumps(payload),
                data=payload,
                usage=TokenUsage(input_tokens=200, output_tokens=80, total_tokens=280),
                backend="mock_cot",
                mode="single_call",
            )

    synth = CausalCotSynthesizer(
        _MockCotInvoker(), embodiment_cfg=droid_cfg, strategy="2C"
    )
    cf_stub = CameraFrame(
        camera="exterior_1",
        image_base64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        mime_type="image/png",
    )
    syn_out = synth.synthesize_window_action(
        {
            "source": "droid_success",
            "episode_id": 7,
            "group": "droid:abc",
            "task": "Pick up the blue marker",
            "start_frame": 10,
            "action_end_frame": 25,
            "confirmed_frame": 28,
            "visible_until_frame": 28,
            "process_frames": [
                10,
                18,
                25,
                99,
            ],  # frame 99 > visible_until_frame MUST be filtered out!
            "causal_lookback_frames": [4],
            "grip_start": [0.95],
            "grip_end": [0.25],
            "grip_delta": [-0.70],
        },
        {
            4: [cf_stub],
            10: [cf_stub],
            18: [cf_stub],
            25: [cf_stub],
            28: [cf_stub],
            99: [cf_stub],
        },
    )
    assert syn_out["calls"] == 2
    assert syn_out["issues"] == []
    # Stage 1 MUST only receive frames 4 and 10 (<= start_frame=10)!
    assert len(seen_requests[0].frames) == 2
    assert "frame=18" not in seen_requests[0].messages[-1]["content"]
    assert "frame=25" not in seen_requests[0].messages[-1]["content"]
    # Stage 2 receives frames 4, 10, 18, 25, 28 (<= visible_until=28; 99 excluded!)
    assert len(seen_requests[1].frames) == 5
    assert "frame=99" not in seen_requests[1].messages[-1]["content"]
    # And `state_before.summary` MUST come from Stage-1 input-blind observation!
    assert (
        syn_out["record"]["state_before"]["summary"]
        == "The blue marker lies flat on the table below the open gripper."
    )

    # Non-destructive bridge test (`bridge_published_cot_jsonl`) + pipeline live-model check
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    fa_root = tmp_path / "lerobot/FineART"
    (fa_root / "meta/episodes").mkdir(parents=True)
    (fa_root / "meta/info.json").write_text(
        json.dumps(
            {
                "fps": 30,
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": {
                    v: {"dtype": "video"}
                    for v in (
                        "observation.images.cam_high",
                        "observation.images.cam_low",
                        "observation.images.cam_left_wrist",
                        "observation.images.cam_right_wrist",
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    ep_tbl_dict: dict[str, Any] = {"episode_index": [141], "length": [400]}
    for v in (
        "observation.images.cam_high",
        "observation.images.cam_low",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    ):
        ep_tbl_dict[f"videos/{v}/chunk_index"] = [0]
        ep_tbl_dict[f"videos/{v}/file_index"] = [2]
        ep_tbl_dict[f"videos/{v}/from_timestamp"] = [10.0]
        ep_tbl_dict[f"videos/{v}/to_timestamp"] = [23.333333]
    pq.write_table(pa.table(ep_tbl_dict), fa_root / "meta/episodes/file-000.parquet")

    pub_dir = tmp_path / "readonly_ljx_release"
    (pub_dir / "episodes/chunk-00000/ep00141").mkdir(parents=True)
    stripped_rec = json.loads(json.dumps(clean))
    stripped_rec["state_before"]["evidence"] = [
        {"frame": 30, "camera_ids": ["cam_high", "cam_low"]}
    ]
    stripped_rec["result"]["evidence"] = [
        {"frame": 82, "camera_ids": ["cam_high", "cam_low"]}
    ]
    pub_jsonl = pub_dir / "episodes/chunk-00000/ep00141/cot_actions.jsonl"
    pub_jsonl.write_text(json.dumps(stripped_rec) + "\n", encoding="utf-8")
    idx_jsonl = pub_dir / "index.jsonl"
    idx_jsonl.write_text(
        json.dumps(
            {
                "episode": 141,
                "task": "Place the red cup onto the tray",
                "actions": 1,
                "path": "episodes/chunk-00000/ep00141/cot_actions.jsonl",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    before_bytes = pub_jsonl.read_bytes()

    # Refuses writing inside read-only source directory
    with pytest.raises(ValueError, match="outside the read-only source"):
        bridge_published_cot_jsonl(pub_dir, pub_dir / "sub", fineart_root=fa_root)

    bridge_out = tmp_path / "cot_bridge_out"
    b_sum = bridge_published_cot_jsonl(pub_dir, bridge_out, fineart_root=fa_root)
    assert pub_jsonl.read_bytes() == before_bytes
    assert b_sum["review_ready_records"] == 1
    bridged_row = json.loads(
        (bridge_out / "review_ready.jsonl").read_text().splitlines()[0]
    )
    assert len(bridged_row["state_before"]["evidence"]) == 2
    assert bridged_row["state_before"]["evidence"][0]["pts_s"] == 11.0

    # Pipeline recipe requires `--allow-models` for `synthesize` while allowing `motion` & `bridge` without models
    with pytest.raises(ValueError, match="--allow-models"):
        list(
            pipeline._plan(
                {
                    "steps": [
                        {
                            "id": "syn",
                            "op": "synthesize",
                            "packets": "frames.jsonl",
                            "source": "fineart",
                            "model": "gemini 4 neon high",
                        }
                    ]
                },
                tmp_path / "p_out",
                False,
            )
        )
    steps_ok = list(
        pipeline._plan(
            {"steps": [{"id": "m", "op": "motion", "workers": 128}]},
            tmp_path / "p_out2",
            False,
        )
    )
    assert steps_ok[0][1] == "motion"


def test_slow_gripper_guard_intra_segment_extrema_passive_settle_hold_sampler_and_batch_synth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wmllm.dataset.cot.synthesis as cot_synth

    monkeypatch.setattr(cot_synth, "DEFAULT_GATE_MODE", "strict")
    fa_cfg = CFG["sources"]["fineart"]
    droid_cfg = CFG["sources"]["droid_success"]
    timing = CFG["timing"]
    fps = 30.0

    # 1) Calibrated FineART aperture boundaries (`2, 10, 28, 38 mm`)
    assert classify_fineart_aperture_grade(1.9) == "nearly_closed"
    assert classify_fineart_aperture_grade(2.0) == "slightly_open"
    assert classify_fineart_aperture_grade(10.0) == "partly_open"
    assert classify_fineart_aperture_grade(28.0) == "widely_open"
    assert classify_fineart_aperture_grade(38.0) == "nearly_fully_open"

    # 2) Slow continuous jaw squeeze (`EP40`-style: 17.14 mm -> 3.59 mm over 45 frames, ~0.30 mm/step < 0.5 mm/step)
    #    and `EP126`-style stillness [100..137] followed by slow release [137..180] (0.47 mm -> 4.52 mm):
    #    MUST NOT be swallowed into `other_ranges`!
    n = 240
    t = np.arange(n, dtype=np.float64) / fps
    st = np.zeros((n, 14), dtype=np.float64)
    st[:, 6] = 0.01714
    st[:, 13] = 0.00047
    # [0..35] genuine 1.17s prefix stillness
    # [35..80] slow left jaw squeeze 17.14 -> 3.59 mm while arm joints stay fixed
    st[35:81, 6] = np.linspace(0.01714, 0.00359, 46)
    st[81:, 6] = 0.00359
    # [80..137] genuine 1.90s stillness on both arms
    # [137..180] slow right jaw release 0.47 -> 4.52 mm while arm joints stay fixed
    st[137:181, 13] = np.linspace(0.00047, 0.00452, 44)
    st[181:, 13] = 0.00452
    # [180..239] genuine 1.97s terminal stillness

    slow_res = segment_episode_motion(
        "fineart", st, t, fps=fps, source_cfg=fa_cfg, timing_cfg=timing
    )
    idle_intervals = [
        (r["start_frame"], r["end_frame"]) for r in slow_res["other_ranges"]
    ]
    # Neither [35..80] nor [137..180] may be inside `other_ranges`!
    for lo, hi in idle_intervals:
        assert hi <= 37 or lo >= 79
        assert hi <= 140 or lo >= 179
    assert any(s["gripper_action"] == "close" for s in slow_res["segments"])
    assert any(s["gripper_action"] == "open" for s in slow_res["segments"])

    # 3) `EP132`-style intra-segment gripper excursion (`2.00 -> 1.25 -> 4.10 -> 2.13 mm` while arm moves):
    #    net delta is only +0.13 mm, but intra-segment range is 2.85 mm -> MUST label `transient_adjust`
    #    and include BOTH interior min & max frames in `process_frames`!
    n2 = 120
    t2 = np.arange(n2, dtype=np.float64) / fps
    st2 = np.zeros((n2, 14), dtype=np.float64)
    st2[:, 0] = np.linspace(0.0, 0.35, n2)
    st2[:, 6] = 0.0020
    st2[:40, 6] = np.linspace(0.0020, 0.00125, 40)  # min at frame 39
    st2[39:85, 6] = np.linspace(0.00125, 0.00410, 46)  # max at frame 84
    st2[84:, 6] = np.linspace(0.00410, 0.00213, n2 - 84)
    ex_res = segment_episode_motion(
        "fineart", st2, t2, fps=fps, source_cfg=fa_cfg, timing_cfg=timing
    )
    assert len(ex_res["segments"]) == 1
    seg0 = ex_res["segments"][0]
    assert seg0["gripper_action"] == "transient_adjust"
    assert 39 in seg0["process_frames"] and 84 in seg0["process_frames"]

    # 4) Cross-action passive visual settling (`EP74`/`EP99`-style) + stratified intentional hold sampler
    frames_visual = {
        100: np.full((32, 32, 3), 20, dtype=np.uint8),
        115: np.full((32, 32, 3), 60, dtype=np.uint8),  # object rolling
        130: np.full(
            (32, 32, 3), 95, dtype=np.uint8
        ),  # object still rolling across next action
        145: np.full((32, 32, 3), 95, dtype=np.uint8),  # settled 1
        160: np.full((32, 32, 3), 95, dtype=np.uint8),  # settled 2
    }
    conf_f, settled = detect_visual_passive_settle_frame(
        frames_visual, action_end_frame=100, max_frame=180, mad_threshold=1.5
    )
    assert settled is True and conf_f == 160

    holds = sample_stationary_hold_segments(
        {
            "source": "fineart",
            "episode_id": 40,
            "group": "fineart:40",
            "task": "Pick mug",
            "other_ranges": slow_res["other_ranges"],
        },
        slow_res["segments"],
        hold_ratio=0.5,
        seed=7,
    )
    assert holds and all(h["start_frame"] > 0 for h in holds)

    # 5) Static passive-arm `"left gripper remains open"` MUST NOT trigger false-positive `jaw_direction_conflict`
    rec_static = _valid_fineart_cot_record()
    rec_static["action"]["description"] = (
        "The left gripper remains open while the right arm reaches forward and partially closes around the red cup."
    )
    assert (
        collect_cot_issues(
            rec_static,
            embodiment_cfg=fa_cfg,
            measured_kinematics={
                "grip_delta": [0.0, -11.11],
                "gripper_event_delta": 2.0,
            },
        )
        == []
    )

    # 6) Missing `confirmed_frame` visual evidence when `conf_f != end_f` MUST raise rather than mislabel `end_f`
    class _SingleStubInvoker:
        mode = "single_call"
        backend = "stub"

        def invoke(self, _req: InvokeRequest) -> InvokeResult:
            payload = {
                "state_before": {
                    "summary": "The blue marker rests flat on the center table.",
                    "grippers": {
                        "arm": {
                            "opening_state": "open",
                            "holding": None,
                            "contact_state": "no_contact",
                        }
                    },
                    "objects": [
                        {
                            "id": "blue_marker",
                            "state": "resting flat on table",
                            "held_by": None,
                            "supported_by": "table",
                            "contact_note": None,
                        }
                    ],
                    "relations": ["The open gripper hovers above the blue marker."],
                },
                "action": {
                    "name": "Close gripper on blue marker",
                    "phase": "physical_interaction",
                    "description": "The single arm lowers and closes its fingers onto the blue marker.",
                },
                "result": {
                    "summary": "The blue marker sits securely between the closed fingers.",
                    "outcome": "succeeded",
                    "state_changes": ["The gripper holds the blue marker."],
                    "transition_reasoning": "Closing aligned fingers established stable opposing retention.",
                    "memory_update": {
                        "memory_status": "confirmed",
                        "text": "The arm grasped the blue marker.",
                    },
                },
                "object_inventory": {
                    "objects": ["blue_marker"],
                    "supports": ["table"],
                    "ignored_background": [],
                },
            }
            return InvokeResult(
                text=json.dumps(payload),
                data=payload,
                usage=TokenUsage(input_tokens=150, output_tokens=60, total_tokens=210),
                backend="stub",
                mode="single_call",
            )

    cf_img = CameraFrame(
        camera="ext",
        image_base64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        mime_type="image/png",
    )
    s_2a = CausalCotSynthesizer(
        _SingleStubInvoker(), embodiment_cfg=droid_cfg, strategy="2A"
    )
    with pytest.raises(
        ValueError, match="confirmed_frame=30 differs from action_end_frame=25"
    ):
        s_2a.synthesize_window_action(
            {
                "source": "droid_success",
                "episode_id": 1,
                "group": "droid:1",
                "task": "Pick blue marker",
                "start_frame": 10,
                "action_end_frame": 25,
                "confirmed_frame": 30,
                "process_frames": [10, 18, 25],
            },
            {10: [cf_img], 18: [cf_img], 25: [cf_img]},  # frame 30 missing!
        )

    # 7) End-to-end `run_batch_cot_synthesis` over local image packets + token budget ceiling
    img_dir = tmp_path / "local_imgs"
    img_dir.mkdir()
    for f_no in (10, 18, 25):
        (img_dir / f"f{f_no}.jpg").write_bytes(_jpeg_bytes(140))
    pkt_file = tmp_path / "packets.jsonl"
    pkt_rows = [
        {
            "source": "droid_success",
            "episode_id": 1,
            "group": "droid:1",
            "action_index": idx,
            "task": "Pick blue marker",
            "start_frame": 10,
            "action_end_frame": 25,
            "confirmed_frame": 25,
            "process_frames": [10, 18, 25],
            "grip_start": [0.9],
            "grip_end": [0.2],
            "grip_delta": [-0.7],
            "images_by_step": {
                "10": {"ext": "local_imgs/f10.jpg"},
                "18": {"ext": "local_imgs/f18.jpg"},
                "25": {"ext": "local_imgs/f25.jpg"},
            },
        }
        for idx in range(2)
    ]
    pkt_file.write_text(
        "\n".join(json.dumps(r) for r in pkt_rows) + "\n", encoding="utf-8"
    )
    batch_out = tmp_path / "synth_out"
    b_summary = run_batch_cot_synthesis(
        pkt_file,
        batch_out,
        source="droid_success",
        synthesizer=s_2a,
        embodiment_cfg=droid_cfg,
        data_dir=tmp_path,
        limit=2,
        max_total_tokens=320,  # Packet 0 consumes 210, leaving 110 < pre-call floor for packet 1!
    )
    assert b_summary["records_synthesized"] == 1
    assert b_summary["total_tokens"] == 210
    assert b_summary["budget_overrun_tokens"] == 0
    assert b_summary["budget_stopped"] is True
    assert (batch_out / "cot_actions.jsonl").is_file()
    assert (batch_out / "SHA256SUMS").is_file()


def test_stage4_pure_memory_counterexamples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-`tmp_path` in-memory regression suite runnable even inside a strictly read-only sandbox."""
    import wmllm.dataset.cot.synthesis as cot_synth

    monkeypatch.setattr(cot_synth, "DEFAULT_GATE_MODE", "strict")
    from wmllm.agent.backends import (
        InvokeResult,
        TokenUsage,
        create_invoker,
    )
    from wmllm.api.types import CameraFrame
    from wmllm.dataset.cot import pipeline as cot_pipeline
    from wmllm.dataset.cot.motion import (
        _segment_hy_episode_batch_worker,
        detect_visual_passive_settle_frame,
        sample_stationary_hold_segments,
        segment_episode_motion,
    )
    from wmllm.dataset.cot.synthesis import (
        DEFAULT_SYNTHESIS_MODEL,
        BudgetExceededError,
        MissingVisualEvidenceError,
        TokenBudgetTracker,
    )

    fa_cfg = CFG["sources"]["fineart"]
    bridge_cfg = CFG["sources"]["bridge"]
    hy_cfg = CFG["sources"]["hy_umi"]
    timing = CFG["timing"]

    # P0-1(a): 3.0 mm continuous slow jaw drift over 300 frames must NOT merge into stationary_idle
    st_drift = np.zeros((301, 14), dtype=np.float64)
    st_drift[:, 6] = np.linspace(0.010, 0.013, 301)
    drift_res = segment_episode_motion(
        "fineart",
        st_drift,
        np.arange(301, dtype=np.float64) / 30.0,
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing,
    )
    assert len(drift_res["segments"]) >= 1
    assert drift_res["other_ranges"] == []

    # P0-1(b): Bridge pure slow wrist rotation (0.30 rad yaw over 50 frames at 5 Hz) must be preserved as active
    st_rot = np.zeros((51, 7), dtype=np.float64)
    st_rot[:, 5] = np.linspace(0.0, 0.30, 51)
    rot_res = segment_episode_motion(
        "bridge",
        st_rot,
        np.arange(51, dtype=np.float64) / 5.0,
        fps=5.0,
        source_cfg=bridge_cfg,
        timing_cfg=timing,
    )
    assert len(rot_res["segments"]) >= 1
    assert rot_res["other_ranges"] == []

    # P1-1 & P1-3: Fast close followed by immediate reopen causally flags the reopen segment (`reversal_or_retry`, `risk_tier == "high"`)
    # without mutating the preceding close segment (`posthoc_reopen_pairs` stays strictly in `stats`);
    # default `allow_idle_passive_settle=False` keeps `settle_check_until_frame == action_end_frame` everywhere,
    # while explicit `allow_idle_passive_settle=True` extends `settle_check_until_frame` across `stationary_idle` ONLY on passive-release segments.
    st_retry = np.zeros((91, 14), dtype=np.float64)
    st_retry[:20, 6] = np.linspace(0.030, 0.005, 20)
    st_retry[20:45, 6] = np.linspace(0.005, 0.032, 25)
    st_retry[45:, 6] = 0.032
    retry_res = segment_episode_motion(
        "fineart",
        st_retry,
        np.arange(91, dtype=np.float64) / 30.0,
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing,
    )
    assert retry_res["stats"]["posthoc_reopen_pairs"]
    assert all(
        s.get("attempt_flag") != "possible_failed_grasp_before_reopen"
        for s in retry_res["segments"]
    )
    flagged_reopen = [
        s for s in retry_res["segments"] if s.get("attempt_flag") == "reversal_or_retry"
    ]
    assert flagged_reopen, f"Expected causal reopen flag in {retry_res['segments']}"
    for s_re in flagged_reopen:
        assert s_re["risk_tier"] == "high"
    for s_any in retry_res["segments"]:
        assert s_any["confirmed_frame"] == s_any["action_end_frame"]
        assert s_any["settle_check_until_frame"] == s_any["action_end_frame"]

    timing_optin_idle = {**timing, "allow_idle_passive_settle": True}
    retry_optin = segment_episode_motion(
        "fineart",
        st_retry,
        np.arange(91, dtype=np.float64) / 30.0,
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_optin_idle,
    )
    assert (
        retry_optin["segments"][0]["settle_check_until_frame"]
        == retry_optin["segments"][0]["action_end_frame"]
    )
    assert (
        retry_optin["segments"][-1]["settle_check_until_frame"]
        > retry_optin["segments"][-1]["action_end_frame"]
    )

    st_retry_idle = np.zeros((110, 14), dtype=np.float64)
    st_retry_idle[:20, 6] = np.linspace(0.030, 0.005, 20)
    st_retry_idle[20:54, 6] = 0.005  # >1.0s stationary idle before reopen within 2.5s
    st_retry_idle[54:80, 6] = np.linspace(0.005, 0.032, 26)
    st_retry_idle[80:, 6] = 0.032
    retry_idle_res = segment_episode_motion(
        "fineart",
        st_retry_idle,
        np.arange(110, dtype=np.float64) / 30.0,
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_optin_idle,
    )
    assert retry_idle_res["stats"]["posthoc_reopen_pairs"]
    assert retry_idle_res["segments"][-1].get("attempt_flag") == "reversal_or_retry"
    assert (
        retry_idle_res["segments"][0]["settle_check_until_frame"]
        == retry_idle_res["segments"][0]["action_end_frame"]
    )
    assert (
        retry_idle_res["segments"][-1]["settle_check_until_frame"]
        > retry_idle_res["segments"][-1]["action_end_frame"]
    )

    # P0-2: `detect_visual_passive_settle_frame` empty frames & delayed motion `[0, 0, 100, 200]` counterexamples
    assert detect_visual_passive_settle_frame(
        {}, action_end_frame=10, max_frame=20
    ) == (10, False)
    delayed_frames = {
        10: np.full((16, 16, 3), 0, dtype=np.uint8),
        11: np.full((16, 16, 3), 0, dtype=np.uint8),
        12: np.full((16, 16, 3), 100, dtype=np.uint8),
        13: np.full((16, 16, 3), 200, dtype=np.uint8),
    }
    assert detect_visual_passive_settle_frame(
        delayed_frames, action_end_frame=10, max_frame=13, quiet_consecutive=2
    ) == (13, False)

    # P0-3(a): HY-UMI multi-task trajectory must NOT leak future task at frame 260 into early segments
    hy_states = np.zeros((320, 16), dtype=np.float64)
    hy_states[:, 6] = 1.0  # valid unit quaternion w=1 for left
    hy_states[:, 14] = 1.0  # valid unit quaternion w=1 for right
    hy_states[:100, 0] = np.linspace(0.0, 0.15, 100)
    hy_states[100:260, 0] = 0.15
    hy_states[260:, 0] = np.linspace(0.15, 0.30, 60)
    hy_tasks = np.array([835] * 260 + [837] * 60, dtype=np.int64)
    hy_out = _segment_hy_episode_batch_worker(
        {
            "source_id": "hy_umi",
            "table": "table_000",
            "batch_index": 0,
            "fps": 30.0,
            "task_lookup": {
                835: "把钥匙挂到收纳架上",
                837: "把钱包放到收纳架上",
            },
            "source_cfg": hy_cfg,
            "episodes": [
                {
                    "episode_id": 80,
                    "expected_length": 320,
                    "runs": [
                        {
                            "fragment_id": 0,
                            "phys_row_start": 0,
                            "phys_row_end": 319,
                            "frames": np.arange(320, dtype=np.int64),
                            "timestamps": np.arange(320, dtype=np.float64) / 30.0,
                            "tasks": hy_tasks,
                            "states": hy_states,
                        }
                    ],
                }
            ],
        },
        timing,
    )
    early_segs = [s for s in hy_out["segments"] if s["start_frame"] < 260]
    later_segs = [s for s in hy_out["segments"] if s["start_frame"] >= 260]
    assert early_segs and later_segs
    for es in early_segs:
        assert es["task"] == "把钥匙挂到收纳架上"
        assert "钱包" not in es["task"]
    assert later_segs[-1]["task"] == "把钱包放到收纳架上"

    # P0-3(b) & P0-4 & P0-5: `window_handoff` time gate, missing start frame gate, and `max_total_tokens=1` pre-call gate
    stage1_prompts: list[str] = []

    class _Mem2CInvoker:
        backend = "stub"
        mode = "single_call"

        def invoke(self, request: Any) -> InvokeResult:
            u_txt = str(request.messages[-1]["content"])
            if request.schema_name == "cot_stage1_pre_state":
                stage1_prompts.append(u_txt)
                data = {
                    "state_before": {
                        "summary": "Can rests upright on the tabletop.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 30.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 30.0,
                                "aperture_grade": "widely_open",
                            },
                        },
                        "objects": [
                            {
                                "id": "metal_can",
                                "state": "upright on table",
                                "held_by": None,
                                "supported_by": "table",
                                "contact_note": None,
                            }
                        ],
                        "relations": ["metal_can rests on table"],
                    },
                    "object_inventory": {
                        "objects": ["metal_can"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
            else:
                data = {
                    "state_before": {
                        "summary": "Can rests upright on the tabletop.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 30.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 30.0,
                                "aperture_grade": "widely_open",
                            },
                        },
                        "objects": [],
                        "relations": [],
                    },
                    "action": {
                        "name": "Reach toward metal can",
                        "phase": "goal_directed_transition",
                        "description": "The right arm moves forward toward the metal can while keeping jaws open.",
                    },
                    "result": {
                        "summary": "The right gripper stops beside the metal can.",
                        "outcome": "succeeded",
                        "state_changes": ["right gripper positioned near metal_can"],
                        "transition_reasoning": "Forward wrist translation brings the open jaws next to the can without contact.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": "Right gripper positioned beside metal_can on table.",
                        },
                    },
                    "object_inventory": {
                        "objects": ["metal_can"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
            return InvokeResult(
                text=json.dumps(data),
                data=data,
                reasoning="",
                usage=TokenUsage(input_tokens=150, output_tokens=60, total_tokens=210),
                latency_s=0.01,
                attempts=1,
                backend="stub",
                mode="single_call",
            )

    cf = CameraFrame(
        camera="observation.images.cam_high",
        image_base64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7Z0eQAAAAASUVORK5CYII=",
        mime_type="image/png",
    )
    synth_2c = CausalCotSynthesizer(
        _Mem2CInvoker(), embodiment_cfg=fa_cfg, strategy="2C"
    )
    base_pkt = {
        "source": "fineart",
        "episode_id": 142,
        "group": "fineart:142",
        "task": "Pick candle holder",
        "start_frame": 30,
        "action_end_frame": 60,
        "confirmed_frame": 60,
        "process_frames": [30, 45, 60],
        "grip_start": [30.0, 30.0],
        "grip_end": [30.0, 30.0],
        "grip_delta": [0.0, 0.0],
        "eef_start_mm": [[100.0, 200.0, 150.0], [120.0, -180.0, 160.0]],
        "eef_end_mm": [[100.0, 200.0, 150.0], [150.0, -160.0, 158.0]],
    }
    # Missing start_frame visual evidence raises BEFORE calling LLM
    with pytest.raises(MissingVisualEvidenceError):
        synth_2c.synthesize_window_action(base_pkt, {45: [cf], 60: [cf]})

    # `max_total_tokens=1` blocks Stage 1 BEFORE sending any call
    tiny_tracker = TokenBudgetTracker(1)
    with pytest.raises(BudgetExceededError):
        synth_2c.synthesize_window_action(
            base_pkt,
            {30: [cf], 45: [cf], 60: [cf]},
            budget_tracker=tiny_tracker,
        )
    assert tiny_tracker.calls == 0

    # Future `window_handoff` (`confirmed_frame=999`) is stripped from Stage 1
    out_2c = synth_2c.synthesize_window_action(
        base_pkt,
        {30: [cf], 45: [cf], 60: [cf]},
        window_handoff={"confirmed_frame": 999, "window_summary": "FUTURE99"},
    )
    assert stage1_prompts and "FUTURE99" not in stage1_prompts[-1]
    assert out_2c["record"]["source"]["dataset_id"] == "FineART"
    assert out_2c["record"]["state_before"]["grippers"]["left"]["position_mm"] == [
        100.0,
        200.0,
        150.0,
    ]

    # P0-3(c): Nested `objects[0].state` and `relations` future frame / spoiler detection
    spoiler_rec = copy.deepcopy(out_2c["record"])
    spoiler_rec["state_before"]["objects"][0]["state"] = "Will be dropped in frame 187"
    spoiler_rec["state_before"]["relations"] = ["On the tray in frame 187"]
    sp_issues = collect_cot_issues(spoiler_rec, embodiment_cfg=fa_cfg)
    sp_codes = {i.code for i in sp_issues}
    assert "future_frame_citation" in sp_codes
    assert "state_before_future_spoiler" in sp_codes

    # P0-6(a): Spatial adjective "lower shelf" must NOT trigger false Z conflict or mangled rewrite
    shelf_rec = copy.deepcopy(out_2c["record"])
    shelf_rec["action"]["description"] = (
        "The left arm approaches the lower shelf and closes its jaws."
    )
    rep_shelf, shelf_issues, shelf_mod = atomic_repair_action_record(
        shelf_rec,
        embodiment_cfg=fa_cfg,
        measured_kinematics={
            "z_delta_mm": [8.0, 0.0],
            "z_max_rise_mm": [8.0, 0.0],
            "z_max_drop_mm": [0.0, 0.0],
            "dominant_arm": "left",
        },
    )
    assert shelf_issues == []
    assert shelf_mod is False
    assert (
        rep_shelf["action"]["description"]
        == "The left arm approaches the lower shelf and closes its jaws."
    )

    # P0-6(b): Historical EP142 `initial-check0` Z-direction errors (`A14`, `A18`, `A22`, `A25`) + ground-truth aperture mismatch
    ep142_cases = [
        (
            "Moves farther away and left while descending, then turns slightly toward the front and continues left and down. After a small rightward correction, lowers farther with a slight shift away and left, easing upward a little at the end. The jaws remain nearly closed.",
            {
                "z_delta_mm": [0.0, -43.1],
                "z_max_rise_mm": [0.0, 2.1],
                "z_max_drop_mm": [0.0, 45.2],
                "dominant_arm": "right",
            },
        ),
        (
            "The hand moves nearer and right while descending and closing from nearly fully open through widely open to partly open. It rises slightly during the rightward adjustment, then lowers farther with little additional aperture change.",
            {
                "z_delta_mm": [-33.43, 0.0],
                "z_max_rise_mm": [4.97, 0.0],
                "z_max_drop_mm": [33.43, 0.0],
                "dominant_arm": "left",
            },
        ),
        (
            "Dips slightly farther and right, then rises farther and right while gradually opening from nearly closed to slightly open. Finishes with a steeper upward withdrawal.",
            {
                "z_delta_mm": [34.0, 0.0],
                "z_max_rise_mm": [36.5, 0.0],
                "z_max_drop_mm": [2.5, 0.0],
                "dominant_arm": "left",
            },
        ),
        (
            "Hover with unchanged aperture through most of the lift, then move slightly left and downward.",
            {
                "z_delta_mm": [0.0, -23.0],
                "z_max_rise_mm": [0.0, 0.5],
                "z_max_drop_mm": [0.0, 23.5],
                "dominant_arm": "right",
            },
        ),
    ]
    for sentence, kin_m in ep142_cases:
        z_rec = copy.deepcopy(out_2c["record"])
        z_rec["action"]["description"] = sentence
        raw_z_issues = collect_cot_issues(
            z_rec, embodiment_cfg=fa_cfg, measured_kinematics=kin_m
        )
        assert any(i.code == "z_direction_conflict" for i in raw_z_issues), sentence
        rep_z, post_z_issues, z_was_rep = atomic_repair_action_record(
            z_rec, embodiment_cfg=fa_cfg, measured_kinematics=kin_m
        )
        assert z_was_rep is True
        assert post_z_issues == []
        assert "the adjusts" not in rep_z["action"]["description"]

    # Measured `grip_start = [1.1, 30.0]` vs hallucinated `35.0 mm / widely_open`
    ap_rec = copy.deepcopy(out_2c["record"])
    ap_rec["state_before"]["grippers"]["left"]["carriage_mm"] = 35.0
    ap_rec["state_before"]["grippers"]["left"]["aperture_grade"] = "widely_open"
    ap_issues = collect_cot_issues(
        ap_rec,
        embodiment_cfg=fa_cfg,
        measured_kinematics={"grip_start": [1.1, 30.0]},
    )
    assert any(i.code == "measured_aperture_mismatch" for i in ap_issues)
    rep_ap, post_ap_issues, ap_mod = atomic_repair_action_record(
        ap_rec,
        embodiment_cfg=fa_cfg,
        measured_kinematics={"grip_start": [1.1, 30.0]},
    )
    assert ap_mod is True
    assert post_ap_issues == []
    assert rep_ap["state_before"]["grippers"]["left"]["carriage_mm"] == 1.1
    assert (
        rep_ap["state_before"]["grippers"]["left"]["aperture_grade"] == "nearly_closed"
    )

    # P1-6, P1-8, P1-10
    assert cot_pipeline._reference(
        "@move/fineart/frames.jsonl", {"move": Path("/opt/out_move")}
    ).endswith("out_move/fineart/frames.jsonl")
    with pytest.raises(ValueError):
        cot_pipeline._reference(
            "@move/../escape.jsonl", {"move": Path("/opt/out_move")}
        )

    strat_holds = sample_stationary_hold_segments(
        {
            "source": "fineart",
            "episode_id": 1,
            "group": "fineart:1",
            "task": "Sort cups",
            "other_ranges": [
                {
                    "start_frame": 20,
                    "end_frame": 60,
                    "duration_s": 1.33,
                    "kind": "stationary_idle",
                },
                {
                    "start_frame": 100,
                    "end_frame": 140,
                    "duration_s": 1.33,
                    "kind": "stationary_idle",
                },
            ],
        },
        [
            {
                "start_frame": 1,
                "action_end_frame": 20,
                "gripper_action": "open",
                "dominant_arm": "right",
                "stationary_partner_present": True,
            },
            *[
                {
                    "start_frame": 60 + k * 2,
                    "action_end_frame": 62 + k * 2,
                    "gripper_action": "hold",
                    "dominant_arm": "left",
                    "stationary_partner_present": False,
                }
                for k in range(20)
            ],
        ],
        hold_ratio=0.15,
    )
    hold_kinds = {h["hold_kind"] for h in strat_holds}
    assert len(hold_kinds) == 3

    inv_short = create_invoker("auto", default_model=DEFAULT_SYNTHESIS_MODEL)
    try:
        assert inv_short.mode == "auto"
    finally:
        close_fn = getattr(inv_short, "close", None)
        if callable(close_fn):
            close_fn()

    # =========================================================================
    # Round-2 Stage-4 Pure-Memory Counterexamples (Zero `tmp_path` Required)
    # =========================================================================
    from unittest.mock import patch

    from wmllm.agent.backends.invoke import AutoEscalatingInvoker
    from wmllm.dataset.cot import bridge as cot_bridge
    from wmllm.dataset.cot import synthesis as cot_synth

    # R2 P0-1(c): Bridge out-and-back rotation `[0, +0.09, 0, -0.09, 0]` (`0.18 rad > 0.12 rad` threshold)
    st_rot_roundtrip = np.zeros((41, 7), dtype=np.float64)
    st_rot_roundtrip[:, 5] = np.interp(
        np.arange(41), [0, 10, 20, 30, 40], [0.0, 0.09, 0.0, -0.09, 0.0]
    )
    rot_rt_res = segment_episode_motion(
        "bridge",
        st_rot_roundtrip,
        np.arange(41, dtype=np.float64) / 5.0,
        fps=5.0,
        source_cfg=bridge_cfg,
        timing_cfg=timing,
    )
    assert len(rot_rt_res["segments"]) >= 1
    assert rot_rt_res["other_ranges"] == []

    # R2 P0-1(d): 2D multi-axis position excursion where axis extrema `(±2.45, 0)` & `(0, ±2.45)` stay <= 4.90 mm
    # from all points, while diagonal points `(+2.0, +2.0)` & `(-2.0, -2.0)` are `5.657 mm > 5.0 mm` apart!
    waypoints_mm = np.array(
        [
            [0.0, 0.0],
            [2.45, 0.0],
            [2.0, 2.0],
            [0.0, 2.45],
            [-2.45, 0.0],
            [-2.0, -2.0],
            [0.0, -2.45],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    wp_t = np.linspace(0, 70, len(waypoints_mm))
    grid_t = np.arange(71, dtype=np.float64)
    st_2d_circle = np.zeros((71, 7), dtype=np.float64)
    st_2d_circle[:, 0] = np.interp(grid_t, wp_t, waypoints_mm[:, 0]) / 1000.0
    st_2d_circle[:, 1] = np.interp(grid_t, wp_t, waypoints_mm[:, 1]) / 1000.0
    circle_res = segment_episode_motion(
        "bridge",
        st_2d_circle,
        grid_t / 5.0,
        fps=5.0,
        source_cfg=bridge_cfg,
        timing_cfg=timing,
    )
    assert len(circle_res["segments"]) >= 1
    assert circle_res["other_ranges"] == []

    # R2 P0-2: Non-retroactive causal settle frame: changing pixel at frame 78 MUST NEVER alter `prior_memory` at frame 60!
    f_same = np.full((16, 16, 3), 80, dtype=np.uint8)
    f_diff = np.full((16, 16, 3), 180, dtype=np.uint8)
    conf_quiet, settled_quiet = detect_visual_passive_settle_frame(
        {60: f_same, 69: f_same, 78: f_same},
        action_end_frame=60,
        max_frame=78,
        quiet_consecutive=2,
    )
    conf_late_move, settled_late_move = detect_visual_passive_settle_frame(
        {60: f_same, 69: f_same, 78: f_diff},
        action_end_frame=60,
        max_frame=78,
        quiet_consecutive=2,
    )
    # Evidence completion requires observing frames 60->69 AND 69->78, so `confirmed_frame` is 78 (NEVER 60!)
    assert (conf_quiet, settled_quiet) == (78, True)
    assert (conf_late_move, settled_late_move) == (78, False)
    act_a0_quiet = copy.deepcopy(out_2c["record"])
    act_a0_quiet["action_index"] = 0
    act_a0_quiet["state_before"]["frame"] = 30
    act_a0_quiet["action"]["start_frame"] = 30
    act_a0_quiet["result"]["action_end_frame"] = 60
    act_a0_quiet["result"]["confirmed_frame"] = conf_quiet
    act_a0_move = copy.deepcopy(act_a0_quiet)
    act_a0_move["result"]["confirmed_frame"] = conf_late_move
    act_a0_move["result"]["memory_update"]["memory_status"] = "uncertain"
    act_a1_at_60 = copy.deepcopy(out_2c["record"])
    act_a1_at_60["action_index"] = 1
    act_a1_at_60["state_before"]["frame"] = 60
    act_a1_at_60["action"]["start_frame"] = 60
    act_a1_at_60["result"]["action_end_frame"] = 75
    act_a1_at_60["result"]["confirmed_frame"] = 75
    comp_quiet = compile_episode_cot([act_a0_quiet, act_a1_at_60])
    comp_move = compile_episode_cot([act_a0_move, act_a1_at_60])
    assert comp_quiet[1]["state_before"]["prior_memory"] == []
    assert comp_move[1]["state_before"]["prior_memory"] == []

    # R2 P0-3 ②/③: Per-hop `2C` `harness` & `auto->harness` workdir ceiling (`<= 30` on Stage 1, `<= 60` on Stage 2) + `_workdir` restoration,
    # AND `2C + HTTP Auto` Stage-1 escalation `<image>` placeholder integrity!
    recorded_hop_ceilings: list[int] = []
    observed_hop_workdirs: list[Path | None] = []

    class _FakeTempDir:
        def __init__(self, ceiling: int) -> None:
            self.name = f"/virtual-causal-workdir/le_{ceiling}"

        def cleanup(self) -> None:
            return None

    def _fake_prepare_workdir(_fbs: Any, *, visible_until_frame: int) -> Any:
        recorded_hop_ceilings.append(int(visible_until_frame))
        return _FakeTempDir(int(visible_until_frame))

    class _HarnessStub(_Mem2CInvoker):
        mode = "harness"

        def __init__(self) -> None:
            self._workdir: Path | None = None

        def invoke(self, request: Any) -> InvokeResult:
            observed_hop_workdirs.append(self._workdir)
            return super().invoke(request)

    harness_stub = _HarnessStub()
    with patch.object(
        cot_synth, "prepare_isolated_harness_workdir", side_effect=_fake_prepare_workdir
    ):
        synth_2c_harness = CausalCotSynthesizer(
            harness_stub, embodiment_cfg=fa_cfg, strategy="2C"
        )
        synth_2c_harness.synthesize_window_action(
            base_pkt,
            {30: [cf], 35: [cf], 40: [cf], 45: [cf], 50: [cf], 55: [cf], 60: [cf]},
        )
    assert recorded_hop_ceilings == [30, 60]
    assert [p.name if p else "" for p in observed_hop_workdirs] == ["le_30", "le_60"]
    assert harness_stub._workdir is None

    # `2C + Auto -> Harness` must also isolate Stage 1 to `<= 30`, Stage 2 to `<= 60`, and restore `escalation._workdir` to `None`!
    recorded_hop_ceilings.clear()
    observed_hop_workdirs.clear()

    class _AmbiguousPrimaryStub(_Mem2CInvoker):
        mode = "single_call"

        def invoke(self, request: Any) -> InvokeResult:
            u_txt = str(request.messages[1]["content"])
            assert u_txt.count("<image>") == len(request.frames)
            if request.schema_name.endswith("_auto_probe"):
                base_res = super().invoke(
                    InvokeRequest(
                        messages=request.messages[:2],
                        frames=request.frames,
                        schema=None,
                        schema_name=(
                            "cot_stage1_pre_state"
                            if "cot_stage1_pre_state" in request.schema_name
                            else "action_cot_v1_3"
                        ),
                    )
                )
                wrapped = {
                    "answer": base_res.data,
                    "probe": {
                        "needs_exploration": True,
                        "ambiguity_reason": "wrist_occlusion",
                    },
                }
                return InvokeResult(
                    text=json.dumps(wrapped),
                    data=wrapped,
                    usage=TokenUsage(
                        input_tokens=100, output_tokens=40, total_tokens=140
                    ),
                    backend="stub_primary",
                    mode="single_call",
                )
            return super().invoke(request)

    esc_harness_leg = _HarnessStub()
    auto_to_harness = AutoEscalatingInvoker(
        _AmbiguousPrimaryStub(), escalation=esc_harness_leg
    )
    with patch.object(
        cot_synth, "prepare_isolated_harness_workdir", side_effect=_fake_prepare_workdir
    ):
        synth_auto_h = CausalCotSynthesizer(
            auto_to_harness, embodiment_cfg=fa_cfg, strategy="2C"
        )
        res_auto_h = synth_auto_h.synthesize_window_action(
            base_pkt,
            {30: [cf], 35: [cf], 40: [cf], 45: [cf], 50: [cf], 55: [cf], 60: [cf]},
        )
    assert res_auto_h["escalated"] is True
    assert recorded_hop_ceilings == [30, 60]
    assert [p.name if p else "" for p in observed_hop_workdirs] == ["le_30", "le_60"]
    assert esc_harness_leg._workdir is None

    # `2C + HTTP Auto` (`escalation=None`, dense `escalate_request_fn`): Stage-1 escalation MUST have matching `<image>` count and ONLY frames `<= 30`!
    http_escalated_frame_counts: list[int] = []

    class _HttpAutoPrimaryStub(_AmbiguousPrimaryStub):
        def invoke(self, request: Any) -> InvokeResult:
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in request.messages
                if m.get("role") == "user"
            )
            assert u_txt.count("<image>") == len(request.frames)
            if request.schema_name.startswith("cot_stage1_pre_state"):
                assert "frame=35" not in u_txt and "frame=60" not in u_txt
            if not request.schema_name.endswith("_auto_probe"):
                http_escalated_frame_counts.append(len(request.frames))
            return super().invoke(request)

    http_auto_inv = AutoEscalatingInvoker(_HttpAutoPrimaryStub(), escalation=None)
    synth_http_auto = CausalCotSynthesizer(
        http_auto_inv, embodiment_cfg=fa_cfg, strategy="2C"
    )
    res_http_auto = synth_http_auto.synthesize_window_action(
        {**base_pkt, "causal_lookback_frames": [24]},
        {
            24: [cf],
            30: [cf],
            35: [cf],
            40: [cf],
            45: [cf],
            50: [cf],
            55: [cf],
            60: [cf],
        },
    )
    assert res_http_auto["escalated"] is True
    # Stage-1 dense escalation receives ONLY frames 24 & 30 (2 frames <= 30); Stage-2 receives all 8 frames (<= 60)!
    assert http_escalated_frame_counts == [2, 8]
    assert http_auto_inv.escalate_request_fn is None

    # R2 P0-3 ④: Conflicting `window_handoff` timestamps (`handoff_frame=20` + `confirmed_frame=999`) MUST be blocked!
    stage1_prompts.clear()
    synth_2c.synthesize_window_action(
        base_pkt,
        {30: [cf], 45: [cf], 60: [cf]},
        window_handoff={
            "handoff_frame": 20,
            "confirmed_frame": 999,
            "window_summary": "CONFLICT_FUTURE99",
        },
    )
    assert stage1_prompts and "CONFLICT_FUTURE99" not in stage1_prompts[-1]

    # R2 P0-3 ⑤: Legacy `state_before.grippers.left.description` & `state_before.prior_memory[0].text` future frame check
    legacy_grip_rec = copy.deepcopy(out_2c["record"])
    legacy_grip_rec["state_before"]["grippers"]["left"]["description"] = (
        "Will be dropped in frame 187"
    )
    legacy_grip_rec["state_before"]["prior_memory"] = [
        {
            "action_index": 0,
            "confirmed_frame": 20,
            "memory_status": "confirmed",
            "text": "Cup was seen falling at frame 187.",
        }
    ]
    lg_issues = collect_cot_issues(legacy_grip_rec, embodiment_cfg=fa_cfg)
    lg_fields = {(i.code, i.field) for i in lg_issues}
    assert (
        "future_frame_citation",
        "state_before.grippers.left.description",
    ) in lg_fields
    assert (
        "future_frame_citation",
        "state_before.prior_memory[0].text",
    ) in lg_fields
    assert any(i.code == "state_before_future_spoiler" for i in lg_issues)

    # R2 P0-4 A & B: Spoofed `evidence_before` PTS (`frame 85` PTS on `frame 74`) or `absent.mp4` rejected before 0 calls;
    # missing deferred `confirmed_frame=62` raises `MissingVisualEvidenceError` (subclass of `ValueError`)!
    spoof_calls = 0

    class _CountingStub(_Mem2CInvoker):
        def invoke(self, request: Any) -> InvokeResult:
            nonlocal spoof_calls
            spoof_calls += 1
            return super().invoke(request)

    synth_spoof = CausalCotSynthesizer(
        _CountingStub(), embodiment_cfg=fa_cfg, strategy="2C"
    )
    with pytest.raises(MissingVisualEvidenceError, match="pts_s"):
        synth_spoof.synthesize_window_action(
            {
                **base_pkt,
                "start_frame": 74,
                "action_end_frame": 85,
                "confirmed_frame": 85,
                "evidence_before": [
                    {
                        "frame": 74,
                        "camera": "observation.images.cam_high",
                        "video": "videos/observation.images.cam_high/chunk-000/file-010.mp4",
                        "pts_s": 2.833333,
                    }
                ],
            },
            {74: [cf], 85: [cf]},
            decoded_before_locators=[
                {
                    "frame": 74,
                    "camera": "observation.images.cam_high",
                    "video": "videos/observation.images.cam_high/chunk-000/file-010.mp4",
                    "pts_s": 2.466667,
                }
            ],
            decoded_after_locators=[
                {
                    "frame": 85,
                    "camera": "observation.images.cam_high",
                    "video": "videos/observation.images.cam_high/chunk-000/file-010.mp4",
                    "pts_s": 2.833333,
                }
            ],
        )
    with pytest.raises(MissingVisualEvidenceError, match="absent.mp4"):
        synth_spoof.synthesize_window_action(
            {
                **base_pkt,
                "evidence_before": [
                    {
                        "frame": 30,
                        "camera": "observation.images.cam_high",
                        "video": "absent.mp4",
                        "pts_s": 999.0,
                    }
                ],
            },
            {30: [cf], 60: [cf]},
            decoded_before_locators=[
                {
                    "frame": 30,
                    "camera": "observation.images.cam_high",
                    "video": "videos/observation.images.cam_high/chunk-000/file-010.mp4",
                    "pts_s": 1.0,
                }
            ],
        )
    with pytest.raises(
        MissingVisualEvidenceError,
        match="confirmed_frame=62 differs from action_end_frame=60",
    ):
        synth_spoof.synthesize_window_action(
            {
                **base_pkt,
                "start_frame": 30,
                "action_end_frame": 60,
                "confirmed_frame": 62,
            },
            {30: [cf], 45: [cf], 60: [cf]},
        )
    assert spoof_calls == 0

    # R2 P0-5: Zero usage `(0, 0, 0)` and partial usage `(None, 5, None)` MUST stop active budget after Hop 1;
    # `total_tokens`-only `(None, None, 210)` MUST NOT falsify `input_tokens`!
    class _PartialUsageStub(_Mem2CInvoker):
        def __init__(self, fixed_usage: TokenUsage) -> None:
            self._fixed_usage = fixed_usage

        def invoke(self, request: Any) -> InvokeResult:
            res = super().invoke(request)
            return InvokeResult(
                text=res.text,
                data=res.data,
                usage=self._fixed_usage,
                backend="stub",
                mode="single_call",
            )

    for bad_usage in (
        TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0),
        TokenUsage(input_tokens=None, output_tokens=5, total_tokens=None),
    ):
        tr_bad = TokenBudgetTracker(5000)
        s_bad = CausalCotSynthesizer(
            _PartialUsageStub(bad_usage), embodiment_cfg=fa_cfg, strategy="2C"
        )
        with pytest.raises(BudgetExceededError):
            s_bad.synthesize_window_action(
                base_pkt, {30: [cf], 45: [cf], 60: [cf]}, budget_tracker=tr_bad
            )
        assert tr_bad.calls == 1
        assert tr_bad.stopped is True

    in_t_only, out_t_only, tot_t_only, ok_only = cot_synth._extract_usage_metrics(
        TokenUsage(input_tokens=None, output_tokens=None, total_tokens=210)
    )
    assert (in_t_only, out_t_only, tot_t_only, ok_only) == (0, 0, 210, True)

    # R2/R3 P0-6 ①: ALL 14 individual historical EP142 `initial-check0..3` + `suggested-check0..3` Z-error records
    # replayed with COMPLETE REAL DUAL-ARM URDF FK measurements (`[left_mm, right_mm]`, never zeroed partner arm!)
    kin_ep142_a14 = {
        "z_delta_mm": [-0.047, -43.147],
        "z_max_rise_mm": [0.260, 2.085],
        "z_max_drop_mm": [0.320, 45.232],
        "dominant_arm": "right",
    }
    kin_ep142_a18 = {
        "z_delta_mm": [-33.431, -1.447],
        "z_max_rise_mm": [4.970, 0.150],
        "z_max_drop_mm": [33.435, 1.569],
        "dominant_arm": "left",
    }
    kin_ep142_a22 = {
        "z_delta_mm": [34.017, -31.978],
        "z_max_rise_mm": [36.469, 15.697],
        "z_max_drop_mm": [2.451, 47.028],
        "dominant_arm": "left",
    }
    kin_ep142_a25 = {
        "z_delta_mm": [149.763, -22.994],
        "z_max_rise_mm": [220.969, 0.492],
        "z_max_drop_mm": [72.179, 23.517],
        "dominant_arm": "left",
    }
    s_a14_init = "Moves farther away and left while descending, then turns slightly toward the front and continues left and down. After a small rightward correction, lowers farther with a slight shift away and left, easing upward a little at the end. The jaws remain nearly closed."
    s_a18_init = "The hand moves nearer and right while descending and closing from nearly fully open through widely open to partly open. It rises slightly during the rightward adjustment, then lowers farther with little additional aperture change."
    s_a18_sugg = "The hand moves nearer and right while descending and narrowing from nearly fully open to widely open. It rises slightly as it shifts farther right and closes to partly open, then descends again with little further change in aperture."
    s_a22_init = "Dips slightly farther and right, then rises farther and right while gradually opening from nearly closed to slightly open. Finishes with a steeper upward withdrawal."
    s_a22_sugg = "Moves slightly farther, right and down as the jaws begin opening, then rises gently while continuing farther and right. Withdraws more steeply upward as the jaws reach a slightly open aperture."
    s_a25_init = "Hover with unchanged aperture through most of the lift, then move slightly left and downward."

    all_14_historical_ep142_entries = [
        ("initial-check0:A14", "right", s_a14_init, kin_ep142_a14),
        ("initial-check0:A18", "left", s_a18_init, kin_ep142_a18),
        ("initial-check0:A22", "left", s_a22_init, kin_ep142_a22),
        ("initial-check0:A25", "right", s_a25_init, kin_ep142_a25),
        ("initial-check1:A18", "left", s_a18_init, kin_ep142_a18),
        ("initial-check2:A18", "left", s_a18_init, kin_ep142_a18),
        ("initial-check3:A18", "left", s_a18_init, kin_ep142_a18),
        ("suggested-check0:A18", "left", s_a18_sugg, kin_ep142_a18),
        ("suggested-check0:A22", "left", s_a22_sugg, kin_ep142_a22),
        ("suggested-check1:A18", "left", s_a18_sugg, kin_ep142_a18),
        ("suggested-check1:A22", "left", s_a22_sugg, kin_ep142_a22),
        ("suggested-check2:A18", "left", s_a18_sugg, kin_ep142_a18),
        ("suggested-check2:A22", "left", s_a22_sugg, kin_ep142_a22),
        ("suggested-check3:A18", "left", s_a18_sugg, kin_ep142_a18),
    ]
    assert len(all_14_historical_ep142_entries) == 14
    for tag_id, arm_side, sentence, kin_m in all_14_historical_ep142_entries:
        # 1) Explicit historical arm attribution (`principal_effectors=[arm_side]` + `action.motion[arm_side]`): 14/14 detected & 14/14 repaired!
        z_rec = copy.deepcopy(out_2c["record"])
        z_rec["action"]["principal_effectors"] = [arm_side]
        z_rec["action"]["description"] = sentence
        z_rec["action"]["motion"] = {arm_side: sentence}
        raw_z_issues = collect_cot_issues(
            z_rec, embodiment_cfg=fa_cfg, measured_kinematics=kin_m
        )
        assert any(i.code == "z_direction_conflict" for i in raw_z_issues), tag_id
        rep_z, post_z_issues, z_was_rep = atomic_repair_action_record(
            z_rec, embodiment_cfg=fa_cfg, measured_kinematics=kin_m
        )
        assert z_was_rep is True, tag_id
        assert post_z_issues == [], (tag_id, rep_z["action"]["description"])

        # 2) Unattributed unified `action.description` (no `principal_effectors`, no `attributed_arm`):
        #    MUST STILL detect 14/14 (`A22` & `A25` never excused by opposite arm!), and roll back (`was_repaired=False`) when both arms moved >= 5 mm!
        unattr_rec = copy.deepcopy(out_2c["record"])
        unattr_rec["action"]["description"] = sentence
        unattr_issues = collect_cot_issues(
            unattr_rec, embodiment_cfg=fa_cfg, measured_kinematics=kin_m
        )
        assert any(i.code == "z_direction_conflict" for i in unattr_issues), tag_id
        if tag_id.endswith((":A22", ":A25")):
            rep_u, iss_u, mod_u = atomic_repair_action_record(
                unattr_rec, embodiment_cfg=fa_cfg, measured_kinematics=kin_m
            )
            assert mod_u is False, tag_id
            assert any(i.code == "z_direction_conflict" for i in iss_u), tag_id
            assert rep_u["action"]["description"] == sentence

    # R2 P0-6 ②: Real EP10 [433..447] bimanual opposite vertical motion (`left` rises +8.97 mm, `right` descends -8.41 mm)
    ep10_bimanual_kin = {
        "z_delta_mm": [8.97, -8.41],
        "z_max_rise_mm": [10.42, 0.04],
        "z_max_drop_mm": [1.45, 8.46],
        "dominant_arm": "left",
    }
    ep10_good = copy.deepcopy(out_2c["record"])
    ep10_good["action"]["description"] = (
        "The left arm rises while the right arm descends."
    )
    rep_ep10, iss_ep10, mod_ep10 = atomic_repair_action_record(
        ep10_good, embodiment_cfg=fa_cfg, measured_kinematics=ep10_bimanual_kin
    )
    assert iss_ep10 == []
    assert mod_ep10 is False
    assert (
        rep_ep10["action"]["description"]
        == "The left arm rises while the right arm descends."
    )

    ep10_bad_right = copy.deepcopy(out_2c["record"])
    ep10_bad_right["action"]["description"] = (
        "The left arm rises while the right arm rises."
    )
    rep_ep10_bad, iss_ep10_bad, mod_ep10_bad = atomic_repair_action_record(
        ep10_bad_right, embodiment_cfg=fa_cfg, measured_kinematics=ep10_bimanual_kin
    )
    assert any(i.code == "z_direction_conflict" for i in iss_ep10_bad)
    assert mod_ep10_bad is False
    assert (
        rep_ep10_bad["action"]["description"]
        == "The left arm rises while the right arm rises."
    )

    # R2 P0-6 ③: Transitive `"The left arm lowers the metal can onto the table."` (+15 mm rise) MUST NOT become `"rises the metal can"`!
    trans_rec = copy.deepcopy(out_2c["record"])
    trans_rec["action"]["description"] = (
        "The left arm lowers the metal can onto the table."
    )
    rep_trans, iss_trans, mod_trans = atomic_repair_action_record(
        trans_rec,
        embodiment_cfg=fa_cfg,
        measured_kinematics={
            "z_delta_mm": [15.0, 0.0],
            "z_max_rise_mm": [15.0, 0.0],
            "z_max_drop_mm": [0.0, 0.0],
            "dominant_arm": "left",
        },
    )
    assert mod_trans is False
    assert [i.code for i in iss_trans] == ["z_direction_conflict"]
    assert (
        rep_trans["action"]["description"]
        == "The left arm lowers the metal can onto the table."
    )

    # R2 P0-6 ④: Coarse `opening_state: "open"` contradicting `carriage_mm: 1.1` (`nearly_closed`) is detected & synced to `"closed"`!
    open_conflict = copy.deepcopy(out_2c["record"])
    open_conflict["state_before"]["grippers"]["left"]["opening_state"] = "open"
    open_conflict["state_before"]["grippers"]["left"]["carriage_mm"] = 1.1
    open_conflict["state_before"]["grippers"]["left"]["aperture_grade"] = (
        "nearly_closed"
    )
    oc_issues = collect_cot_issues(
        open_conflict,
        embodiment_cfg=fa_cfg,
        measured_kinematics={"grip_start": [1.1, 30.0]},
    )
    assert any(
        i.code == "aperture_grade_mismatch" and "opening_state" in i.field
        for i in oc_issues
    )
    rep_oc, post_oc_issues, mod_oc = atomic_repair_action_record(
        open_conflict,
        embodiment_cfg=fa_cfg,
        measured_kinematics={"grip_start": [1.1, 30.0]},
    )
    assert mod_oc is True and post_oc_issues == []
    assert rep_oc["state_before"]["grippers"]["left"]["opening_state"] == "closed"

    # R2 P1-2: `bridge._decode_pts_jpeg` strictly rejects future-only candidate `1.033333s` for target `1.000s`!
    class _MockAvFrame:
        def __init__(self, t_s: float) -> None:
            self.time = t_s

        def to_image(self) -> Image.Image:
            return Image.fromarray(np.full((8, 8, 3), 120, dtype=np.uint8))

    class _MockAvContainer:
        def __init__(self) -> None:
            stream = type(
                "_S",
                (),
                {
                    "time_base": None,
                    "codec_context": type("_C", (), {"thread_count": 1})(),
                },
            )()
            self.streams = type("_St", (), {"video": [stream]})()

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def decode(self, _stream: object) -> list[_MockAvFrame]:
            return [_MockAvFrame(1.033333)]

    import sys
    import types

    fake_av = types.SimpleNamespace(open=lambda *_a, **_kw: _MockAvContainer())
    with (
        patch.dict(sys.modules, {"av": fake_av}),
        pytest.raises(ValueError, match="Causal non-future PTS"),
    ):
        cot_bridge._decode_pts_jpeg(Path("dummy.mp4"), 1.000, tolerance_s=0.06)

    # R2 P1-7: `run_blind_spot_check` marks `has_discrepancy=True` when blind verdict is `"contradicted"`!
    class _ContradictReviewer:
        backend = "stub"
        mode = "single_call"

        def invoke(self, _req: Any) -> InvokeResult:
            obs = {
                "verdict": "contradicted",
                "observed_summary": "Can tipped over and remained on floor.",
                "uncertainty_note": None,
            }
            return InvokeResult(
                text=json.dumps(obs),
                data=obs,
                usage=TokenUsage(input_tokens=30, output_tokens=15, total_tokens=45),
                backend="stub",
                mode="single_call",
            )

    sc_res = cot_synth.run_blind_spot_check(
        out_2c["record"], {30: [cf], 60: [cf]}, reviewer=_ContradictReviewer()
    )
    assert sc_res["has_discrepancy"] is True
    assert sc_res["discrepancy_reasons"]

    # =========================================================================
    # Round-3 Stage-4 Pure-Memory Counterexamples (Zero `tmp_path` Required)
    # =========================================================================

    # R3 P0-2: Explicit `visible_until_frame=55 > confirmed_frame=37` MUST NOT allow Hop 2 or Auto escalation
    # to see frame 46/55 and leak frame-55 information into `prior_memory` stamped at `confirmed_frame=37`!
    seen_hop2_auto_frames: list[int] = []

    class _LeakProbeAutoPrimary(_AmbiguousPrimaryStub):
        def invoke(self, request: Any) -> InvokeResult:
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in request.messages
                if m.get("role") == "user"
            )
            for m_f in (46, 55):
                assert f"frame={m_f}" not in u_txt
            if not request.schema_name.endswith("_auto_probe"):
                seen_hop2_auto_frames.append(len(request.frames))
            return super().invoke(request)

    synth_vis_cap = CausalCotSynthesizer(
        AutoEscalatingInvoker(_LeakProbeAutoPrimary(), escalation=None),
        embodiment_cfg=fa_cfg,
        strategy="2C",
    )
    res_vis_cap = synth_vis_cap.synthesize_window_action(
        {
            **base_pkt,
            "start_frame": 10,
            "action_end_frame": 19,
            "confirmed_frame": 37,
            "visible_until_frame": 55,  # explicit ceiling later than confirmed_frame!
            "process_frames": [10, 19, 37, 46, 55],
        },
        {10: [cf], 19: [cf], 28: [cf], 37: [cf], 46: [cf], 55: [cf]},
    )
    # Stage 1 escalation sees ONLY frame 10 (1 frame); Stage 2 escalation sees ONLY frames <= 37 (4 frames: 10, 19, 28, 37; NEVER 46 or 55)!
    assert seen_hop2_auto_frames == [1, 4]
    assert res_vis_cap["record"]["result"]["confirmed_frame"] == 37

    # R3 P0-3 A & B: `[frame=187]` / `[frame=187 role=confirmed view=external]` tag citations AND
    # historical `result.grippers.<arm>.description` & `result.object_states.<oid>` fields!
    hist_rec = copy.deepcopy(out_2c["record"])
    hist_rec["state_before"]["grippers"]["left"]["description"] = (
        "The jaws touch the can [frame=187 role=confirmed view=external]."
    )
    hist_rec["result"].pop("grippers_after", None)
    hist_rec["result"]["grippers"] = {
        "left": {
            "opening_state": "open",
            "holding": None,
            "contact_state": "no_contact",
            "carriage_mm": 30.0,
            "aperture_grade": "widely_open",
            "description": "The hand holds the glass in frame 187.",
        },
        "right": {
            "opening_state": "open",
            "holding": None,
            "contact_state": "no_contact",
            "carriage_mm": 30.0,
            "aperture_grade": "widely_open",
            "description": "Clear of workspace.",
        },
    }
    hist_rec["result"]["object_states"] = {
        "display_shelf": "The hand holds the glass [frame=187]."
    }
    hist_issues = collect_cot_issues(hist_rec, embodiment_cfg=fa_cfg)
    hist_code_fields = {(i.code, i.field) for i in hist_issues}
    assert (
        "future_frame_citation",
        "state_before.grippers.left.description",
    ) in hist_code_fields
    assert (
        "future_frame_citation",
        "result.grippers.left.description",
    ) in hist_code_fields
    assert (
        "future_frame_citation",
        "result.object_states.display_shelf",
    ) in hist_code_fields

    # R3 P0-4(a): Missing or empty `camera` in `evidence_before` pointing to end-frame image MUST be rejected before 0 calls!
    camless_calls = 0

    class _CamlessCountStub(_Mem2CInvoker):
        def invoke(self, request: Any) -> InvokeResult:
            nonlocal camless_calls
            camless_calls += 1
            return super().invoke(request)

    synth_camless = CausalCotSynthesizer(
        _CamlessCountStub(), embodiment_cfg=fa_cfg, strategy="2C"
    )
    for bad_ev_before in (
        [{"frame": 30, "image": "imgs/f60.jpg"}],
        [{"frame": 30, "camera": "", "image": "imgs/f60.jpg"}],
    ):
        with pytest.raises(MissingVisualEvidenceError):
            synth_camless.synthesize_window_action(
                {**base_pkt, "evidence_before": bad_ev_before},
                {30: [cf], 60: [cf]},
                decoded_before_locators=[
                    {
                        "frame": 30,
                        "camera": "observation.images.cam_high",
                        "image": "imgs/f30.jpg",
                    }
                ],
                decoded_after_locators=[
                    {
                        "frame": 60,
                        "camera": "observation.images.cam_high",
                        "image": "imgs/f60.jpg",
                    }
                ],
            )
    assert camless_calls == 0

    # R3 P0-4(b): HY-UMI Lance row/episode mismatch (`lance_locators["11"] = lance_locators["37"]`) and missing `fragment_id=999999`
    # MUST raise `MissingVisualEvidenceError` in pure memory!
    raw_jpg_ok = _jpeg_bytes(130)

    class _MockLanceTable:
        def __init__(self, row_dict: dict[str, Any]) -> None:
            self._row = row_dict

        def to_pylist(self) -> list[dict[str, Any]]:
            return [self._row]

    class _MockLanceFrag:
        def take(self, indices: list[int], columns: list[str]) -> _MockLanceTable:
            del columns
            r_idx = indices[0]
            # physical_row 1577 -> frame 11; physical_row 1603 -> frame 37
            actual_frame = 37 if r_idx == 1603 else 11
            return _MockLanceTable(
                {
                    "episode_index": 1,
                    "frame_index": actual_frame,
                    "observation_images_cam_high": raw_jpg_ok,
                    "observation_images_cam_left_wrist": raw_jpg_ok,
                    "observation_images_cam_right_wrist": raw_jpg_ok,
                }
            )

    class _MockLanceDataset:
        schema = types.SimpleNamespace(
            names=[
                "episode_index",
                "frame_index",
                "observation_images_cam_high",
                "observation_images_cam_left_wrist",
                "observation_images_cam_right_wrist",
            ]
        )

        def get_fragment(self, fid: int) -> _MockLanceFrag | None:
            return _MockLanceFrag() if fid == 0 else None

    fake_lance = types.SimpleNamespace(dataset=lambda _p: _MockLanceDataset())
    hy_pkt_spoof = {
        "source": "hy_umi",
        "table": "table_000",
        "episode_id": 1,
        "start_frame": 11,
        "action_end_frame": 37,
        "confirmed_frame": 37,
        "process_frames": [11, 37],
        "lance_locators": {
            "11": {"fragment_id": 0, "physical_row": 1603},  # actually frame 37!
            "37": {"fragment_id": 0, "physical_row": 1603},
        },
    }
    hy_pkt_missing_frag = {
        **hy_pkt_spoof,
        "lance_locators": {
            "11": {"fragment_id": 999999, "physical_row": 0},
            "37": {"fragment_id": 0, "physical_row": 1603},
        },
    }
    with patch.dict(sys.modules, {"lance": fake_lance}):
        with pytest.raises(MissingVisualEvidenceError, match="frame_index=37"):
            cot_synth.decode_packet_frames_by_step(
                hy_pkt_spoof, embodiment_cfg=hy_cfg, data_dir=Path("/opt")
            )
        with pytest.raises(MissingVisualEvidenceError, match="fragment_id=999999"):
            cot_synth.decode_packet_frames_by_step(
                hy_pkt_missing_frag, embodiment_cfg=hy_cfg, data_dir=Path("/opt")
            )

    # R3 P0-5 A & B: Contradictory `TokenUsage(None, 5, 0)` stops active budget immediately;
    # `Auto` mixed metering (`primary` total-only `210` + `escalation` `120+50`) preserves `total_tokens=380, usage_metered=True`!
    assert cot_synth._extract_usage_metrics(
        TokenUsage(input_tokens=None, output_tokens=5, total_tokens=0)
    ) == (0, 5, 5, False)
    tr_zero_tot = TokenBudgetTracker(5000)
    s_zero_tot = CausalCotSynthesizer(
        _PartialUsageStub(
            TokenUsage(input_tokens=None, output_tokens=5, total_tokens=0)
        ),
        embodiment_cfg=fa_cfg,
        strategy="2C",
    )
    with pytest.raises(BudgetExceededError):
        s_zero_tot.synthesize_window_action(
            base_pkt, {30: [cf], 45: [cf], 60: [cf]}, budget_tracker=tr_zero_tot
        )
    assert tr_zero_tot.calls == 1 and tr_zero_tot.stopped is True

    class _MixedAutoPrimary(_AmbiguousPrimaryStub):
        def invoke(self, request: Any) -> InvokeResult:
            res = super().invoke(request)
            if request.schema_name.endswith("_auto_probe"):
                return InvokeResult(
                    text=res.text,
                    data=res.data,
                    usage=TokenUsage(
                        input_tokens=None, output_tokens=None, total_tokens=210
                    ),
                    backend="stub_p",
                    mode="single_call",
                )
            return InvokeResult(
                text=res.text,
                data=res.data,
                usage=TokenUsage(input_tokens=120, output_tokens=50, total_tokens=None),
                backend="stub_e",
                mode="single_call",
            )

    tr_mixed = TokenBudgetTracker(5000)
    s_mixed_auto = CausalCotSynthesizer(
        AutoEscalatingInvoker(_MixedAutoPrimary(), escalation=None),
        embodiment_cfg=fa_cfg,
        strategy="2A",
    )
    mixed_out = s_mixed_auto.synthesize_window_action(
        base_pkt, {30: [cf], 45: [cf], 60: [cf]}, budget_tracker=tr_mixed
    )
    assert mixed_out["calls"] == 2
    assert mixed_out["total_input_tokens"] == 120
    assert mixed_out["total_output_tokens"] == 50
    assert mixed_out["unattributed_tokens"] == 210
    assert mixed_out["total_tokens"] == 380
    assert mixed_out["usage_metered"] is True
    assert tr_mixed.total_tokens == 380

    # R3 P0-6 补充 A: Object-subject, negated, and quantified-transitive sentences on EP10 [275..293] MUST NEVER be corrupted!
    ep10_lift_kin = {
        "z_delta_mm": [151.33, -0.52],
        "z_max_rise_mm": [151.33, 0.20],
        "z_max_drop_mm": [0.0, 0.72],
        "dominant_arm": "left",
    }
    for unsafe_sentence in (
        "The left arm rises as the cup drops downward.",
        "The left arm lowers more blocks into the bin.",
        "The left arm does not descend while releasing the block.",
        "The left arm rises as the lid descends.",
    ):
        u_rec = copy.deepcopy(out_2c["record"])
        u_rec["action"]["description"] = unsafe_sentence
        rep_u, iss_u, mod_u = atomic_repair_action_record(
            u_rec, embodiment_cfg=fa_cfg, measured_kinematics=ep10_lift_kin
        )
        assert mod_u is False, (unsafe_sentence, rep_u["action"]["description"])
        assert rep_u["action"]["description"] == unsafe_sentence
        assert any(i.code == "z_direction_conflict" for i in iss_u), unsafe_sentence

    # R3 P0-6 补充 B & R4 P0-5: Per-arm jaw opening/closing direction check across all connectors + negated jaw filter on real EP10 [1527..1557] (`left +7.8161 mm`, `right -8.9469 mm`)
    ep10_jaw_kin = {
        "grip_delta": [7.8161, -8.9469],
        "gripper_event_delta": 2.0,
    }
    for valid_jaw_desc in (
        "The left gripper opens while the right gripper closes.",
        "The left gripper does not close while the right gripper closes.",
        "The left gripper isn’t closing, the right gripper closes.",
        "The left gripper doesn’t close, then the right gripper closes.",
        "The left gripper can’t close, then the right gripper closes.",
        "The left gripper cannot close, then the right gripper closes.",
        "The left gripper never actually closes, but the right gripper closes.",
        "The left gripper does not start closing while the right gripper closes.",
        "The left gripper opened and the right gripper closed.",
        "The left gripper is close to the lid while the right gripper closes.",
        "The left gripper moves close to the cup while the right gripper closes.",
        "The right gripper moves close to the opening of the jar.",
        "The left gripper moves close to the opening of the jar.",
        "The right gripper moves close to the jar's opening.",
        "The left gripper moves close to the jar's opening.",
        "The left gripper moves close to the handles.",
        "The left gripper moves close to both handles.",
        "The right gripper moves close to the open jar.",
        "The right gripper moves close to the open bottle.",
        "The right gripper moves close to the open bag.",
        "The right gripper moves close to the open toolbox.",
        "The right gripper moves close to the open plastic box.",
        "The right gripper moves close to the left opening of the tray.",
        "The left gripper rests close to the tray.",
        "The left gripper rests close to the opening of the tray.",
        "The left gripper rests close to the left opening of the tray.",
        "The left gripper rests close to the right opening of the tray.",
        "The left gripper is positioned close to the left opening of the tray.",
        "The right jaws do not open.",
        "The right jaws do not spread open.",
        "The right jaws never swing open.",
        "The right gripper is positioned between the tray and the open bottle.",
        "The right gripper is positioned between the tray and open bottle.",
        "The left gripper moves toward the closed bottle.",
        "The left gripper moves close enough to touch the lid.",
        "The right jaws pull the drawer open.",
        "The right jaws open the drawer.",
        "The right jaws open the bag.",
        "The right gripper opens the drawer.",
        "The right gripper opened the bag.",
        "The right gripper moves forward before opening the drawer.",
        "The left jaws open the drawer and the right jaws close.",
        "The right jaws open a small bag.",
        "The right jaws open a little bag.",
        "The right gripper opens a little bag.",
        "The right jaws open a wider drawer.",
        "The right jaws open the drawer a little.",
        "The right jaws open the drawer all the way.",
        "The left jaws close the drawer.",
        "The left jaws close the drawer slightly.",
        "The left jaws close the drawer all the way.",
        "The right jaws push the drawer open.",
        "The left jaws pushed the drawer closed.",
    ):
        jaw_ok_rec = copy.deepcopy(out_2c["record"])
        jaw_ok_rec["action"]["description"] = valid_jaw_desc
        assert (
            collect_cot_issues(
                jaw_ok_rec, embodiment_cfg=fa_cfg, measured_kinematics=ep10_jaw_kin
            )
            == []
        ), valid_jaw_desc

    def _flagged_jaw_arms(issues_list: list[Any]) -> set[str]:
        arms_out: set[str] = set()
        for iss in issues_list:
            if iss.code == "jaw_direction_conflict" and iss.severity == "error":
                if "[left]" in iss.detail:
                    arms_out.add("left")
                if "[right]" in iss.detail:
                    arms_out.add("right")
        return arms_out

    for single_or_dual_jaw_desc, expected_flagged_arms in (
        ("The left gripper closes around the handle.", {"left"}),
        ("The left gripper closed around the handle.", {"left"}),
        (
            "The left gripper slowly closed around the stem while the right gripper closed.",
            {"left"},
        ),
        ("The left gripper closed, then the right gripper closed.", {"left"}),
        ("The left gripper starts to close to grasp the brush.", {"left"}),
        (
            "The left gripper begins to close to secure the stem while the right gripper closes.",
            {"left"},
        ),
        ("The left jaws close to grip the handle.", {"left"}),
        ("The left gripper closed near the opening of the jar.", {"left"}),
        ("The left gripper closed near the jar opening.", {"left"}),
        ("The left gripper closed near the jar's opening.", {"left"}),
        (
            "The left gripper closed near the small circular opening of the jar.",
            {"left"},
        ),
        ("The left gripper closed near the open jar.", {"left"}),
        ("The left gripper closed near the open bottle.", {"left"}),
        ("The left gripper closed near the open plastic box.", {"left"}),
        ("The left gripper closed near the small opening of the tray.", {"left"}),
        ("The left gripper closed near the left opening of the tray.", {"left"}),
        ("The left gripper closed near the right opening of the tray.", {"left"}),
        ("The left jaws do not open but close around the handle.", {"left"}),
        ("The left jaws do not spread open but close around the handle.", {"left"}),
        ("The left jaws close between the tray and the open bottle.", {"left"}),
        ("The left jaws close between the tray and open bottle.", {"left"}),
        ("The left jaws close around the handle and pull the drawer open.", {"left"}),
        ("The left jaws close around the handle and open the drawer.", {"left"}),
        ("The left jaws close around the handle and open the bag.", {"left"}),
        ("The left jaws close around the handle and open a small drawer.", {"left"}),
        ("The left jaws close around the handle and open a little drawer.", {"left"}),
        (
            "The left jaws close around the handle and open a little black bag.",
            {"left"},
        ),
        (
            "The left jaws close around the handle and open the drawer a little.",
            {"left"},
        ),
        (
            "The left jaws close around the handle and open the drawer all the way.",
            {"left"},
        ),
        ("The left jaws pushed the drawer and closed.", {"left"}),
        ("The left gripper closes its jaws a little tighter.", {"left"}),
        ("The left gripper closes its jaws tighter.", {"left"}),
        ("The left gripper closes its jaws just a little tighter.", {"left"}),
        ("The left gripper closes its jaws only a bit tighter.", {"left"}),
        ("The left gripper closes around the handle and opens the drawer.", {"left"}),
        (
            "The left jaws close around the handle and the right open the drawer.",
            {"left"},
        ),
        (
            "The left jaws close around the handle and the right do not spread open.",
            {"left"},
        ),
        ("The open left gripper closes around the cup.", {"left"}),
        ("The closed right gripper opens around the cup.", {"right"}),
        ("The left gripper opened while the right gripper opened.", {"right"}),
        ("The left jaws open and the right jaws open.", {"right"}),
        ("The left jaws open and the right ones open.", {"right"}),
        ("The left jaws move forward and the right jaws open.", {"right"}),
        ("The left jaws move forward and the right ones open.", {"right"}),
        ("The right jaws open.", {"right"}),
        ("The right jaws open above the tray.", {"right"}),
        ("The right jaws open just above the tray.", {"right"}),
        ("The right jaws open during the lift.", {"right"}),
        ("The right jaws open slowly.", {"right"}),
        ("The right jaws open very slowly.", {"right"}),
        ("The right jaws open halfway.", {"right"}),
        ("The right jaws open a little.", {"right"}),
        ("The right jaws open a little wider.", {"right"}),
        ("The right jaws open a little faster.", {"right"}),
        ("The right jaws open a little slower.", {"right"}),
        ("The right jaws open a little more slowly.", {"right"}),
        ("The right jaws open a bit too wide.", {"right"}),
        ("The right jaws open a little too far.", {"right"}),
        ("The right jaws open a bit.", {"right"}),
        ("The right jaws open a tiny bit.", {"right"}),
        ("The right jaws open just a tiny bit.", {"right"}),
        ("The right jaws open a lot.", {"right"}),
        ("The right jaws open all the way.", {"right"}),
        ("The right jaws open the entire way.", {"right"}),
        ("The right jaws open a bit wider above the tray.", {"right"}),
        ("The right jaws open a tiny bit wider above the tray.", {"right"}),
        ("The right jaws open a few millimeters wider.", {"right"}),
        ("The robot opens the right gripper wide.", {"right"}),
        ("The right gripper opens its jaws.", {"right"}),
        ("The right gripper opens its jaws a little wider.", {"right"}),
        ("The right gripper opens its jaws just a little wider.", {"right"}),
        ("The right gripper opens its jaws just slightly wider.", {"right"}),
        ("The right gripper opens its jaws almost all the way.", {"right"}),
        ("The right gripper opens its jaws only a bit.", {"right"}),
        ("The right gripper opens its jaws wider.", {"right"}),
        ("The right gripper opens its jaws slightly wider.", {"right"}),
        ("The right gripper opens its jaws much wider.", {"right"}),
        ("The right gripper opens its jaws further.", {"right"}),
        ("The right gripper opens its jaws more slowly.", {"right"}),
        ("The right arm opens the gripper wider.", {"right"}),
        ("The robot closes the left gripper tight.", {"left"}),
        ("The right jaws open some more.", {"right"}),
        ("The left jaws open once and the right ones open twice.", {"right"}),
        ("The left jaws open once and the right open twice.", {"right"}),
        ("The left jaws open slowly and the right ones open fast.", {"right"}),
        ("The left jaws open slowly and the right open fast.", {"right"}),
        ("The left jaws open slowly and the right open faster.", {"right"}),
        ("The left jaws open slowly and the right open a little faster.", {"right"}),
        ("The left jaws open slowly and the right open quickly.", {"right"}),
        ("The right jaws push the drawer and open.", {"right"}),
        ("The right jaws push the drawer and then open.", {"right"}),
        ("The right jaws push the drawer, then open.", {"right"}),
        ("The right jaws pull the handle and then open wide.", {"right"}),
        ("The right jaws pull the handle, then open wide.", {"right"}),
        ("The right jaws slide the box and then open.", {"right"}),
        ("The right jaws open above the tray and open the drawer.", {"right"}),
        ("The right jaws open above the tray and close the drawer.", {"right"}),
        (
            "The right jaws open above the tray and close the drawer a little.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and close the drawer all the way.",
            {"right"},
        ),
        ("The right jaws open above the tray before closing the drawer.", {"right"}),
        (
            "The right jaws open above the tray before closing the drawer all the way.",
            {"right"},
        ),
        ("The right jaws open above the tray and push the drawer shut.", {"right"}),
        ("The right jaws open above the tray and push the drawer closed.", {"right"}),
        (
            "The right jaws open above the tray and push the red wooden drawer closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and push the small red wooden drawer closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and push the narrow drawer closed.",
            {"right"},
        ),
        ("The right jaws open above the tray and push the door closed.", {"right"}),
        (
            "The right jaws open above the tray and push the sliding door closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and push both doors closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and push the left drawer closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and push the drawer on the left closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and push the drawer next to the tray closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and push the drawer close to the tray closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and both doors close.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the doors close.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the sliding doors close.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the doors on the left close.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door on the left closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the doors then close.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door on the left then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the doors are closing.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door has closed.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the doors start to close.",
            {"right"},
        ),
        (
            "The left jaws close around the handle and the doors then open.",
            {"left"},
        ),
        (
            "The left jaws close around the handle and the door on the right then opens.",
            {"left"},
        ),
        ("The left jaws now close.", {"left"}),
        ("The left gripper first closed.", {"left"}),
        ("The left jaws above the tray close.", {"left"}),
        ("The left gripper above the tray closed.", {"left"}),
        ("The left jaws between the tray and the cup close.", {"left"}),
        (
            "The left jaws above the tray and below the handle now close.",
            {"left"},
        ),
        (
            "The right jaws above the tray and below the handle now open.",
            {"right"},
        ),
        ("The left jaws move forward and now close.", {"left"}),
        ("The left jaws move forward and soon close.", {"left"}),
        ("The right jaws move forward and now open.", {"right"}),
        ("The right jaws move forward and soon open.", {"right"}),
        (
            "The right jaws open above the tray and soon the door closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and now the door closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and sliding doors then close.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the doors directly below the gripper then close.",
            {"right"},
        ),
        (
            "The left jaws close around the handle and soon the door opens.",
            {"left"},
        ),
        (
            "The right jaws open above the tray and the door opens and then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray, and soon the door opens and then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the doors open and soon close.",
            {"right"},
        ),
        (
            "The left jaws close around the handle and the door closes and then opens.",
            {"left"},
        ),
        ("The right jaws above the tray are both opening.", {"right"}),
        ("The right jaws are both opening wider.", {"right"}),
        ("The right jaws are both slowly opening.", {"right"}),
        ("The left jaws above the right gripper now open.", set()),
        ("The right jaws above the left gripper now close.", set()),
        ("The left jaws above the right gripper now close.", {"left"}),
        ("The right jaws above the left gripper now open.", {"right"}),
        (
            "The right jaws between the tray and the left gripper now open.",
            {"right"},
        ),
        (
            "The right jaws between the left gripper and the tray now open.",
            {"right"},
        ),
        (
            "The right jaws between the left gripper and the tray now close.",
            set(),
        ),
        (
            "The right jaws between the tray and the left gripper now close.",
            set(),
        ),
        (
            "The left jaws between the tray and the right gripper now close.",
            {"left"},
        ),
        (
            "The left jaws between the right gripper and the tray now close.",
            {"left"},
        ),
        (
            "The left jaws between the right gripper and the tray now open.",
            set(),
        ),
        (
            "The left jaws between the tray and the right gripper now open.",
            set(),
        ),
        (
            "The right jaws between the edge of the tray and the left gripper now open.",
            {"right"},
        ),
        (
            "The right jaws between the edge of the tray and the left gripper now close.",
            set(),
        ),
        (
            "The right jaws between the left gripper and the edge of the tray now open.",
            {"right"},
        ),
        (
            "The right jaws between the left gripper and the edge of the tray now close.",
            set(),
        ),
        (
            "The left jaws between the edge of the tray and the right gripper now close.",
            {"left"},
        ),
        (
            "The left jaws between the edge of the tray and the right gripper now open.",
            set(),
        ),
        (
            "The left jaws between the right gripper and the edge of the tray now close.",
            {"left"},
        ),
        (
            "The left jaws between the right gripper and the edge of the tray now open.",
            set(),
        ),
        (
            "The right jaws between the first tray and the left gripper now open.",
            {"right"},
        ),
        (
            "The right jaws between the first tray and the left gripper now close.",
            set(),
        ),
        (
            "The right jaws between the left gripper and the first tray now open.",
            {"right"},
        ),
        (
            "The left jaws between the first tray and the right gripper now close.",
            {"left"},
        ),
        (
            "The left jaws between the first tray and the right gripper now open.",
            set(),
        ),
        (
            "The left jaws between the right gripper and the first tray now close.",
            {"left"},
        ),
        (
            "The right jaws between the tray next to the cup and the left gripper now open.",
            {"right"},
        ),
        (
            "The right jaws between the tray next to the cup and the left gripper now close.",
            set(),
        ),
        (
            "The right jaws between the left gripper and the tray next to the cup now open.",
            {"right"},
        ),
        (
            "The left jaws between the tray next to the cup and the right gripper now close.",
            {"left"},
        ),
        (
            "The left jaws between the tray next to the cup and the right gripper now open.",
            set(),
        ),
        (
            "The right jaws between the tray directly below the cup and the left gripper now open.",
            {"right"},
        ),
        (
            "The right jaws between the tray to the left of the cup and the left gripper now open.",
            {"right"},
        ),
        (
            "The right jaws between the edge of the first tray and the left gripper now open.",
            {"right"},
        ),
        (
            "The right jaws above and behind the left gripper now open.",
            {"right"},
        ),
        (
            "The left jaws above and behind the right gripper now close.",
            {"left"},
        ),
        (
            "The right jaws open above the tray and the door starts opening and then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door begins opening and then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens and then it closes.",
            {"right"},
        ),
        (
            "The left jaws close around the handle and the door closes and then it opens.",
            {"left"},
        ),
        (
            "The right jaws open above the tray and the door opens before closing.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens and then it moves back before closing.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens and then it opens wider before closing.",
            {"right"},
        ),
        (
            "The left jaws close above the tray and the door closes and then it moves back before opening.",
            {"left"},
        ),
        (
            "The right jaws open above the tray and the doors open and then they move back before closing.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens and then it moves and closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens, pauses, and then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens, pauses, then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens, pauses then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens and then it moves then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens and then it reverses and closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens and then it changes direction and closes.",
            {"right"},
        ),
        (
            "The right gripper opens and then it moves back before closing.",
            set(),
        ),
        (
            "The right gripper opens, pauses then closes.",
            set(),
        ),
        (
            "The right gripper opens and then it reverses and closes.",
            set(),
        ),
        (
            "The right jaws open above the tray and the door opens, comes to a stop then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens, comes to rest then closes.",
            {"right"},
        ),
        (
            "The right jaws open above the tray and the door opens and then it comes to rest and closes.",
            {"right"},
        ),
        (
            "The right gripper opens, comes to rest then closes.",
            set(),
        ),
        (
            "The right gripper opens and then it comes to rest and closes.",
            set(),
        ),
        (
            "The right jaws are both opening and the door starts opening and then closes.",
            {"right"},
        ),
        ("The right jaws above the tray open.", {"right"}),
        (
            "The right jaws open above the tray and push the red and white drawer closed.",
            {"right"},
        ),
        ("The right jaws open above the tray as the drawer slides closed.", {"right"}),
        ("The left jaws close around the latch and the lid pops open.", {"left"}),
        ("The right jaws move forward and open.", {"right"}),
        ("The right jaws move forward and open just above the tray.", {"right"}),
        ("The right jaws move forward and then open.", {"right"}),
        ("The right jaws spread open.", {"right"}),
        ("The right jaws spread open just above the tray.", {"right"}),
        ("The right jaws swing open.", {"right"}),
        (
            "The right jaws open just above the tray and the left open the drawer.",
            {"right"},
        ),
        ("The left gripper closed, then the right gripper opened.", {"left", "right"}),
        ("The left gripper closed and the right one opened.", {"left", "right"}),
        ("The left jaws closed and the right ones opened.", {"left", "right"}),
        ("The left jaws close and the right jaws open.", {"left", "right"}),
        ("The left jaws close and the right ones open.", {"left", "right"}),
        (
            "The left jaws close and the right ones open above the tray.",
            {"left", "right"},
        ),
        (
            "The left jaws close and the right jaws spread open above the tray.",
            {"left", "right"},
        ),
        (
            "The left jaws close and the right ones spread open above the tray.",
            {"left", "right"},
        ),
        (
            "The left jaws close and the right spread open above the tray.",
            {"left", "right"},
        ),
        ("The left jaws close and the right swing open.", {"left", "right"}),
        (
            "The left jaws close while the right spread open above the tray.",
            {"left", "right"},
        ),
        ("The left jaws close and the right open.", {"left", "right"}),
        ("The left jaws close and the right open above the tray.", {"left", "right"}),
        (
            "The left jaws close and the right open just above the tray.",
            {"left", "right"},
        ),
        ("The left jaws close and the right open very slowly.", {"left", "right"}),
        ("The left jaws close and the right open halfway.", {"left", "right"}),
        ("The left jaws close and the right open during the lift.", {"left", "right"}),
        ("The left jaws close and the right open near the tray.", {"left", "right"}),
        ("The left jaws close and the right open over the tray.", {"left", "right"}),
        ("The left jaws close while the right open.", {"left", "right"}),
        ("The left jaws close while the right open above the tray.", {"left", "right"}),
        ("The left gripper closes and the right opens.", {"left", "right"}),
    ):
        jaw_side_rec = copy.deepcopy(out_2c["record"])
        jaw_side_rec["action"]["description"] = single_or_dual_jaw_desc
        jaw_side_issues = collect_cot_issues(
            jaw_side_rec, embodiment_cfg=fa_cfg, measured_kinematics=ep10_jaw_kin
        )
        assert _flagged_jaw_arms(jaw_side_issues) == expected_flagged_arms, (
            single_or_dual_jaw_desc,
            jaw_side_issues,
        )

    for reversed_jaw_desc in (
        "The left gripper closes while the right gripper opens.",
        "The left gripper closes, the right gripper opens.",
        "The left gripper closes then the right gripper opens.",
        "The left gripper closes before the right gripper opens.",
        "The left gripper closes, and then the right gripper opens.",
        "The left gripper closed, then the right gripper opened.",
        "Close the left gripper, then open the right gripper.",
        "Close the left gripper and open the right gripper.",
        "Close the left gripper / slowly open the right gripper.",
        "左夹爪闭合，右夹爪张开。",
        "左夹爪缓慢闭合，右夹爪逐渐张开。",
    ):
        jaw_rev_rec = copy.deepcopy(out_2c["record"])
        jaw_rev_rec["action"]["description"] = reversed_jaw_desc
        jaw_rev_issues = collect_cot_issues(
            jaw_rev_rec, embodiment_cfg=fa_cfg, measured_kinematics=ep10_jaw_kin
        )
        assert any(
            i.code == "jaw_direction_conflict" and i.severity == "error"
            for i in jaw_rev_issues
        ), reversed_jaw_desc

    # =========================================================================
    # Round-4 & Round-5 Stage-4 Pure-Memory Counterexamples (Zero `tmp_path`)
    # =========================================================================
    from wmllm.agent.backends.invoke import _sum_token_usage

    # R4/R5 P0-1 A, B, C & Section V: Capture ACTUAL `role == "user"` prompts across ALL 4 `2C + Auto` hops,
    # verifying 4/4 retention of clean marker AND 0/4 leakage of future citations (`[frame=187]`, `frames 160–187`, `frames 160 and 187`, `frames 160, 187`, `第160至187帧`)
    # plus `window_handoff` spoilers (`will drop`) and reverse `visible_until_frame=5 < handoff_frame=10` conflicts!
    a02_prompts_seen: list[str] = []

    class _PromptAuditAutoPrimary(_AmbiguousPrimaryStub):
        def invoke(self, request: Any) -> InvokeResult:
            u_msgs = [
                str(m.get("content") or "")
                for m in request.messages
                if m.get("role") == "user"
            ]
            assert len(u_msgs) == 1
            u_txt = u_msgs[0]
            a02_prompts_seen.append(u_txt)
            assert "CLEAN_MEM_160_MARKER" in u_txt
            assert "TAINTED_FUTURE_MARKER" not in u_txt
            assert "TAINTED_HANDOFF_MARKER" not in u_txt
            assert "187" not in u_txt
            assert "260" not in u_txt
            return super().invoke(request)

    synth_a02 = CausalCotSynthesizer(
        AutoEscalatingInvoker(_PromptAuditAutoPrimary(), escalation=None),
        embodiment_cfg=fa_cfg,
        strategy="2C",
    )
    a02_pkt = {
        **base_pkt,
        "start_frame": 176,
        "action_end_frame": 210,
        "confirmed_frame": 225,
        "process_frames": [176, 195, 210, 225],
    }
    assert cot_synth._cited_frames("frame 187.5 mm") == []
    assert cot_synth._cited_frames(
        "At frame 10, 180 mm of the handle was exposed."
    ) == [10]
    assert cot_synth._cited_frames(
        "At frame 160, 2000 ms had elapsed since the first contact."
    ) == [160]
    assert cot_synth._cited_frames("At frame 80, 90% of the handle was exposed.") == [
        80
    ]
    assert cot_synth._cited_frames("frames 160..175") == [160, 175]
    assert cot_synth._cited_frames("frames 160..187") == [160, 187]
    assert cot_synth._cited_frames("frame no.175") == [175]
    assert cot_synth._cited_frames("frame no.187") == [187]
    assert cot_synth._cited_frames("在约175帧时") == [175]
    assert cot_synth._cited_frames("在约187帧时") == [187]
    assert cot_synth._cited_frames("烛台在大约 187 帧从桌上滑落。") == [187]
    assert cot_synth._cited_frames("烛台在 大约 187 帧从桌上滑落。") == [187]
    assert cot_synth._cited_frames("烛台从第160帧到约 187 帧一直移动。") == [160, 187]
    assert cot_synth._cited_frames("烛台从第160帧到 约 187 帧一直移动。") == [160, 187]
    assert cot_synth._cited_frames("第160—大约 187 帧烛台一直移动。") == [160, 187]
    assert cot_synth._cited_frames("第160—大 约 187 帧烛台一直移动。") == [160, 187]
    assert cot_synth._cited_frames("接触持续约10帧，烛台在160—约187帧之间滑落。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("接触持续约10帧，烛台在160帧—约187帧之间滑落。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "接触持续约10帧，烛台在160帧至约187帧之间滑落。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "接触持续约10帧，烛台在160帧—大 约187帧一直移动。"
    ) == [160, 187]
    assert cot_synth._cited_frames("接触持续约10帧，烛台在160帧-约187帧一直移动。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("接触持续约10帧，烛台在160帧~约187帧一直移动。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "接触持续约10帧，烛台在160帧——约187帧一直移动。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("接触持续 180 到 200 帧，第170帧烛台滑落。") == [170]
    assert cot_synth._cited_frames("接触持续 180 帧到 200 帧，第170帧烛台滑落。") == [
        170
    ]
    assert cot_synth._cited_frames("接触持续 180 帧—约 200 帧，第170帧烛台滑落。") == [
        170
    ]
    assert cot_synth._cited_frames("接触持续约 180 帧至 200 帧，第170帧烛台滑落。") == [
        170
    ]
    assert cot_synth._cited_frames("接触持续了约180帧到200帧，第170帧握持稳定。") == [
        170
    ]
    assert cot_synth._cited_frames("烛台滑落的帧号范围为160帧至187帧。") == [160, 187]
    assert cot_synth._cited_frames("烛台滑落的帧号范围为约160帧至187帧。") == [160, 187]
    assert cot_synth._cited_frames("烛台滑落的帧号范围为约160至187。") == [160, 187]
    assert cot_synth._cited_frames("烛台滑落的帧号范围约为160至187。") == [160, 187]
    assert cot_synth._cited_frames("烛台滑落的帧号范围在160到187之间。") == [160, 187]
    assert cot_synth._cited_frames("烛台滑落的帧号区间约为160—187。") == [160, 187]
    assert cot_synth._cited_frames("烛台滑落的帧号约为187。") == [187]
    assert cot_synth._cited_frames("烛台滑落的帧号范围从160开始到187结束。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台滑落的帧号范围从160开始，到187结束。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台滑落的帧号范围下限为160，上限为187。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台接触和滑落的帧号分别为160、187。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台接触和滑落的帧号分别为160，187。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台接触和滑落的帧号分别为160, 187。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台接触和滑落的帧号分别为[160, 187]。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台接触和滑落的帧号分别为（160, 187）。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台接触和滑落的帧号分别为(160, 187)。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("烛台接触和滑落的帧号分别为160，187左右。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "烛台接触和滑落的帧号分别为160（接触），187（滑落）。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "烛台接触、倾斜和滑落的帧号分别为160，187和195。"
    ) == [
        160,
        187,
        195,
    ]
    assert cot_synth._cited_frames(
        "帧号列表为[160（第一次接触）, 187（第二次接触）]。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "帧号列表为[160（第1次接触）, 187（第2次接触）]。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "烛台接触和滑落的帧号分别为160（5.33秒），187（6.23秒）。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "烛台接触和滑落的帧号分别为160（5.33 s）和187（6.23 s）。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("帧号范围从160（5.33秒）到187（6.23秒）。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "帧号分别为160（接触，5.33秒），187（滑落，6.23秒）。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("帧号160时烛台离桌面200.5 mm且保持稳定。") == [160]
    assert cot_synth._cited_frames("帧号160时烛台离桌面200.5毫米且保持稳定。") == [160]
    assert cot_synth._cited_frames("帧号160对应的时间为5333.33 ms且保持稳定。") == [160]
    assert cot_synth._cited_frames(
        "帧号列表为[160（00:00:05）, 187（00:00:06）]。"
    ) == [160, 187]
    assert cot_synth._cited_frames(
        "帧号列表为[160（与1号烛台接触）, 187（与2号烛台接触）]。"
    ) == [160, 187]
    assert cot_synth._cited_frames(
        "帧号列表为[160（第1处接触）, 187（第2处接触）]。"
    ) == [160, 187]
    assert cot_synth._cited_frames(
        "帧号列表为[160（握持力2 N）, 187（握持力3 N）]。"
    ) == [160, 187]
    assert cot_synth._cited_frames(
        "帧号分别为160（接触），170（倾斜），187回落到桌面。"
    ) == [160, 170, 187]
    assert cot_synth._cited_frames("帧号分别为160，170，最后一个是187。") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("帧号列表为[160, 170, 约为187]。") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("Frames are 160, 170, and approximately 187.") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("Frames are 160, 170, and ~187.") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("Frames are 160, 170, and ≈187.") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("Frames are 160, 170, and the last is 187.") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("帧号列表为[160,170,第3项为187]。") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("帧号列表为[160,170,≈187]。") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("帧号列表为[160,170,释放：187]。") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("帧号分别为160，170，约在187。") == [
        160,
        170,
        187,
    ]
    assert cot_synth._cited_frames("帧号为160（另见f00187）。") == [160, 187]
    assert cot_synth._cited_frames("帧号为160（参见frame 187）。") == [160, 187]
    assert cot_synth._cited_frames("帧号为160（或187，待核实）。") == [160, 187]
    assert cot_synth._cited_frames("帧号为160（或187左右）。") == [160, 187]
    assert cot_synth._analyze_frame_citations("帧号为[160,170,释放：187]。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170,第3项为187]。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170,待核实]。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations(
        "帧号为160（或170，待核实，另见第187帧）。"
    ) == ([160, 170, 187], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为160（或170，待核实，帧号范围为[160至待核实]）。"
    ) == ([160, 170], True)
    assert cot_synth._analyze_frame_citations("帧号为160（或约187）。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（参见frame187）。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations(
        "帧号列表为[160,170,待确认 （物体2）]。"
    ) == ([160, 170], True)
    assert cot_synth._analyze_frame_citations(
        "帧号列表为[160,170,待确认【物体2】]。"
    ) == ([160, 170], True)
    assert cot_synth._analyze_frame_citations("Frames are 160, 170, and ?.") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号分别为160，170，？") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations(
        "帧号分别为160，170，物体编号为200。"
    ) == ([160, 170], False)
    assert cot_synth._analyze_frame_citations(
        "帧号分别为160，170，object_id=200。"
    ) == ([160, 170], False)
    assert cot_synth._analyze_frame_citations(
        "Frames are 160, 170, object_id: 200."
    ) == ([160, 170], False)
    assert cot_synth._analyze_frame_citations("帧号为160，物体编号为2（或200）。") == (
        [160],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号[160,187]。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号[160,170,释放：187]。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号【160，170，187】。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号[160,170,待核实]。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为160，170，释放：187。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160，170，？") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为160，170，待核实。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或170至187）。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或170、187）。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或170至待核实）。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或170至？）。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170,释放帧为175]。") == (
        [160, 175, 170],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170,目标帧为175]。") == (
        [160, 175, 170],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170,候选帧为175]。") == (
        [160, 175, 170],
        False,
    )
    assert cot_synth._has_non_frame_raw_coord_array("帧号为[160,170,175]。") is False
    assert (
        cot_synth._has_non_frame_raw_coord_array("帧号列表为[160,170,175]。") is False
    )
    assert cot_synth._has_non_frame_raw_coord_array("空间坐标为[160,170,175]。") is True
    assert (
        cot_synth._has_non_frame_raw_coord_array("帧号分别为[160,170,175]。") is False
    )
    assert (
        cot_synth._has_non_frame_raw_coord_array("空间坐标分别为[160,170,175]。")
        is True
    )
    assert (
        cot_synth._has_non_frame_raw_coord_array("空间坐标列表为[160,170,175]。")
        is True
    )
    assert cot_synth._has_non_frame_raw_coord_array("坐标分别为(160,170,175)。") is True
    assert (
        cot_synth._has_non_frame_raw_coord_array(
            "帧号为[160,170,175]，空间坐标分别为[160,170,175]。"
        )
        is True
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或者187）。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或者约187）。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或170或187）。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或170至175或187）。") == (
        [160, 170, 175, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170]（或187）。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（接触）（或187）。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160（或170，释放：待核实）。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations(
        "帧号为160，170，释放：187；物体稳定。"
    ) == ([160, 170, 187], False)
    assert cot_synth._analyze_frame_citations("帧号为160，170，释放：187已确认。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations(
        "帧号为160，170，释放：187时烛台落地。"
    ) == ([160, 170, 187], False)
    assert cot_synth._analyze_frame_citations("Frames 160, 170, release: 187.") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160，170，物体编号为2和3。") == (
        [160, 170],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为160，170，物体编号为2、200。") == (
        [160, 170],
        False,
    )
    assert cot_synth._analyze_frame_citations(
        "Frames are 160, 170, object_id=2 or 200."
    ) == ([160, 170], False)
    assert cot_synth._analyze_frame_citations("帧号为160，物体编号为2和3。") == (
        [160],
        False,
    )
    assert cot_synth._analyze_frame_citations("目标帧号为[160,187]。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("候选帧为[160,187]。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("物体编号为2，帧号为[160,187]。") == (
        [160, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("object_id=2, Frames: [160, 187].") == (
        [160, 187],
        False,
    )
    assert (
        cot_synth._has_non_frame_raw_coord_array("目标帧号为[160,170,175]。") is False
    )
    assert (
        cot_synth._has_non_frame_raw_coord_array("物体编号为2，帧号为[160,170,175]。")
        is False
    )
    assert (
        cot_synth._has_non_frame_raw_coord_array(
            "帧号为[160（空间坐标为[1,2,3]）,170,175]。"
        )
        is True
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170]，释放：187。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("Frames [160, 170], release: 187.") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170]，释放：待核实。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("在[160,187,170]帧检查接触。") == (
        [160, 187, 170],
        False,
    )
    assert cot_synth._analyze_frame_citations("检查第[160,170,待核实]帧。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("检查第[160,170,？]帧。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("第[160,170]帧（或175）。") == (
        [160, 170, 175],
        False,
    )
    assert cot_synth._analyze_frame_citations("第[160,170]帧（接触）。") == (
        [160, 170],
        False,
    )
    assert cot_synth._analyze_frame_citations(
        "帧号为160，170，以及物体编号为2和3。"
    ) == ([160, 170], False)
    assert cot_synth._analyze_frame_citations(
        "Frames are 160, 170, and object_id=2 or 200."
    ) == ([160, 170], False)
    assert cot_synth._analyze_frame_citations(
        "帧号分别为160，170，释放：175时烛台和托盘接触。"
    ) == ([160, 170, 175], False)
    assert cot_synth._analyze_frame_citations(
        "Frames 160, 170, release: 175 and the cup settles."
    ) == ([160, 170, 175], False)
    assert cot_synth._analyze_frame_citations(
        "Frames 160, 170, release: 175 and 187."
    ) == ([160, 170, 175, 187], False)
    assert cot_synth._analyze_frame_citations("帧号为160，170或者？") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为160，170，释放：175或者？") == (
        [160, 170, 175],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为160，170；？") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("Frames 160, 170; ?") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为：[160,187]。") == (
        [160, 187],
        False,
    )
    assert cot_synth._has_non_frame_raw_coord_array("帧号为：[160,170,175]。") is False
    assert cot_synth._analyze_frame_citations("检查第[160,170（或187）]帧。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("检查第[160,170（或待核实）]帧。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("检查第[160,170（或者？）]帧。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("检查第[160,170] 帧（接触）。") == (
        [160, 170],
        False,
    )
    assert cot_synth._analyze_frame_citations("检查第[160,170] 帧（或175）。") == (
        [160, 170, 175],
        False,
    )
    assert cot_synth._analyze_frame_citations("Frames 160, 170, and 175.") == (
        [160, 170, 175],
        False,
    )
    assert cot_synth._analyze_frame_citations(
        "The brush touches the tray at frames 150, 160, and 175."
    ) == ([150, 160, 175], False)
    assert cot_synth._analyze_frame_citations("帧号为160，170，以及释放：175。") == (
        [160, 170, 175],
        False,
    )
    assert cot_synth._analyze_frame_citations("Frames 160, , 170.") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为160，170，释放：") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("第[160,170]帧或者") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("帧号为[160,170]，释放：[175,187]。") == (
        [160, 170, 175, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations("第[160,170]帧、释放：187。") == (
        [160, 170, 187],
        False,
    )
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，物体编号为2，释放：187。"
    ) == ([160, 170, 187], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，释放：175时烛台和托盘接触，确认：187。"
    ) == ([160, 170, 175, 187], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，释放：175时烛台和托盘接触，确认：待核实。"
    ) == ([160, 170, 175], True)
    assert cot_synth._analyze_frame_citations("帧号为160，170和物体编号为200。") == (
        [160, 170],
        False,
    )
    assert cot_synth._analyze_frame_citations(
        "帧号为160，170以及物体编号为2和200。"
    ) == ([160, 170], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]以及物体编号为2和200。"
    ) == ([160, 170], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，释放：[171,175]、确认：187。"
    ) == ([160, 170, 171, 175, 187], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，释放：[171,175]或187。"
    ) == ([160, 170, 171, 175, 187], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，释放：[171,175]或者？"
    ) == ([160, 170, 171, 175], True)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，释放：[171,175]、确认："
    ) == ([160, 170, 171, 175], True)
    assert cot_synth._analyze_frame_citations(
        "Frames [160, 170], release: [171,175] and 187."
    ) == ([160, 170, 171, 175, 187], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]时烛台和托盘接触，确认：187。"
    ) == ([160, 170, 187], False)
    assert cot_synth._analyze_frame_citations(
        "Frames [160, 170] show contact, release: pending."
    ) == ([160, 170], True)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，物体编号为2，释放：175，187。"
    ) == ([160, 170, 175, 187], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，物体编号为2，释放：175（或187）。"
    ) == ([160, 170, 175, 187], False)
    assert cot_synth._analyze_frame_citations(
        "帧号为[160,170]，物体编号为2，释放：[172,175]（或187）。"
    ) == ([160, 170, 172, 175, 187], False)
    assert cot_synth._analyze_frame_citations("检查第[160,170（或）]帧。") == (
        [160, 170],
        True,
    )
    assert cot_synth._analyze_frame_citations("请检查第[]帧是否接触。") == ([], True)
    long_frame_list = (
        "在[" + ",".join(str(v) for v in range(151, 176)) + "]帧检查接触。"
    )
    assert cot_synth._analyze_frame_citations(long_frame_list) == (
        list(range(151, 176)),
        False,
    )
    assert cot_synth._has_non_frame_raw_coord_array(long_frame_list) is False
    for valid_ph_c in (
        "Frames [160,170], release: [171,173,175].",
        "帧号为[160,170]以及释放：[171,173,175]。",
        "Frames 160, 170 and release: [171, 173, 175].",
        "帧号为160，170以及释放：[171,175]。",
        "Frames 160 and release: [171,173,175].",
        "帧号为160以及释放：[171,173,175]。",
        "帧号为160和170以及释放：[171,173,175]。",
        "帧号为160，170和172以及释放：[171,173,175]。",
        "帧号为[160,170]，物体编号为2、释放：[171,173,175]。",
        "帧号为[160,170]，释放：[171,175]（或[172,173,174]）。",
        "Wrist camera frames [160,170,175] show contact.",
        "Contact occurs at wrist camera frames [160,170,175].",
        "帧号为[160,170]，物体编号为2，释放：171、[173,174,175]。",
        "帧号为[160,170]（或约[171,173,175]）。",
        "帧号为[160,170]，释放：约[171,173,175]。",
        "Frames [160,170] (or approximately [171,173,175]).",
        "帧号为[160,170]（至175）。",
        "Frames [160,170] (to 175).",
        "Frames [160,170] -> 175.",
        "Frames [160,170] thru [171,175].",
        "Frames [160,170], release: approximately [171,173,175].",
        "Frames [160,170], release: 171 and (172,175).",
        "帧号为[160,170]，释放：171、（172，175）。",
        "Frames [160,170] through (172,175).",
        "Frames [160,170] to approximately (175).",
        "Frames [160,170] to approximately (171,173,175).",
        "See frames [160,170,175] to confirm contact.",
        "第160、170帧，释放：约[171,173,175]。",
        "帧号为[160,170]，释放：171〜约（172，173，175）。",
        "See frame 175 to confirm contact.",
        "See frames 160 and 175 to confirm contact.",
        "See frames [160,170] and (172,175) to confirm contact.",
        "See frames [160,170,175] (to confirm contact).",
        "The holder settles in video keyframe #175.",
        "Video window frame #175 shows contact.",
        "第160、170帧，释放：171帧〜约（172，173，175）。",
        "第160、170、175帧，物体因未知原因滑落。",
        "第[160,170,175]帧，物体因未知原因滑落。",
        "帧号为[160,170,175]，物体因未知原因滑落。",
        "See frame 175 to check for missing parts.",
        "See frames 160 and 175 to check for missing parts.",
        "See frames [160,170] and (172,175) to check for missing parts.",
        "See frames [160,170] to confirm contact; release: [171,173,175].",
        "The holder is visible from F0160 to frame 175.",
        "The holder is visible from frame 160 to F0175.",
        "第160帧发生接触，物体在第171帧至173持续滑动，释放：第175帧。",
        "第160、170帧，释放：frame 175。",
        "帧号为[160,170]，释放：frame 175。",
        "第[160,170]帧，释放：frame 175。",
        "第160、170帧，释放：F0171 to frame 175。",
        "帧号为[160,170]，释放：F0171 to frame 175。",
        "第[160,170]帧，释放：F0171 to frame 175。",
        "The release keyframe is numbered 175.",
        "The holder is visible from frame 160 until 175.",
        "See frame 175 until the object settles.",
        "See frames [160,175] until the object settles; release: No. 171 until No. 175.",
        "第160、170、175帧，在未确认抓稳的情况下夹爪松开。",
        "帧号为[160,170,175]，在未确认抓稳的情况下夹爪松开。",
        "第[160,170,175]帧，在未确认抓稳的情况下夹爪松开。",
        "The holder is visible in frame 175, in an unknown orientation.",
        "The holder is visible from frame No. 160 up to No. 175.",
        "The holder is visible from frame 160 up until 175.",
        "See frames [160,170] to confirm contact; release: No. 171 up to No. 175.",
        "第160帧发生接触，物体从第171帧直至173持续滑动，释放：第175帧。",
        "第160帧发生接触，物体从第171帧一直到173持续滑动，释放：第175帧。",
        "The release keyframe, numbered 175, shows contact.",
        "The release keyframe has been numbered 175.",
        "The release keyframe is now numbered 175.",
        "Inspect frame 175 to note the gripper position.",
        "Inspect frames [160,175] to note the gripper position.",
        "The holder is visible from frame 175 until no motion is visible.",
        "第160、170帧，释放：[frame 171, frame 175]。",
        "帧号为[160,170]，释放：[frame 171, frame 175]。",
        "第[160,170]帧，释放：[frame 171, frame 175]。",
        "第160、170帧，释放：[171, frame 175]。",
        "帧号为[160,170]，释放：[171, frame 175]。",
        "第[160,170]帧，释放：[171, frame 175]。",
        "The release keyframe, now numbered 175, shows contact.",
        "The release keyframe, which is numbered 175, shows contact.",
        "The release keyframe, which has been numbered 175, shows contact.",
        "The release keyframe, currently numbered 175, shows contact.",
        "The holder is visible from frame 160 up through 175.",
        "第160帧发生接触，物体从第171帧开始直至175持续滑动。",
        "第160帧发生接触，物体从第171帧开始到175持续滑动。",
        "第160帧发生接触，物体从第171帧起至175持续滑动。",
        "第175帧终于稳定。",
        "夹爪在第175帧到达了杯子旁边。",
        "从第175帧直到物体静止，夹爪都没有移动。",
        "The release keyframe that is numbered 175 shows contact.",
        "The release keyframe which has been numbered 175 shows contact.",
        "The release keyframe, which was previously numbered 175, shows contact.",
        "The release keyframe, now numbered No. 175, shows contact.",
        "从第171帧开始，直到约175为止，夹爪都没有移动。",
        "从第171帧开始直到约175为止，夹爪都没有移动。",
        "The gripper is visible in frame 175 through the glass.",
        "The gripper is visible in frame 175 through a narrow gap.",
        "The gripper is visible in frame 175 through 3 mm of glass.",
        "The gripper remains visible from frame 171 through to frame 175.",
        "The gripper stays still from frame 171 through the 175th frame.",
        "The release keyframe that is numbered [175] shows contact.",
        "The release keyframe, now numbered No. [175], shows contact.",
        "The release keyframes that are numbered [171, 175] show contact.",
        "The release keyframe that is numbered: No. 175 shows contact.",
        "The release keyframe whose number is 175 shows contact.",
        "接触从第171帧开始，一直持续到约175为止。",
        "接触从第171帧开始，并持续到约175为止。",
    ):
        c_vals, c_inc = cot_synth._analyze_frame_citations(valid_ph_c)
        assert c_inc is False, valid_ph_c
        assert 175 in c_vals, valid_ph_c
        assert cot_synth._has_non_frame_raw_coord_array(valid_ph_c) is False, valid_ph_c
        assert (
            cot_synth._sanitize_causal_window_handoff(
                {
                    "handoff_frame": 176,
                    "confirmed_frame": 176,
                    "window_summary": valid_ph_c,
                },
                cutoff_frame=176,
            )
            is not None
        ), valid_ph_c
    for bad_coord_c in (
        "Frames [160,170], gripper XYZ: [1,2,3].",
        "Frames [160,170], gripper pose: [1,2,3].",
        "Frames [160,170], translation: [1,2,3].",
        "帧号为[160,170]，夹爪XYZ：[1,2,3]。",
        "Gripper XYZ in the base frame: [1,2,3].",
        "The gripper position in the robot frame is [120,145,150].",
        "Position in the world frame: [1,2,3].",
        "Frames [160,170], gripper XYZ in the base frame: [1,2,3].",
        "帧号为[160,170]，夹爪XYZ：[1，2，3]。",
        "帧号为[160,170]，夹爪XYZ：（1,2,3）。",
        "Gripper XYZ in the camera optical frame: [1,2,3].",
        "Gripper XYZ in the robot's frame: [1,2,3].",
        "Frames [160,170], position in the robot's frame: [1,2,3].",
        "夹爪XYZ：［1，2，3］。",
        "Gripper XYZ, camera frame: [1,2,3].",
        "Gripper XYZ (camera frame): [1,2,3].",
        "Gripper XYZ in the camera frame: [+1,2,3].",
        "Gripper XYZ in the camera frame: [−1,2,3].",
        "Gripper XYZ in the camera frame: [+.1,−.2,.3].",
        "Gripper XYZ in the camera frame: [1.2e－3,−2e＋2,3.5].",
    ):
        assert cot_synth._has_non_frame_raw_coord_array(bad_coord_c) is True, (
            bad_coord_c
        )
        assert (
            cot_synth._sanitize_causal_window_handoff(
                {
                    "handoff_frame": 176,
                    "confirmed_frame": 176,
                    "window_summary": bad_coord_c,
                },
                cutoff_frame=176,
            )
            is None
        ), bad_coord_c
    for safe_attr_c in (
        "Frames [160,170], pressure: 200.",
        "帧号为[160,170]，夹爪压力：200。",
    ):
        assert cot_synth._analyze_frame_citations(safe_attr_c) == (
            [160, 170],
            False,
        ), safe_attr_c
        assert (
            cot_synth._sanitize_causal_window_handoff(
                {
                    "handoff_frame": 176,
                    "confirmed_frame": 176,
                    "window_summary": safe_attr_c,
                },
                cutoff_frame=176,
            )
            is not None
        ), safe_attr_c
    for bad_wh_r26 in (
        "帧号为[160,170]，释放：[171,175]、确认：187。",
        "帧号为[160,170]，释放：[171,175]或者？",
        "帧号为[160,170]时烛台和托盘接触，确认：187。",
        "帧号为[160,170]，物体编号为2，释放：175（或187）。",
        "检查第[160,170（或）]帧。",
        "请检查第[]帧是否接触。",
        "帧号为[160,170]，物体编号为2、释放：187。",
        "帧号为[160,170]，物体编号为2以及释放：187。",
        "帧号为[160,170]，物体编号为2、释放：[171,187]。",
        "帧号为[160,170]，物体编号为2、释放：待核实。",
        "Frames [160,170], pressure: 200 and release: 187.",
        "帧号为[160,170]时烛台和托盘接触、确认：187。",
        "帧号为[160,170]（或[171,187]）。",
        "Frames [160,170] (or [171,187]).",
        "检查第[160,170（或[171,187]）]帧。",
        "帧号为[160,170]（或[171,待核实]）。",
        "帧号为[160,170]，释放：[171,175]（或[]）。",
        "帧号为[160,170]，释放：[171,175]（或[173,]）。",
        "Frames [160,170] through 187.",
        "Frames [160,170] to 187.",
        "Frames [160,170]–187.",
        "In wrist camera frame #187, the holder falls.",
        "The holder falls in camera frame number 187.",
        "The holder falls in camera frames 180 through 187.",
        "帧号为[160,170]，物体编号为2，释放：171至。",
        "Frames [160,170], pressure: 200, release: 171 through.",
        "帧号为[160,170]，物体编号为2，释放：171、[173,187]。",
        "帧号为[160,170]，物体编号为2，释放：171、[173,待核实]。",
        "Frames [160,170], pressure: 200, release: 171 and [172,187].",
        "帧号为[160,170]（或约[171,187]）。",
        "帧号为[160,170]（或约[171,待核实]）。",
        "帧号为[160,170]（或约[]）。",
        "帧号为[160,170]，释放：约[171,187]。",
        "Frames [160,170] (or approximately [171,187]).",
        "Frames [160,170] (through 187).",
        "Frames [160,170] (thru 187).",
        "Frames [160,170] (or [171,172] (through 187)).",
        "The gripper position changes in video frame 187.",
        "The gripper changes position from frame 160 to frame 187.",
        "Frames [160,170], release: approximately [171,187].",
        "Frames [160,170], release: approximately [171,unknown].",
        "Frames [160,170], release: approximately [].",
        "Frames [160,170], pressure: 200 and release: approximately [171,187].",
        "Frames [160,170] (or release: approximately [171,187]).",
        "Frames [160,170], release: 171 and approximately (172,187).",
        "帧号为[160,170]，释放：171、约（172，187）。",
        "Frames [160,170] to approximately (187).",
        "Frames [160,170], pressure: 200, release: approximately TBD.",
        "Frames [160,170], pressure: 200 and release: approximately TBD.",
        "帧号为[160,170]，物体编号为2，释放：≈待核实。",
        "The holder falls in video keyframe #187.",
        "Video window frame #187 shows the holder falling.",
        "第160、170帧，释放：约[171,187]。",
        "第160、170帧，释放：约[171,未知]。",
        "第160、170帧，释放：约[]。",
        "第160、170帧，物体编号为2，释放：≈待核实。",
        "第160、170帧，释放：171、约（172，187）。",
        "帧号为[160,170]，释放：[171〜187]。",
        "帧号为[160,170]，释放：171〜约（172，187）。",
        "帧号为[160,170]，释放：171〜待核实。",
        "第160、170帧，释放：171帧〜187。",
        "第160、170帧，释放：约[171帧〜187]。",
        "第160、170帧，释放：171帧〜待核实。",
        "第160、170帧，释放：171帧〜约（172，187）。",
        "第160、170帧，释放：第171帧至187。",
        "第160、170帧，释放：第171帧至待核实。",
        "See frames [160,170] to confirm contact; release: [171,187].",
        "See frames [160,170] to confirm contact; release: [171,unknown].",
        "The release keyframe is No. 187.",
        "The video window frame is number 187.",
        "In this video, the window frame is #187.",
        "第160帧时夹爪闭合，随后在第171帧至待核实。",
        "第160帧发生接触，物体在第171帧至187持续滑动，释放：第175帧。",
        "第160帧发生接触，物体在第171帧至待核实，释放：第175帧。",
        "The release keyframe is numbered 187.",
        "The holder is visible from frame 160 until 187.",
        "See frames [160,170] to confirm contact; release: No. 171 until No. 187.",
        "See frames [160,170] to confirm contact; release: No. TBD.",
        "The release keyframe is No. 171 or No. TBD.",
        "The release keyframe is numbered TBD.",
        "第160、170帧，释放：frame 187。",
        "第160、170帧，释放：F0171 to frame 187。",
        "第160、170帧，在未知帧发生接触。",
        "The holder is visible in frame 170, in an unknown frame.",
        "The holder is visible from frame No. 160 up to No. 187.",
        "The holder is visible from frame 160 up until 187.",
        "See frames [160,170] to confirm contact; release: No. 171 up to No. 187.",
        "第160帧发生接触，物体从第171帧直至187持续滑动，释放：第175帧。",
        "第160帧发生接触，物体从第171帧直至待核实，释放：第175帧。",
        "The release keyframe, numbered 187, shows contact.",
        "The release keyframe has been numbered 187.",
        "The release keyframe is now numbered 187.",
        "The release keyframe is numbered TBD due to occlusion.",
        "The release keyframe is No. 171 or No. TBD due to occlusion.",
        "See frames [160,170] to confirm contact; release: No. TBD due to occlusion.",
        "The release keyframe is No. 171 or No. ?",
        "The release keyframe is numbered ?.",
        "第160、170帧，释放：[frame 171, frame 187]。",
        "第160、170帧，释放：[171, frame 187]。",
        "第160、170帧，释放：[frame 171, frame TBD]。",
        "The release keyframe, now numbered 187, shows contact.",
        "The release keyframe, which is numbered 187, shows contact.",
        "The release keyframe, which has been numbered 187, shows contact.",
        "The release keyframe, now numbered TBD, shows contact.",
        "The release keyframe, currently numbered TBD, shows contact.",
        "The release keyframe, which is numbered TBD, shows contact.",
        "The holder is visible from frame 160 up through 187.",
        "从第171帧开始直至187均可见。",
        "从第171帧开始到187均可见。",
        "从第171帧起至187仍可见。",
        "从第171帧开始直至待核实。",
        "第160、170帧，释放：[171, No. TBD]。",
        "The release keyframe that is numbered 187 shows contact.",
        "The release keyframe which has been numbered 187 shows contact.",
        "The release keyframe that is numbered TBD shows contact.",
        "The release keyframe, which was previously numbered 187, shows contact.",
        "The release keyframe, now numbered No. 187, shows contact.",
        "The release keyframe, now numbered No. TBD, shows contact.",
        "从第171帧开始，直到约187为止，夹爪都没有移动。",
        "从第171帧开始直至待核实为止。",
        "The release keyframe that is numbered [187] shows contact.",
        "The release keyframe that is numbered [TBD] shows contact.",
        "The release keyframe, now numbered No. [187], shows contact.",
        "The release keyframes that are numbered [171, 187] show contact.",
        "The release keyframe, which was previously numbered [187], shows contact.",
        "The release keyframe that is numbered: No. 187 shows contact.",
        "The release keyframe that is numbered: No. TBD shows contact.",
        "The release keyframe whose number is 187 shows contact.",
        "The release keyframe whose number is TBD shows contact.",
        "接触从第171帧开始，一直持续到约187为止。",
        "接触从第171帧开始，并持续到约187为止。",
        "接触从第171帧开始，一直持续到待核实为止。",
        "接触从第171帧开始，并持续到待核实为止。",
        "The gripper stays still from frame 171 through the 187th frame.",
    ):
        assert (
            cot_synth._sanitize_causal_window_handoff(
                {
                    "handoff_frame": 176,
                    "confirmed_frame": 176,
                    "window_summary": bad_wh_r26,
                },
                cutoff_frame=176,
            )
            is None
        ), bad_wh_r26
    assert (
        cot_synth._sanitize_causal_window_handoff(
            {
                "handoff_frame": 176,
                "confirmed_frame": 176,
                "window_summary": "帧号为[160（空间坐标为[1,2,3]）,170,175]。",
            },
            cutoff_frame=176,
        )
        is None
    )
    assert (
        cot_synth._sanitize_causal_window_handoff(
            {
                "handoff_frame": 176,
                "confirmed_frame": 176,
                "window_summary": "帧号为160，170，物体编号为2和3。",
            },
            cutoff_frame=176,
        )
        is not None
    )
    for struct_k, valid_v, future_v, bad_v in (
        ("frame", 175, 187, "175"),
        ("frames", [160, 175], [160, 187], "175"),
        ("keyframe", 175, 187, True),
        ("keyframes", [160, 175], [160, 187], [True]),
        ("key_frame", 175, 187, -1),
        ("key_frames", [160, 175], [160, 187], [-1]),
        ("frame_id", 175, 187, "187"),
        ("keyframe_id", 175, 187, "187"),
    ):
        assert (
            cot_synth._sanitize_causal_window_handoff(
                {
                    "handoff_frame": 176,
                    "confirmed_frame": 176,
                    "boundary_state": {struct_k: valid_v, "summary": "Stable."},
                },
                cutoff_frame=176,
            )
            is not None
        ), struct_k
        for bad_val in (future_v, bad_v):
            assert (
                cot_synth._sanitize_causal_window_handoff(
                    {
                        "handoff_frame": 176,
                        "confirmed_frame": 176,
                        "boundary_state": {struct_k: bad_val, "summary": "Leaked."},
                    },
                    cutoff_frame=176,
                )
                is None
            ), (struct_k, bad_val)
    assert cot_synth._analyze_frame_citations(
        "The frame is tilted with the opposite side raised and the lower lens edge still very close to the wood."
    ) == ([], False)
    for bad_wh in (
        "帧号[160,187]。",
        "帧号[160,170,释放：187]。",
        "帧号为160（或170至187）。",
        "帧号为160（或170、187）。",
        "帧号为160（或170至待核实）。",
        "帧号为160（或170至？）。",
        "帧号为160，170，？",
    ):
        assert (
            cot_synth._sanitize_causal_window_handoff(
                {
                    "handoff_frame": 176,
                    "confirmed_frame": 176,
                    "window_summary": bad_wh,
                },
                cutoff_frame=176,
            )
            is None
        ), bad_wh
    assert (
        cot_synth._sanitize_causal_window_handoff(
            {
                "handoff_frame": 176,
                "confirmed_frame": 176,
                "window_summary": "帧号范围为[160至待核实]。",
            },
            cutoff_frame=176,
        )
        is None
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "帧号分别为160（接触），170（倾斜），175回落到桌面。"
        )
        is False
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "帧号分别为160（接触），170（倾斜），175回到原位。"
        )
        is False
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "帧号范围为[160至待核实]。"
        )
        is True
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "Frame range: [160–unknown]."
        )
        is True
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "帧号列表为[160,170,第3项待核实]。"
        )
        is True
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "帧号列表为[160,170,待核实（物体2）]。"
        )
        is True
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "帧号为160（帧号列表为[160,170,待核实]）。"
        )
        is True
    )
    assert cot_synth._cited_frames("帧号为160. 物体编号为200。") == [160]
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "左右夹爪首次接触烛台的帧号分别为160和160。"
        )
        is False
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "帧号列表为[160, 170, 待核实]。"
        )
        is True
    )
    assert (
        cot_synth._has_incomplete_explicit_frame_list_or_range(
            "Frames are 160, 170, and unknown."
        )
        is True
    )
    assert cot_synth._cited_frames("右夹爪在帧号187处张开。") == [187]
    assert cot_synth._cited_frames("右夹爪在帧号187张开。") == [187]
    assert cot_synth._cited_frames("右夹爪在帧号187升起。") == [187]
    assert cot_synth._cited_frames("左夹爪在帧号187把烛台放下。") == [187]
    assert cot_synth._cited_frames("烛台在帧号187只剩底边接触桌面。") == [187]
    assert cot_synth._cited_frames("帧号160对应的时间为5333 ms。") == [160]
    assert cot_synth._cited_frames("帧号160对应的时间为5333 ms且保持稳定。") == [160]
    assert cot_synth._cited_frames("帧号160对应的时间为5333毫秒。") == [160]
    assert cot_synth._cited_frames("帧号160时烛台离桌面200 mm。") == [160]
    assert cot_synth._cited_frames("帧号160时烛台离桌面200 mm且保持稳定。") == [160]
    assert cot_synth._cited_frames("帧号160时烛台离桌面200毫米。") == [160]
    assert cot_synth._cited_frames("帧号160，接触持续200帧。") == [160]
    assert cot_synth._cited_frames("帧号160时采样频率为200 Hz，速度为240帧/秒。") == [
        160
    ]
    assert cot_synth._cited_frames(
        "接触持续约10帧，在约160帧—187帧之间，烛台滑落。"
    ) == [
        160,
        187,
    ]
    assert cot_synth._cited_frames("接触持续约10帧，约160帧—187帧之间，烛台滑落。") == [
        160,
        187,
    ]
    assert cot_synth._cited_frames(
        "第150帧烛台直立。约160帧到187帧之间，烛台滑落。"
    ) == [
        150,
        160,
        187,
    ]
    assert cot_synth._cited_frames("接触持续约10帧。第187帧烛台滑落。") == [187]
    assert cot_synth._cited_frames("接触持续约10帧，第187帧烛台滑落。") == [187]
    assert cot_synth._cited_frames("接触持续约10帧。大约第187帧烛台滑落。") == [187]
    assert cot_synth._cited_frames("接触持续约10帧，大约第187帧烛台滑落。") == [187]
    assert cot_synth._cited_frames(
        "The holder fell at frame 187 in front of the shelf."
    ) == [187]
    assert cot_synth._cited_frames(
        "The holder fell during frames 160..187 in the wrist view."
    ) == [160, 187]
    assert cot_synth._cited_frames(
        "The holder fell at frame no.187 in the wrist view."
    ) == [187]
    assert cot_synth._cited_frames("持续200帧后松开。") == []
    assert cot_synth._cited_frames("持续 200 帧后松开。") == []
    assert cot_synth._cited_frames("持续约200帧后松开。") == []
    assert cot_synth._cited_frames("夹爪持续约 200 帧时松开。") == []
    assert cot_synth._cited_frames("夹爪持续 约 200 帧时松开。") == []
    assert cot_synth._cited_frames("持续15帧保持静止，帧率30，30帧/秒。") == []

    for future_cite_variant in (
        "TAINTED_FUTURE_MARKER The gripper holds the glass [frame=187 role=confirmed view=external].",
        "TAINTED_FUTURE_MARKER The gripper holds the glass at frames 160–187.",
        "TAINTED_FUTURE_MARKER The gripper holds the glass at frames 160 and 187.",
        "TAINTED_FUTURE_MARKER The gripper holds the glass at frames 160, 187.",
        "TAINTED_FUTURE_MARKER The brush touches the tray at frames 150, 160, and 187.",
        "TAINTED_FUTURE_MARKER The brush touches the tray at frames 160–170, 175, and 187.",
        "TAINTED_FUTURE_MARKER The brush touches the tray at frames #160 and #187.",
        "TAINTED_FUTURE_MARKER The brush touches the tray at frames (160, 187).",
        "TAINTED_FUTURE_MARKER The brush touches the tray at frames 160 → 187.",
        "TAINTED_FUTURE_MARKER The brush fell during frames 160..187.",
        "TAINTED_FUTURE_MARKER The brush fell during frames 160..187 in the wrist view.",
        "TAINTED_FUTURE_MARKER The holder fell at frame 187 in front of the shelf.",
        "TAINTED_FUTURE_MARKER The brush fell at frame no. 187.",
        "TAINTED_FUTURE_MARKER The brush fell at frame no.187.",
        "TAINTED_FUTURE_MARKER The brush fell at frame no.187 in the wrist view.",
        "TAINTED_FUTURE_MARKER 夹爪在第160至187帧持续接触杯身。",
        "TAINTED_FUTURE_MARKER 夹爪在第160帧至187帧持续接触杯身。",
        "TAINTED_FUTURE_MARKER 夹爪在160、187帧接触杯身。",
        "TAINTED_FUTURE_MARKER 夹爪在第160帧、187帧接触杯身。",
        "TAINTED_FUTURE_MARKER 在187帧时，木刷已从桌面滑落。",
        "TAINTED_FUTURE_MARKER 在约187帧时，木刷已从桌面滑落。",
        "TAINTED_FUTURE_MARKER 烛台在 大约 187 帧从桌上滑落。",
        "TAINTED_FUTURE_MARKER 烛台从第160帧到 约 187 帧一直移动。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，第187帧烛台滑落。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，大约第187帧烛台滑落。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，烛台在160—约187帧之间滑落。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，烛台在160帧—约187帧之间滑落。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，烛台在160帧—大 约187帧一直移动。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，烛台在160帧-约187帧一直移动。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，烛台在160帧~约187帧一直移动。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，烛台在160帧至约187帧之间滑落。",
        "TAINTED_FUTURE_MARKER 烛台滑落的帧号范围为160帧至187帧。",
        "TAINTED_FUTURE_MARKER 烛台滑落的帧号范围为约160帧至187帧。",
        "TAINTED_FUTURE_MARKER 烛台滑落的帧号范围约为160至187。",
        "TAINTED_FUTURE_MARKER 烛台滑落的帧号范围在160到187之间。",
        "TAINTED_FUTURE_MARKER 烛台滑落的帧号区间约为160—187。",
        "TAINTED_FUTURE_MARKER 烛台滑落的帧号约为187。",
        "TAINTED_FUTURE_MARKER 烛台滑落的帧号范围从160开始，到187结束。",
        "TAINTED_FUTURE_MARKER 烛台滑落的帧号范围下限为160，上限为187。",
        "TAINTED_FUTURE_MARKER 烛台接触和滑落的帧号分别为160，187。",
        "TAINTED_FUTURE_MARKER 烛台接触和滑落的帧号分别为160, 187。",
        "TAINTED_FUTURE_MARKER 接触持续约10帧，约160帧—187帧之间，烛台滑落。",
        "TAINTED_FUTURE_MARKER 第150帧烛台直立。约160帧到187帧之间，烛台滑落。",
        "TAINTED_FUTURE_MARKER 第160—大 约 187 帧烛台一直移动。",
        "TAINTED_FUTURE_MARKER 帧号187显示木刷已从桌面滑落。",
    ):
        tainted_hist_prior = [
            {
                "action_index": 0,
                "confirmed_frame": 176,
                "memory_status": "confirmed",
                "memory": [future_cite_variant],
            },
            {
                "action_index": 1,
                "confirmed_frame": 160,
                "memory_status": "confirmed",
                "memory": ["CLEAN_MEM_160_MARKER confirmed at frame 160."],
            },
        ]
        for bad_handoff in (
            {
                "handoff_frame": 176,
                "confirmed_frame": 176,
                "visible_until_frame": 260,
                "window_summary": "TAINTED_HANDOFF_MARKER The gripper holds the glass [frame=260].",
            },
            {
                "handoff_frame": 176,
                "confirmed_frame": 176,
                "window_summary": "TAINTED_HANDOFF_MARKER The gripper holds the glass [frame=260].",
            },
            {
                "handoff_frame": 10,
                "confirmed_frame": 10,
                "window_summary": "TAINTED_HANDOFF_MARKER The gripper will drop the brush.",
            },
            {
                "handoff_frame": 10,
                "confirmed_frame": 10,
                "visible_until_frame": 5,
                "window_summary": "TAINTED_HANDOFF_MARKER The brush fell [frame=9].",
            },
            {
                "handoff_frame": 10,
                "confirmed_frame": 10,
                "boundary_state": {
                    "visible_until_frame": 5,
                    "summary": "TAINTED_HANDOFF_MARKER The lid fell [frame=9].",
                },
            },
            {
                "handoff_frame": 176,
                "confirmed_frame": 176,
                "boundary_state": {
                    "visible_until_frame": 176,
                    "frames": [187],
                    "summary": "TAINTED_HANDOFF_MARKER The brush fell off the table.",
                },
            },
        ):
            a02_prompts_seen.clear()
            a02_out = synth_a02.synthesize_window_action(
                a02_pkt,
                {176: [cf], 195: [cf], 210: [cf], 225: [cf]},
                prior_memory=tainted_hist_prior,
                window_handoff=bad_handoff,
            )
            assert len(a02_prompts_seen) == 4
            assert len(a02_out["record"]["state_before"]["prior_memory"]) == 1
            assert (
                a02_out["record"]["state_before"]["prior_memory"][0]["confirmed_frame"]
                == 160
            )

        # Post-call validator MUST also catch every range/list/Oxford-comma/Chinese variant when confirmed_frame=176 (160 legal, 187 illegal)!
        post_var_rec = copy.deepcopy(a02_out["record"])
        post_var_rec["state_before"]["prior_memory"] = tainted_hist_prior
        var_issues = collect_cot_issues(post_var_rec, embodiment_cfg=fa_cfg)
        assert (
            "future_frame_citation",
            "state_before.prior_memory[0].memory[0]",
        ) in {(i.code, i.field) for i in var_issues}, future_cite_variant

    # Paired positive check for nested `boundary_state.visible_until_frame=5` citing `[frame=4]` (`4 <= 5` -> 4/4 retained!)
    a02_prompts_seen.clear()
    synth_a02.synthesize_window_action(
        a02_pkt,
        {176: [cf], 195: [cf], 210: [cf], 225: [cf]},
        prior_memory=[
            {
                "action_index": 1,
                "confirmed_frame": 160,
                "memory_status": "confirmed",
                "memory": ["CLEAN_MEM_160_MARKER confirmed at frame 160."],
            }
        ],
        window_handoff={
            "handoff_frame": 10,
            "confirmed_frame": 10,
            "boundary_state": {
                "visible_until_frame": 5,
                "frames": [4],
                "summary": "VALID_NESTED_4_MARKER The lid rested [frame=4].",
            },
        },
    )
    assert len(a02_prompts_seen) == 4
    assert all("VALID_NESTED_4_MARKER" in p for p in a02_prompts_seen)

    # Paired `prior_memory` nested `boundary_state.visible_until_frame=5`: `[frame=4]` (4/4 retained, 0 issues) vs `[frame=9]` (0/4 leaked, hard error)!
    pm_nested_ok = [
        {
            "action_index": 0,
            "confirmed_frame": 176,
            "memory_status": "confirmed",
            "text": "CLEAN_MEM_160_MARKER The holder was stationary.",
            "boundary_state": {
                "visible_until_frame": 5,
                "frames": [4],
                "summary": "PM_NESTED_4_OK The holder stood [frame=4].",
            },
        }
    ]
    a02_prompts_seen.clear()
    out_pm_ok = synth_a02.synthesize_window_action(
        a02_pkt,
        {176: [cf], 195: [cf], 210: [cf], 225: [cf]},
        prior_memory=pm_nested_ok,
    )
    assert len(a02_prompts_seen) == 4
    assert all("PM_NESTED_4_OK" in p for p in a02_prompts_seen)
    assert collect_cot_issues(out_pm_ok["record"], embodiment_cfg=fa_cfg) == []

    pm_nested_bad = [
        {
            "action_index": 0,
            "confirmed_frame": 176,
            "memory_status": "confirmed",
            "text": "TAINTED_FUTURE_MARKER The holder was stationary.",
            "boundary_state": {
                "visible_until_frame": 5,
                "frames": [4],
                "summary": "TAINTED_FUTURE_MARKER The holder fell [frame=9].",
            },
        },
        {
            "action_index": 1,
            "confirmed_frame": 160,
            "memory_status": "confirmed",
            "text": "CLEAN_MEM_160_MARKER confirmed at frame 160.",
        },
    ]
    a02_prompts_seen.clear()
    out_pm_bad = synth_a02.synthesize_window_action(
        a02_pkt,
        {176: [cf], 195: [cf], 210: [cf], 225: [cf]},
        prior_memory=pm_nested_bad,
    )
    assert len(a02_prompts_seen) == 4
    assert len(out_pm_bad["record"]["state_before"]["prior_memory"]) == 1
    pm_bad_rec = copy.deepcopy(out_pm_bad["record"])
    pm_bad_rec["state_before"]["prior_memory"] = pm_nested_bad
    pm_bad_issues = collect_cot_issues(pm_bad_rec, embodiment_cfg=fa_cfg)
    assert (
        "future_frame_citation",
        "state_before.prior_memory[0].boundary_state.summary",
    ) in {(i.code, i.field) for i in pm_bad_issues}

    phys_unit_rec = copy.deepcopy(a02_out["record"])
    phys_unit_rec["result"]["memory_update"] = {
        "memory_status": "confirmed",
        "text": "At frame 160, 90% of the handle was exposed after 2000 ms, 持续 200 帧后松开，持续 约 200 帧时稳定。",
    }
    assert collect_cot_issues(phys_unit_rec, embodiment_cfg=fa_cfg) == []

    # R6 P0-1 C: `memory_update` spoiler ("will drop") is rejected at A01 (`memory_update_future_spoiler`)
    # AND never re-introduced into A02 `prior_memory` by `compile_episode_cot()`!
    a01_spoiler = copy.deepcopy(a02_out["record"])
    a01_spoiler["action_index"] = 0
    a01_spoiler["state_before"]["frame"] = 120
    a01_spoiler["action"]["start_frame"] = 120
    a01_spoiler["result"]["action_end_frame"] = 160
    a01_spoiler["result"]["confirmed_frame"] = 176
    a01_spoiler["state_before"]["evidence"][0]["frame"] = 120
    a01_spoiler["result"]["evidence"][0]["frame"] = 176
    a01_spoiler["result"]["memory_update"] = {
        "memory_status": "confirmed",
        "text": "The brush touches the tray at frame 160. The gripper will drop the brush.",
    }
    a01_sp_issues = collect_cot_issues(a01_spoiler, embodiment_cfg=fa_cfg)
    assert any(
        i.code == "memory_update_future_spoiler" and i.severity == "error"
        for i in a01_sp_issues
    )
    a02_after_sp = copy.deepcopy(a02_out["record"])
    a02_after_sp["action_index"] = 1
    compiled_sp_pair = compile_episode_cot([a01_spoiler, a02_after_sp])
    assert compiled_sp_pair[1]["state_before"]["prior_memory"] == []
    assert collect_cot_issues(compiled_sp_pair[1], embodiment_cfg=fa_cfg) == []

    # R6 P0-2 C & Blind Spot-Check Evidence Gate: Direct `synthesize_window_action()` rejects malformed scalar identity
    # (`episode_id=[1]`, `episode_id={}`, `group={"id":1}`, `table=["table_000"]`, `record_id=["dup"]`, `record_id={"id":"1"}`) BEFORE 0 calls!
    id_guard_calls = 0

    class _IdGuardStub(_Mem2CInvoker):
        def invoke(self, request: Any) -> InvokeResult:
            nonlocal id_guard_calls
            id_guard_calls += 1
            return super().invoke(request)

    synth_id_guard = CausalCotSynthesizer(
        _IdGuardStub(), embodiment_cfg=fa_cfg, strategy="2A"
    )
    for bad_single_pkt in (
        {**base_pkt, "episode_id": [1]},
        {**base_pkt, "episode_id": {}},
        {**base_pkt, "group": {"id": 1}},
        {**base_pkt, "table": ["table_000"]},
        {**base_pkt, "record_id": ["duplicate"]},
        {**base_pkt, "record_id": {"id": "001"}},
        {**base_pkt, "record_id": "   "},
        {**base_pkt, "record_id": "foo\ud800"},
        {**base_pkt, "record_id": "foo\udfff"},
        {**base_pkt, "record_id": "foo\u007f"},
        {**base_pkt, "record_id": "foo\u200b"},
        {**base_pkt, "group": "fineart:\ud800"},
        {**base_pkt, "group": "foo\u0085"},
        {**base_pkt, "group": "foo\u001c"},
        {**base_pkt, "task": ["not_a_string"]},
        {**base_pkt, "task": "Pick cup\ud800"},
        {**base_pkt, "task": "foo\u0085"},
        {**base_pkt, "task": "foo\u001c"},
    ):
        with pytest.raises(MissingVisualEvidenceError):
            synth_id_guard.synthesize_window_action(
                bad_single_pkt, {30: [cf], 45: [cf], 60: [cf]}
            )
    # Ordinary ASCII leading/trailing spaces normalize cleanly and write back into the record
    spaced_out = CausalCotSynthesizer(
        _Mem2CInvoker(), embodiment_cfg=fa_cfg, strategy="2A"
    ).synthesize_window_action(
        {**base_pkt, "group": "  fineart:142  ", "task": "  Pick candle holder  "},
        {30: [cf], 45: [cf], 60: [cf]},
    )
    assert spaced_out["record"]["source"]["group"] == "fineart:142"
    assert spaced_out["record"]["task"] == "Pick candle holder"
    with pytest.raises(MissingVisualEvidenceError):
        cot_synth.run_blind_spot_check(out_2c["record"], {}, reviewer=_IdGuardStub())
    with pytest.raises(MissingVisualEvidenceError):
        cot_synth.run_blind_spot_check(
            out_2c["record"], {30: [cf]}, reviewer=_IdGuardStub()
        )
    import base64 as _b64

    black_1x1_b64 = _b64.b64encode(_jpeg_bytes(0, (1, 1))).decode("ascii")
    black_8x8_b64 = _b64.b64encode(_jpeg_bytes(0, (8, 8))).decode("ascii")
    black_15x15_b64 = _b64.b64encode(_jpeg_bytes(0, (15, 15))).decode("ascii")
    for bad_spot_cf in (
        CameraFrame(camera="cam", image_base64=""),
        CameraFrame(camera="cam", image_base64="bm90IGFuIGltYWdl"),
        CameraFrame(camera="   ", image_base64=cf.image_base64),
        CameraFrame(camera="cam", image_base64=black_1x1_b64),
        CameraFrame(camera="cam", image_base64=black_8x8_b64),
        CameraFrame(camera="cam", image_base64=black_15x15_b64),
    ):
        with pytest.raises(MissingVisualEvidenceError):
            cot_synth.run_blind_spot_check(
                out_2c["record"],
                {30: [cf], 60: [bad_spot_cf]},
                reviewer=_IdGuardStub(),
            )
    assert id_guard_calls == 0

    # R5 P0-1 B: `prior_memory[0].text` AND `prior_memory[0].memory[0]` BOTH enforce `min(start_frame=225, confirmed_frame=176) = 176` (`177 > 176` caught in both!)
    a03_rec_mem = copy.deepcopy(a02_out["record"])
    a03_rec_mem["state_before"]["frame"] = 225
    a03_rec_mem["action"]["start_frame"] = 225
    a03_rec_mem["result"]["action_end_frame"] = 260
    a03_rec_mem["result"]["confirmed_frame"] = 260
    a03_rec_mem["state_before"]["evidence"][0]["frame"] = 225
    a03_rec_mem["result"]["evidence"][0]["frame"] = 260
    a03_rec_mem["state_before"]["prior_memory"] = [
        {
            "action_index": 0,
            "confirmed_frame": 176,
            "memory_status": "confirmed",
            "memory": ["Touched rim at frame 177."],
            "text": "Touched rim at frame 177.",
        }
    ]
    a03_rec_mem["state_before"]["pending_actions"] = [
        {"name": "Place glass onto coaster at frames 180–240"}
    ]
    a03_fields = {
        (i.code, i.field)
        for i in collect_cot_issues(a03_rec_mem, embodiment_cfg=fa_cfg)
    }
    assert (
        "future_frame_citation",
        "state_before.prior_memory[0].memory[0]",
    ) in a03_fields
    assert (
        "future_frame_citation",
        "state_before.prior_memory[0].text",
    ) in a03_fields
    assert (
        "future_frame_citation",
        "state_before.pending_actions[0].name",
    ) in a03_fields

    # R4 P0-2 A & B: Lance missing `episode_id`, conflicting `group`, missing metadata columns, `None` metadata values,
    # `physical_row=None`, and `fragment_id=-1` MUST ALL raise `MissingVisualEvidenceError`!
    class _MockLanceDatasetNoMeta:
        schema = types.SimpleNamespace(
            names=[
                "observation_images_cam_high",
                "observation_images_cam_left_wrist",
                "observation_images_cam_right_wrist",
            ]
        )

        def get_fragment(self, _fid: int) -> _MockLanceFrag:
            return _MockLanceFrag()

    class _MockLanceFragNullMeta:
        def take(self, _indices: list[int], columns: list[str]) -> _MockLanceTable:
            del columns
            return _MockLanceTable(
                {
                    "episode_index": None,
                    "frame_index": None,
                    "observation_images_cam_high": raw_jpg_ok,
                    "observation_images_cam_left_wrist": raw_jpg_ok,
                    "observation_images_cam_right_wrist": raw_jpg_ok,
                }
            )

    class _MockLanceDatasetNullMeta(_MockLanceDataset):
        def get_fragment(self, fid: int) -> _MockLanceFragNullMeta | None:
            if fid < 0:
                raise OverflowError("can't convert negative int to unsigned")
            return _MockLanceFragNullMeta() if fid == 0 else None

    hy_base_ok = {
        "source": "hy_umi",
        "table": "table_000",
        "group": "hy_umi:table_000:1",
        "episode_id": 1,
        "start_frame": 11,
        "action_end_frame": 37,
        "confirmed_frame": 37,
        "process_frames": [11, 37],
        "lance_locators": {
            "11": {"fragment_id": 0, "physical_row": 1577},
            "37": {"fragment_id": 0, "physical_row": 1603},
        },
    }
    hy_missing_ep = copy.deepcopy(hy_base_ok)
    hy_missing_ep.pop("episode_id")
    hy_group_conflict = {**copy.deepcopy(hy_base_ok), "episode_id": 0}
    hy_null_row = copy.deepcopy(hy_base_ok)
    hy_null_row["lance_locators"]["11"]["physical_row"] = None
    hy_neg_frag = copy.deepcopy(hy_base_ok)
    hy_neg_frag["lance_locators"]["11"]["fragment_id"] = -1

    with patch.dict(sys.modules, {"lance": fake_lance}):
        for bad_hy_pkt in (
            hy_missing_ep,
            hy_group_conflict,
            hy_null_row,
            hy_neg_frag,
        ):
            with pytest.raises(MissingVisualEvidenceError):
                cot_synth.decode_packet_frames_by_step(
                    bad_hy_pkt, embodiment_cfg=hy_cfg, data_dir=Path("/opt")
                )

    with (
        patch.dict(
            sys.modules,
            {
                "lance": types.SimpleNamespace(
                    dataset=lambda _p: _MockLanceDatasetNoMeta()
                )
            },
        ),
        pytest.raises(MissingVisualEvidenceError, match="mandatory identity columns"),
    ):
        cot_synth.decode_packet_frames_by_step(
            hy_base_ok, embodiment_cfg=hy_cfg, data_dir=Path("/opt")
        )

    with (
        patch.dict(
            sys.modules,
            {
                "lance": types.SimpleNamespace(
                    dataset=lambda _p: _MockLanceDatasetNullMeta()
                )
            },
        ),
        pytest.raises(MissingVisualEvidenceError, match="frame_index"),
    ):
        cot_synth.decode_packet_frames_by_step(
            hy_base_ok, embodiment_cfg=hy_cfg, data_dir=Path("/opt")
        )

    # R4/R5 P0-3: Explicit zero `input_tokens=0`, total-only contradictory `cache_write_input_tokens=100` / `reasoning_output_tokens=5` / `cached_input_tokens=101`,
    # AND `TokenUsage(invalid=True)` (e.g. HTTP boolean `prompt_tokens: false` / `cached_tokens: true`) MUST ALL return `is_fully_metered=False` and stop active budget after Hop 1!
    for zero_in_usage in (
        TokenUsage(input_tokens=0, output_tokens=5, total_tokens=5),
        TokenUsage(
            input_tokens=0,
            cached_input_tokens=100,
            output_tokens=5,
            total_tokens=5,
        ),
        TokenUsage(input_tokens=0, output_tokens=5, total_tokens=None),
        TokenUsage(input_tokens=100, output_tokens=None, total_tokens=100),
        TokenUsage(cache_write_input_tokens=100, total_tokens=5),
        TokenUsage(reasoning_output_tokens=5, total_tokens=5),
        TokenUsage(cached_input_tokens=101, total_tokens=5),
        TokenUsage(output_tokens=5, total_tokens=105, invalid=True),
        TokenUsage(input_tokens=100, output_tokens=5, total_tokens=105, invalid=True),
    ):
        assert cot_synth._extract_usage_metrics(zero_in_usage)[3] is False
        tr_z = TokenBudgetTracker(5000)
        s_z = CausalCotSynthesizer(
            _PartialUsageStub(zero_in_usage), embodiment_cfg=fa_cfg, strategy="2C"
        )
        with pytest.raises(BudgetExceededError):
            s_z.synthesize_window_action(
                base_pkt, {30: [cf], 45: [cf], 60: [cf]}, budget_tracker=tr_z
            )
        assert tr_z.calls == 1 and tr_z.stopped is True

    for invalid_first_leg in (
        TokenUsage(input_tokens=0, output_tokens=5, total_tokens=5),
        TokenUsage(cached_input_tokens=101, total_tokens=5),
        TokenUsage(cache_write_input_tokens=100, total_tokens=5),
        TokenUsage(reasoning_output_tokens=5, total_tokens=5),
        TokenUsage(input_tokens=100, output_tokens=5, total_tokens=105, invalid=True),
    ):
        summed_invalid = _sum_token_usage(
            invalid_first_leg,
            TokenUsage(input_tokens=120, output_tokens=50, total_tokens=170),
        )
        assert cot_synth._extract_usage_metrics(summed_invalid)[3] is False

    # R4/R5 P0-4: Multi-word object subjects, relative clauses (`which dips`), `moves/slides ... and down`,
    # Unicode curly apostrophe negation, `dips a little back scrubber`, and `lowers straight down a small brush` MUST NEVER be rewritten!
    for r4_unsafe_sentence in (
        "The left arm rises as the small red lid descends.",
        "The left arm rises as the metal lid slowly descends.",
        "The left arm isn’t descending.",
        "The left arm dips a little brush into the paint.",
        "The left arm dips a little garden shovel into the soil.",
        "The left arm rises while the tall clear plastic cup quietly descends.",
        "The left arm releases the lid, which dips slightly.",
        "The left arm rises as the red lid moves forward and down.",
        "The left arm rises as the red lid moves slightly farther, right and down.",
        "The left arm rises as the small red lid slides left and down.",
        "The left arm lifts the tray as the cup moves right and down.",
        "The left arm dips a little back scrubber into the water.",
        "The left arm lowers straight down a small brush into the paint.",
        "The left arm rises as the red lid drifts forward and down.",
        "The left arm slides the lid to the right and down.",
        "The left arm pushes the lid forward and down.",
        "The left arm moves the brush forward and down.",
        "The left arm rises as the cup bounces right and down.",
        "The left arm rises as the lid moves forward, then right and down.",
        "The left arm releases its load. It dips slightly.",
        "The left arm moves its wrist forward and down.",
        "The left arm moves it forward and down.",
        "The left arm shifts it to the right and down.",
        "The left arm holds it. It dips slightly.",
        "The left arm lifts it as it dips slightly.",
        "It dips slightly.",
    ):
        u4_rec = copy.deepcopy(out_2c["record"])
        u4_rec["action"]["description"] = r4_unsafe_sentence
        rep_u4, iss_u4, mod_u4 = atomic_repair_action_record(
            u4_rec, embodiment_cfg=fa_cfg, measured_kinematics=ep10_lift_kin
        )
        assert mod_u4 is False, (r4_unsafe_sentence, rep_u4["action"]["description"])
        assert rep_u4["action"]["description"] == r4_unsafe_sentence
        assert any(i.code == "z_direction_conflict" for i in iss_u4), r4_unsafe_sentence


def test_stage4_end_to_end_settle_quarantine_budget_and_review_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end batch verification of cross-action settle, pre/post-call quarantine, inter-stage budget gate, path containment, and `review.real_packet`."""
    import wmllm.dataset.cot.synthesis as cot_synth_mod

    monkeypatch.setattr(cot_synth_mod, "DEFAULT_GATE_MODE", "strict")
    from wmllm.agent.backends import InvokeResult, TokenUsage
    from wmllm.dataset.cot import review as cot_review

    fa_cfg = CFG["sources"]["fineart"]
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    # Frame 0 is all-black (`rgb=2`); frames 10..48 have rolling motion settling at 37!
    (img_dir / "black.jpg").write_bytes(_jpeg_bytes(2))
    (img_dir / "f10.jpg").write_bytes(_jpeg_bytes(60))
    (img_dir / "f19.jpg").write_bytes(_jpeg_bytes(95))
    (img_dir / "f28.jpg").write_bytes(_jpeg_bytes(135))
    (img_dir / "f37.jpg").write_bytes(_jpeg_bytes(175))
    (img_dir / "f46.jpg").write_bytes(_jpeg_bytes(175))
    (img_dir / "f55.jpg").write_bytes(_jpeg_bytes(175))

    seen_prior_memories: list[list[dict[str, object]]] = []
    call_counter = 0

    class _BatchStubInvoker:
        backend = "stub"
        mode = "single_call"

        def __init__(
            self,
            *,
            bad_first_called_id: bool = False,
            total_only: bool = False,
            contradict_spot_check: bool = False,
        ) -> None:
            self.bad_first_called_id = bad_first_called_id
            self.total_only = total_only
            self.contradict_spot_check = contradict_spot_check

        def invoke(self, request: Any) -> InvokeResult:
            nonlocal call_counter
            call_counter += 1
            u_txt = str(request.messages[-1]["content"])
            if request.schema_name == "blind_spot_check_v1":
                s_data = {
                    "verdict": (
                        "contradicted" if self.contradict_spot_check else "consistent"
                    ),
                    "observed_summary": "Object settled upright on table.",
                    "uncertainty_note": None,
                }
                return InvokeResult(
                    text=json.dumps(s_data),
                    data=s_data,
                    reasoning="",
                    usage=TokenUsage(
                        input_tokens=40, output_tokens=20, total_tokens=60
                    ),
                    latency_s=0.01,
                    attempts=1,
                    backend="stub",
                    mode="single_call",
                )
            for line in u_txt.splitlines():
                if line.startswith(('{"action_end_frame":', '{"grip_start":')):
                    ctx = json.loads(line)
                    seen_prior_memories.append(list(ctx.get("prior_memory") or ()))
            bad_id = (
                "obj_1"
                if (self.bad_first_called_id and call_counter == 1)
                else "wooden_holder"
            )
            if request.schema_name == "cot_stage1_pre_state":
                data = {
                    "state_before": {
                        "summary": "Holder is held above the mat.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 32.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "closed",
                                "holding": bad_id,
                                "contact_state": "stable_grasp",
                                "carriage_mm": 8.0,
                                "aperture_grade": "slightly_open",
                            },
                        },
                        "objects": [
                            {
                                "id": bad_id,
                                "state": "held above mat",
                                "held_by": "right",
                                "supported_by": None,
                                "contact_note": "two-pad grasp",
                            }
                        ],
                        "relations": [f"{bad_id} held above table"],
                    },
                    "object_inventory": {
                        "objects": [bad_id],
                        "supports": [
                            "poisoned_support" if bad_id == "obj_1" else "table"
                        ],
                        "ignored_background": [],
                    },
                }
            else:
                data = {
                    "state_before": {
                        "summary": "Holder is held above the mat.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 32.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "closed",
                                "holding": bad_id,
                                "contact_state": "stable_grasp",
                                "carriage_mm": 8.0,
                                "aperture_grade": "slightly_open",
                            },
                        },
                        "objects": [
                            {
                                "id": bad_id,
                                "state": "held above mat",
                                "held_by": "right",
                                "supported_by": None,
                                "contact_note": "two-pad grasp",
                            }
                        ],
                        "relations": [f"{bad_id} held above table"],
                    },
                    "action": {
                        "name": "Release wooden holder",
                        "phase": "physical_interaction",
                        "description": "The right gripper opens and releases the holder onto the table.",
                    },
                    "result": {
                        "summary": "The released holder rolls briefly and settles on the table.",
                        "outcome": "succeeded",
                        "state_changes": [f"{bad_id} rests stable on table"],
                        "transition_reasoning": "Opening the right fingers removes pinch support so the holder drops and rolls to rest.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": (
                                "POISON_MEMORY_FROM_HARD_ERROR"
                                if bad_id == "obj_1"
                                else "Wooden holder released and settled on table."
                            ),
                        },
                    },
                    "object_inventory": {
                        "objects": [bad_id],
                        "supports": [
                            "poisoned_support" if bad_id == "obj_1" else "table"
                        ],
                        "ignored_background": [],
                    },
                }
            usage = (
                TokenUsage(input_tokens=None, output_tokens=None, total_tokens=210)
                if self.total_only
                else TokenUsage(input_tokens=120, output_tokens=50, total_tokens=170)
            )
            return InvokeResult(
                text=json.dumps(data),
                data=data,
                reasoning="",
                usage=usage,
                latency_s=0.01,
                attempts=2 if self.total_only else 1,
                backend="stub",
                mode="single_call",
            )

    step_imgs = {
        str(f_no): {
            "observation.images.cam_high": f"imgs/f{f_no}.jpg",
            "observation.images.cam_low": f"imgs/f{f_no}.jpg",
        }
        for f_no in (10, 19, 28, 37, 46, 55)
    }
    packets = [
        # Packet 0: All-black start frame -> quarantined BEFORE calling LLM (`0` calls)
        {
            "source": "fineart",
            "episode_id": 74,
            "group": "fineart:74",
            "action_index": 0,
            "task": "Place holder",
            "start_frame": 0,
            "action_end_frame": 10,
            "confirmed_frame": 10,
            "process_frames": [0, 10],
            "grip_start": [32.0, 8.0],
            "grip_end": [32.0, 8.0],
            "grip_delta": [0.0, 0.0],
            "eef_start_mm": [[100.0, 100.0, 120.0], [150.0, -120.0, 130.0]],
            "eef_end_mm": [[100.0, 100.0, 120.0], [150.0, -120.0, 130.0]],
            "images_by_step": {
                "0": {"observation.images.cam_high": "imgs/black.jpg"},
                "10": {"observation.images.cam_high": "imgs/f10.jpg"},
            },
        },
        # Packet 1: Path traversal attempt `../../outside.jpg` -> quarantined BEFORE calling LLM (`0` calls)
        {
            "source": "fineart",
            "episode_id": 74,
            "group": "fineart:74",
            "action_index": 1,
            "task": "Place holder",
            "start_frame": 10,
            "action_end_frame": 19,
            "confirmed_frame": 19,
            "process_frames": [10, 19],
            "grip_start": [32.0, 8.0],
            "grip_end": [32.0, 8.0],
            "grip_delta": [0.0, 0.0],
            "images_by_step": {
                "10": {"observation.images.cam_high": "../../outside.jpg"},
                "19": {"observation.images.cam_high": "imgs/f19.jpg"},
            },
        },
        # Packet 2: Missing deferred `confirmed_frame=62` (`action_end_frame=19`) -> quarantined BEFORE call (`0` calls, batch survives!)
        {
            "source": "fineart",
            "episode_id": 74,
            "group": "fineart:74",
            "action_index": 2,
            "task": "Place holder",
            "start_frame": 10,
            "action_end_frame": 19,
            "confirmed_frame": 62,
            "process_frames": [10, 19],
            "grip_start": [32.0, 8.0],
            "grip_end": [32.0, 8.0],
            "grip_delta": [0.0, 0.0],
            "images_by_step": {
                "10": {"observation.images.cam_high": "imgs/f10.jpg"},
                "19": {"observation.images.cam_high": "imgs/f19.jpg"},
            },
        },
        # Packet 3: Post-call hard error (`obj_1`) -> quarantined AFTER call, MUST NOT poison Packet 4's `prior_memory`!
        {
            "source": "fineart",
            "episode_id": 74,
            "group": "fineart:74",
            "action_index": 3,
            "task": "Place holder",
            "start_frame": 10,
            "action_end_frame": 19,
            "confirmed_frame": 19,
            "process_frames": [10, 19],
            "grip_start": [32.0, 8.0],
            "grip_end": [32.0, 25.0],
            "grip_delta": [0.0, 17.0],
            "eef_start_mm": [[100.0, 100.0, 120.0], [150.0, -120.0, 130.0]],
            "eef_end_mm": [[100.0, 100.0, 120.0], [150.0, -120.0, 130.0]],
            "images_by_step": step_imgs,
        },
        # Packet 4: Cross-action passive settle (`action_end_frame=19`, `settle_check_until_frame=55`) -> settles at causal evidence-completion frame 55!
        {
            "source": "fineart",
            "episode_id": 74,
            "group": "fineart:74",
            "action_index": 4,
            "task": "Place holder",
            "start_frame": 10,
            "action_end_frame": 19,
            "confirmed_frame": 19,
            "settle_check_until_frame": 55,
            "fps": 30.0,
            "process_frames": [10, 19],
            "grip_start": [32.0, 8.0],
            "grip_end": [32.0, 28.0],
            "grip_delta": [0.0, 20.0],
            "eef_start_mm": [[100.0, 100.0, 120.0], [150.0, -120.0, 130.0]],
            "eef_end_mm": [[100.0, 100.0, 120.0], [152.0, -118.0, 135.0]],
            "images_by_step": step_imgs,
        },
    ]
    pkt_path = tmp_path / "p.jsonl"
    pkt_path.write_text(
        "\n".join(json.dumps(r) for r in packets) + "\n", encoding="utf-8"
    )
    out_ok = tmp_path / "out_settle"
    synth = CausalCotSynthesizer(
        _BatchStubInvoker(bad_first_called_id=True, contradict_spot_check=True),
        embodiment_cfg=fa_cfg,
        strategy="2A",
    )
    res_sum = run_batch_cot_synthesis(
        pkt_path,
        out_ok,
        source="fineart",
        synthesizer=synth,
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=5,
        spot_check_rate=1.0,
    )
    assert res_sum["records_synthesized"] == 1
    assert res_sum["quarantined_records"] == 4
    assert res_sum["blind_spot_checked_records"] == 1
    assert res_sum["spot_check_discrepancy_records"] == 1
    disc_rows = [
        json.loads(line)
        for line in (out_ok / "spot_check_discrepancies.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(disc_rows) == 1 and disc_rows[0]["has_discrepancy"] is True
    # Packet 4 must NOT have received Packet 3's poisoned memory!
    assert all(
        "POISON_MEMORY_FROM_HARD_ERROR" not in json.dumps(m)
        for m in seen_prior_memories
    )
    exported = [
        json.loads(line)
        for line in (out_ok / "cot_actions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(exported) == 1
    # Cross-action passive settle advanced `confirmed_frame` from 19 -> 55 (causal evidence-completion frame)!
    assert exported[0]["result"]["confirmed_frame"] == 55
    assert exported[0]["state_before"]["prior_memory"] == []

    # Round-34 delayed-confirmation (`confirmed_frame > action_end_frame`) formal `run_batch_cot_synthesis` (`2A` & `2C + Auto`) scope checks:
    # 1) Packet 4 (`start_frame=10, action_end_frame=19 -> confirmed_frame=55`): `result.summary` & `result.memory_update.text` citing 37 or 55 MUST pass, citing 56 MUST quarantine, while `action.description` citing 37 or 55 MUST quarantine!
    # 2) Real EP10 Action 130 timestamps (`start_frame=2840, action_end_frame=2862, confirmed_frame=2871`): `result.*` accepts 2862 & 2871 and rejects 2872, while `action.description` accepts 2862 and rejects 2871 & 2872!
    from wmllm.agent.backends.invoke import AutoEscalatingInvoker

    class _DelayedConfirmScopeStub:
        backend = "stub"
        mode = "single_call"

        def __init__(self, target_field: str, cited_frame: int) -> None:
            self._target_field = target_field
            self._cited_frame = cited_frame

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            if req.schema_name.startswith("cot_stage1_pre_state"):
                data: dict[str, Any] = {
                    "state_before": {
                        "summary": "Holder is held above the mat.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 32.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "closed",
                                "holding": "wooden_holder",
                                "contact_state": "stable_grasp",
                                "carriage_mm": 8.0,
                                "aperture_grade": "slightly_open",
                            },
                        },
                        "objects": [
                            {
                                "id": "wooden_holder",
                                "state": "held above mat",
                                "held_by": "right",
                                "supported_by": None,
                                "contact_note": "two-pad grasp",
                            }
                        ],
                        "relations": ["wooden_holder held above table"],
                    },
                    "object_inventory": {
                        "objects": ["wooden_holder"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
            else:
                data = {
                    "state_before": {
                        "summary": "Holder is held above the mat.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 32.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "closed",
                                "holding": "wooden_holder",
                                "contact_state": "stable_grasp",
                                "carriage_mm": 8.0,
                                "aperture_grade": "slightly_open",
                            },
                        },
                        "objects": [
                            {
                                "id": "wooden_holder",
                                "state": "held above mat",
                                "held_by": "right",
                                "supported_by": None,
                                "contact_note": "two-pad grasp",
                            }
                        ],
                        "relations": ["wooden_holder held above table"],
                    },
                    "action": {
                        "name": "Release wooden holder",
                        "phase": "physical_interaction",
                        "description": (
                            f"The right gripper opens and releases the holder onto the table at frame {self._cited_frame}."
                            if self._target_field == "action.description"
                            else "The right gripper opens and releases the holder onto the table."
                        ),
                    },
                    "result": {
                        "summary": (
                            f"The released holder rolls briefly and remains in view on the table at frame {self._cited_frame}."
                            if self._target_field == "result.summary"
                            else "The released holder rolls briefly and settles on the table."
                        ),
                        "outcome": "succeeded",
                        "state_changes": ["wooden_holder rests stable on table"],
                        "transition_reasoning": "Opening the right fingers removes pinch support so the holder drops and rolls to rest.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": (
                                f"Wooden holder released and settled on table at frame {self._cited_frame}."
                                if self._target_field == "result.memory_update.text"
                                else "Wooden holder released and settled on table."
                            ),
                        },
                    },
                    "object_inventory": {
                        "objects": ["wooden_holder"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
            if req.schema_name.endswith("_auto_probe"):
                wrapped = {
                    "answer": data,
                    "probe": {
                        "needs_exploration": True,
                        "ambiguity_reason": "verify_four_hops",
                    },
                }
                return InvokeResult(
                    text=json.dumps(wrapped),
                    data=wrapped,
                    reasoning="",
                    usage=TokenUsage(
                        input_tokens=120, output_tokens=50, total_tokens=170
                    ),
                    latency_s=0.01,
                    attempts=1,
                    backend="stub",
                    mode="single_call",
                )
            return InvokeResult(
                text=json.dumps(data),
                data=data,
                reasoning="",
                usage=TokenUsage(input_tokens=120, output_tokens=50, total_tokens=170),
                latency_s=0.01,
                attempts=1,
                backend="stub",
                mode="single_call",
            )

    ep10_a130_pkt = {
        "source": "fineart",
        "episode_id": 10,
        "group": "fineart:10",
        "action_index": 130,
        "task": "Place holder",
        "start_frame": 2840,
        "action_end_frame": 2862,
        "confirmed_frame": 2871,
        "settle_check_until_frame": 2871,
        "fps": 30.0,
        "process_frames": [2840, 2862],
        "grip_start": [32.0, 8.0],
        "grip_end": [32.0, 28.0],
        "grip_delta": [0.0, 20.0],
        "eef_start_mm": [[100.0, 100.0, 120.0], [150.0, -120.0, 130.0]],
        "eef_end_mm": [[100.0, 100.0, 120.0], [152.0, -118.0, 135.0]],
        "images_by_step": {
            "2840": {
                "observation.images.cam_high": "imgs/f10.jpg",
                "observation.images.cam_low": "imgs/f10.jpg",
            },
            "2862": {
                "observation.images.cam_high": "imgs/f19.jpg",
                "observation.images.cam_low": "imgs/f19.jpg",
            },
            "2871": {
                "observation.images.cam_high": "imgs/f55.jpg",
                "observation.images.cam_low": "imgs/f55.jpg",
            },
        },
    }
    for dc_tag, dc_pkt, dc_cases in (
        (
            "pkt4",
            packets[4],
            (
                ("result.summary", 19, True),
                ("result.summary", 37, True),
                ("result.summary", 55, True),
                ("result.summary", 56, False),
                ("result.memory_update.text", 19, True),
                ("result.memory_update.text", 37, True),
                ("result.memory_update.text", 55, True),
                ("result.memory_update.text", 56, False),
                ("action.description", 19, True),
                ("action.description", 37, False),
                ("action.description", 55, False),
            ),
        ),
        (
            "ep10_a130",
            ep10_a130_pkt,
            (
                ("result.summary", 2862, True),
                ("result.summary", 2871, True),
                ("result.summary", 2872, False),
                ("result.memory_update.text", 2862, True),
                ("result.memory_update.text", 2871, True),
                ("result.memory_update.text", 2872, False),
                ("action.description", 2862, True),
                ("action.description", 2871, False),
                ("action.description", 2872, False),
            ),
        ),
    ):
        dc_pkt_path = tmp_path / f"dc_{dc_tag}.jsonl"
        dc_pkt_path.write_text(json.dumps(dc_pkt) + "\n", encoding="utf-8")
        for dc_idx, (dc_field, dc_f, exp_dc_ok) in enumerate(dc_cases):
            for dc_strat in ("2A", "2C"):
                dc_inv: Any = (
                    AutoEscalatingInvoker(
                        _DelayedConfirmScopeStub(dc_field, dc_f), escalation=None
                    )
                    if dc_strat == "2C"
                    else _DelayedConfirmScopeStub(dc_field, dc_f)
                )
                dc_out = tmp_path / f"out_dc_{dc_tag}_{dc_idx}_{dc_strat}"
                dc_sum = run_batch_cot_synthesis(
                    dc_pkt_path,
                    dc_out,
                    source="fineart",
                    synthesizer=CausalCotSynthesizer(
                        dc_inv, embodiment_cfg=fa_cfg, strategy=dc_strat
                    ),
                    embodiment_cfg=fa_cfg,
                    data_dir=tmp_path,
                    limit=1,
                )
                assert dc_sum["records_synthesized"] == (1 if exp_dc_ok else 0), (
                    dc_tag,
                    dc_field,
                    dc_f,
                    dc_strat,
                    dc_sum,
                )
                assert dc_sum["quarantined_records"] == (0 if exp_dc_ok else 1), (
                    dc_tag,
                    dc_field,
                    dc_f,
                    dc_strat,
                    dc_sum,
                )

    # Verify standalone compatibility of exported local-image record with `wmllm.dataset.cot.review.real_packet()` WITHOUT `copytree`!
    rev_root = tmp_path / "rev_out"
    (rev_root / "images").mkdir(parents=True)
    rev_rec: dict[str, object] = {}
    q_pkt = cot_review.real_packet(
        exported[0],
        lambda paths: cot_review.image_set(
            rev_root, out_ok / "cot_actions.jsonl", paths
        ),
        rev_rec,
    )
    assert "describe" in q_pkt and "posthoc" in q_pkt

    # P0-5: `2C` inter-stage budget gate with `total_tokens`-only usage (`attempts=2`) stops AFTER Stage 1 and BEFORE Stage 2,
    # leaves `total_input_tokens == 0` (`unattributed_tokens == 210`), AND writes `aborted_budget_mid_packet` to `causal_audit.jsonl`!
    pkt_2c_path = tmp_path / "p2c.jsonl"
    pkt_2c_path.write_text(json.dumps(packets[4]) + "\n", encoding="utf-8")
    synth_2c_tot = CausalCotSynthesizer(
        _BatchStubInvoker(total_only=True),
        embodiment_cfg=fa_cfg,
        strategy="2C",
    )
    out_2c_budget = tmp_path / "out_2c_budget"
    b2c_sum = run_batch_cot_synthesis(
        pkt_2c_path,
        out_2c_budget,
        source="fineart",
        synthesizer=synth_2c_tot,
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=1,
        max_total_tokens=240,
    )
    assert b2c_sum["records_synthesized"] == 0
    assert (
        b2c_sum["total_calls"] == 2
    )  # 1 outer Stage-1 call with attempts=2; Stage 2 blocked!
    assert b2c_sum["total_input_tokens"] == 0
    assert b2c_sum["unattributed_tokens"] == 210
    assert b2c_sum["total_tokens"] == 210
    assert b2c_sum["unmetered_calls"] == 0
    assert b2c_sum["usage_metered"] is True
    assert b2c_sum["budget_stopped"] is True
    assert b2c_sum["budget_overrun_tokens"] == 0
    mid_audit_rows = [
        json.loads(line)
        for line in (out_2c_budget / "causal_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert (
        len(mid_audit_rows) == 1
        and mid_audit_rows[0]["status"] == "aborted_budget_mid_packet"
        and mid_audit_rows[0]["unattributed_tokens"] == 210
        and mid_audit_rows[0]["total_tokens"] == 210
        and mid_audit_rows[0]["usage_metered"] is True
    )

    # R3 P1-5 & P0-2 End-to-End: Valid 160x160 RGB PNG start image + explicit `visible_until_frame=55 > confirmed_frame=37`
    # exports canonical JPEG verifiable directly via `cot_review.real_packet()`, AND changing frame-55 pixels has ZERO effect on frame-37 `prior_memory`!
    png_buf = io.BytesIO()
    Image.fromarray(np.full((160, 160, 3), 90, dtype=np.uint8)).save(
        png_buf, format="PNG"
    )
    (img_dir / "start10.png").write_bytes(png_buf.getvalue())
    (img_dir / "quiet19.jpg").write_bytes(_jpeg_bytes(140))
    (img_dir / "quiet28.jpg").write_bytes(_jpeg_bytes(140))
    (img_dir / "quiet37.jpg").write_bytes(_jpeg_bytes(140))
    (img_dir / "future55_a.jpg").write_bytes(_jpeg_bytes(105))
    (img_dir / "future55_b.jpg").write_bytes(_jpeg_bytes(205))

    def _run_paired_vis_leak(tag_sfx: str, f55_rel: str) -> list[dict[str, Any]]:
        class _FrameEchoAutoPrimary:
            backend = "stub_auto"
            mode = "single_call"

            def invoke(self, request: Any) -> InvokeResult:
                # Decode last supplied frame pixel mean so any future-frame leak would show up in `memory_update.text`!
                last_raw = io.BytesIO(
                    __import__("base64").b64decode(request.frames[-1].image_base64)
                )
                mean_px = round(float(np.asarray(Image.open(last_raw)).mean()))
                ans = {
                    "state_before": {
                        "summary": "Holder rests upright on the mat.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 32.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 28.0,
                                "aperture_grade": "widely_open",
                            },
                        },
                        "objects": [
                            {
                                "id": "wooden_holder",
                                "state": "resting upright on table",
                                "held_by": None,
                                "supported_by": "table",
                                "contact_note": None,
                            }
                        ],
                        "relations": ["wooden_holder rests on table"],
                    },
                    "action": {
                        "name": "Release wooden holder",
                        "phase": "physical_interaction",
                        "description": "The right gripper opens and releases the holder onto the table.",
                    },
                    "result": {
                        "summary": "The wooden holder remains upright on the table.",
                        "outcome": "succeeded",
                        "state_changes": ["wooden_holder rests on table"],
                        "transition_reasoning": "Opening the fingers leaves the flat base supported by the table.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": f"Wooden holder settled on table mark_{mean_px}.",
                        },
                    },
                    "object_inventory": {
                        "objects": ["wooden_holder"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
                if request.schema_name.endswith("_auto_probe"):
                    wrapped = {
                        "answer": ans,
                        "probe": {
                            "needs_exploration": True,
                            "ambiguity_reason": "check_settle",
                        },
                    }
                    return InvokeResult(
                        text=json.dumps(wrapped),
                        data=wrapped,
                        usage=TokenUsage(input_tokens=80, output_tokens=30),
                        backend="stub_auto",
                        mode="single_call",
                    )
                return InvokeResult(
                    text=json.dumps(ans),
                    data=ans,
                    usage=TokenUsage(input_tokens=100, output_tokens=40),
                    backend="stub_auto",
                    mode="single_call",
                )

        from wmllm.agent.backends.invoke import AutoEscalatingInvoker

        imgs_map = {
            "10": {"observation.images.cam_high": "imgs/start10.png"},
            "19": {"observation.images.cam_high": "imgs/quiet19.jpg"},
            "28": {"observation.images.cam_high": "imgs/quiet28.jpg"},
            "37": {"observation.images.cam_high": "imgs/quiet37.jpg"},
            "46": {"observation.images.cam_high": f55_rel},
            "55": {"observation.images.cam_high": f55_rel},
        }
        pkts_pair = [
            {
                "source": "fineart",
                "episode_id": 74,
                "group": "fineart:74",
                "action_index": 0,
                "task": "Place holder",
                "start_frame": 10,
                "action_end_frame": 19,
                "confirmed_frame": 19,
                "settle_check_until_frame": 55,
                "visible_until_frame": 55,
                "fps": 30.0,
                "process_frames": [10, 19],
                "grip_start": [32.0, 8.0],
                "grip_end": [32.0, 28.0],
                "grip_delta": [0.0, 20.0],
                "eef_start_mm": [[100.0, 100.0, 120.0], [150.0, -120.0, 130.0]],
                "eef_end_mm": [[100.0, 100.0, 120.0], [152.0, -118.0, 135.0]],
                "images_by_step": imgs_map,
            },
            {
                "source": "fineart",
                "episode_id": 74,
                "group": "fineart:74",
                "action_index": 1,
                "task": "Place holder",
                "start_frame": 37,
                "action_end_frame": 46,
                "confirmed_frame": 46,
                "fps": 30.0,
                "process_frames": [37, 46],
                "grip_start": [32.0, 28.0],
                "grip_end": [32.0, 28.0],
                "grip_delta": [0.0, 0.0],
                "eef_start_mm": [[100.0, 100.0, 120.0], [152.0, -118.0, 135.0]],
                "eef_end_mm": [[100.0, 100.0, 120.0], [152.0, -118.0, 140.0]],
                "images_by_step": imgs_map,
            },
        ]
        p_file = tmp_path / f"pair_{tag_sfx}.jsonl"
        p_file.write_text(
            "\n".join(json.dumps(x) for x in pkts_pair) + "\n", encoding="utf-8"
        )
        o_dir = tmp_path / f"out_pair_{tag_sfx}"
        run_batch_cot_synthesis(
            p_file,
            o_dir,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                AutoEscalatingInvoker(_FrameEchoAutoPrimary(), escalation=None),
                embodiment_cfg=fa_cfg,
                strategy="2A",
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
        )
        rows = [
            json.loads(line)
            for line in (o_dir / "cot_actions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        # Verify PNG start image was transcoded to canonical RGB JPEG and passes `cot_review.real_packet()`!
        rev_png_dir = tmp_path / f"rev_png_{tag_sfx}"
        (rev_png_dir / "images").mkdir(parents=True)
        png_q = cot_review.real_packet(
            rows[0],
            lambda paths: cot_review.image_set(
                rev_png_dir, o_dir / "cot_actions.jsonl", paths
            ),
            {},
        )
        assert "describe" in png_q and "posthoc" in png_q
        return rows

    rows_105 = _run_paired_vis_leak("a", "imgs/future55_a.jpg")
    rows_205 = _run_paired_vis_leak("b", "imgs/future55_b.jpg")
    assert rows_105[0]["result"]["confirmed_frame"] == 37
    assert (
        rows_105[1]["state_before"]["prior_memory"]
        == rows_205[1]["state_before"]["prior_memory"]
    )
    assert "mark_140" in rows_105[1]["state_before"]["prior_memory"][0]["text"]

    # R5 P0-1, P0-2, P0-3 End-to-End Batch Counterexamples:
    # 1) Cross-table `table_000` EP1 & `table_001` EP1 WITHOUT `group` MUST NOT share `prior_memory`,
    #    and unhashable/null malformed packets (`episode_id=[1]`, `episode_id={}`, `group={"id":1}`, `table=["t"]`, `start_frame=None`, `process_frames=[10,None,19]`)
    #    MUST all quarantine pre-call (0 calls) without crashing the batch!
    # 2) Unicode range `frames 10–37` in Packet 0 (`confirmed_frame=19`) is hard-quarantined and never enters Packet 1's `prior_memory`!
    seen_tbl_prompts: list[str] = []

    class _CrossTableStub:
        backend = "stub"
        mode = "single_call"

        def __init__(self, *, leak_en_dash: bool = False) -> None:
            self.leak_en_dash = leak_en_dash
            self.call_idx = 0

        def invoke(self, request: Any) -> InvokeResult:
            self.call_idx += 1
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in request.messages
                if m.get("role") == "user"
            )
            seen_tbl_prompts.append(u_txt)
            mem_txt = (
                "The brush touches the tray at frames 10–37."
                if (self.leak_en_dash and self.call_idx == 1)
                else f"UNIQUE_TABLE_MEM_CALL_{self.call_idx} wooden holder rests on table."
            )
            ans = {
                "state_before": {
                    "summary": "Holder rests upright on the mat.",
                    "grippers": {
                        "left": {
                            "opening_state": "open",
                            "holding": None,
                            "contact_state": "no_contact",
                            "carriage_mm": 32.0,
                            "aperture_grade": "widely_open",
                        },
                        "right": {
                            "opening_state": "open",
                            "holding": None,
                            "contact_state": "no_contact",
                            "carriage_mm": 28.0,
                            "aperture_grade": "widely_open",
                        },
                    },
                    "objects": [
                        {
                            "id": "wooden_holder",
                            "state": "resting upright on table",
                            "held_by": None,
                            "supported_by": "table",
                            "contact_note": None,
                        }
                    ],
                    "relations": ["wooden_holder rests on table"],
                },
                "action": {
                    "name": "Inspect wooden holder",
                    "phase": "goal_directed_transition",
                    "description": "The right arm hovers over the wooden holder.",
                },
                "result": {
                    "summary": "The wooden holder remains upright on the table.",
                    "outcome": "succeeded",
                    "state_changes": ["wooden_holder rests on table"],
                    "transition_reasoning": "No contact occurs while hovering above the table.",
                    "memory_update": {
                        "memory_status": "confirmed",
                        "text": mem_txt,
                    },
                },
                "object_inventory": {
                    "objects": ["wooden_holder"],
                    "supports": ["table"],
                    "ignored_background": [],
                },
            }
            schema_nm = str(getattr(request, "schema_name", "") or "")
            out_payload: dict[str, Any] = (
                {
                    "state_before": ans["state_before"],
                    "object_inventory": ans["object_inventory"],
                }
                if schema_nm.startswith("cot_stage1_pre_state")
                else ans
            )
            if schema_nm.endswith("_auto_probe"):
                out_payload = {
                    "answer": out_payload,
                    "probe": {"needs_exploration": False, "ambiguity_reason": ""},
                }
            return InvokeResult(
                text=json.dumps(out_payload),
                data=out_payload,
                usage=TokenUsage(input_tokens=80, output_tokens=30, total_tokens=110),
                backend="stub",
                mode="single_call",
            )

    clean_t0 = {
        "table": "table_000",
        "episode_id": 1,
        "action_index": 0,
        "task": "Place holder",
        "start_frame": 10,
        "action_end_frame": 19,
        "confirmed_frame": 19,
        "process_frames": [10, 19],
        "grip_start": [32.0, 28.0],
        "grip_end": [32.0, 28.0],
        "grip_delta": [0.0, 0.0],
        "images_by_step": step_imgs,
    }
    clean_t1 = {
        **clean_t0,
        "table": "table_001",
        "episode_id": 1,
        "action_index": 3,
        "start_frame": 28,
        "action_end_frame": 37,
        "confirmed_frame": 37,
        "process_frames": [28, 37],
    }
    malformed_pkts = [
        {**clean_t0, "episode_id": [1]},
        {**clean_t0, "episode_id": {}},
        {**clean_t0, "group": {"id": 1}},
        {**clean_t0, "table": ["table_000"]},
        {**clean_t0, "start_frame": None},
        {**clean_t0, "process_frames": [10, None, 19]},
        clean_t0,
        clean_t1,
    ]
    r5_file = tmp_path / "r5_cross_tbl.jsonl"
    r5_file.write_text(
        "\n".join(json.dumps(x) for x in malformed_pkts) + "\n", encoding="utf-8"
    )
    r5_out = tmp_path / "out_r5_cross_tbl"
    r5_sum = run_batch_cot_synthesis(
        r5_file,
        r5_out,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _CrossTableStub(), embodiment_cfg=fa_cfg, strategy="2A"
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=8,
    )
    assert r5_sum["quarantined_records"] == 6
    assert r5_sum["records_synthesized"] == 2
    assert r5_sum["total_calls"] == 2
    assert len(seen_tbl_prompts) == 2
    assert "UNIQUE_TABLE_MEM_CALL_1" not in seen_tbl_prompts[1]
    r5_exported = [
        json.loads(line)
        for line in (r5_out / "cot_actions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert all(r["state_before"]["prior_memory"] == [] for r in r5_exported)
    assert {r["source"]["group"] for r in r5_exported} == {
        "fineart:table_000:1",
        "fineart:table_001:1",
    }

    # Same episode sequential packets `[10, 19]` -> `[19, 37]` with `frames 10–37` leak attempt in Packet 0:
    seen_tbl_prompts.clear()
    same_ep_pkts = [
        {**clean_t0, "group": "fineart:77", "action_index": 0},
        {
            **clean_t0,
            "group": "fineart:77",
            "action_index": 1,
            "start_frame": 19,
            "action_end_frame": 37,
            "confirmed_frame": 37,
            "process_frames": [19, 37],
        },
    ]
    r5_endash_file = tmp_path / "r5_endash.jsonl"
    r5_endash_file.write_text(
        "\n".join(json.dumps(x) for x in same_ep_pkts) + "\n", encoding="utf-8"
    )
    r5_endash_out = tmp_path / "out_r5_endash"
    r5_endash_sum = run_batch_cot_synthesis(
        r5_endash_file,
        r5_endash_out,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _CrossTableStub(leak_en_dash=True), embodiment_cfg=fa_cfg, strategy="2A"
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=2,
    )
    assert r5_endash_sum["quarantined_records"] == 1
    assert r5_endash_sum["records_synthesized"] == 1
    assert "frames 10–37" not in seen_tbl_prompts[-1]

    # R6 P0-1 & P0-2 End-to-End Batch Counterexamples:
    # 1) Unhashable `record_id` (`["duplicate"]`, `{"id": "001"}`) and duplicate `record_id="ep1"` across `table_000` & `table_001`
    #    with `spot_check_rate=1.0` MUST quarantine pre-call (`0` calls for malformed/duplicate packets) without crashing or running image-less blind checks!
    # 2) Auto-generated IDs across `table_000` & `table_001` with `spot_check_rate=1.0` MUST both receive full boundary images (`[4, 4]`) and populate both audit rows!
    # 3) Oxford-comma multi-frame leak (`frames 10, 15, and 37`) and `memory_update` spoiler (`will drop`) in A01 MUST hard-quarantine A01 and leave A02 `prior_memory == []`!
    spot_img_counts: list[int] = []

    class _R6SpotAndLeakStub(_CrossTableStub):
        def __init__(self, *, mode_tag: str = "normal") -> None:
            super().__init__(leak_en_dash=False)
            self.mode_tag = mode_tag

        def invoke(self, request: Any) -> InvokeResult:
            if request.schema_name == "blind_spot_check_v1":
                spot_img_counts.append(len(request.frames))
                assert len(request.frames) > 0
                s_data = {
                    "verdict": "consistent",
                    "observed_summary": "Object remains upright on mat.",
                    "uncertainty_note": None,
                }
                return InvokeResult(
                    text=json.dumps(s_data),
                    data=s_data,
                    usage=TokenUsage(
                        input_tokens=40, output_tokens=15, total_tokens=55
                    ),
                    backend="stub",
                    mode="single_call",
                )
            res = super().invoke(request)
            if self.mode_tag == "oxford_comma" and self.call_idx == 1:
                patched = copy.deepcopy(res.data)
                patched["result"]["memory_update"]["text"] = (
                    "The brush touches the tray at frames 10, 15, and 37."
                )
                return InvokeResult(
                    text=json.dumps(patched),
                    data=patched,
                    usage=res.usage,
                    backend="stub",
                    mode="single_call",
                )
            if self.mode_tag == "will_spoiler" and self.call_idx == 1:
                patched = copy.deepcopy(res.data)
                patched["result"]["memory_update"]["text"] = (
                    "The brush touches the tray at frame 10. The gripper will drop the brush."
                )
                return InvokeResult(
                    text=json.dumps(patched),
                    data=patched,
                    usage=res.usage,
                    backend="stub",
                    mode="single_call",
                )
            return res

    r6_rid_pkts = [
        {**clean_t0, "record_id": ["duplicate"]},
        {**clean_t0, "record_id": {"id": "001"}},
        {**clean_t0, "record_id": "foo\u007f"},
        {**clean_t0, "record_id": "foo\u200b"},
        {**clean_t0, "record_id": "ep1"},
        {**clean_t1, "record_id": "ep1"},
    ]
    # Also prepend raw JSON line with unpaired UTF-16 surrogates (`\ud800`, `\udfff`) to verify 0 crashes on both `spot_check_rate=0.0` and `1.0`!
    surrogate_line_a = json.dumps(clean_t0)[:-1] + ', "record_id": "foo\\ud800"}'
    surrogate_line_b = json.dumps(clean_t0)[:-1] + ', "record_id": "foo\\udfff"}'
    r6_rid_file = tmp_path / "r6_rid.jsonl"
    r6_rid_file.write_text(
        "\n".join(
            [surrogate_line_a, surrogate_line_b] + [json.dumps(x) for x in r6_rid_pkts]
        )
        + "\n",
        encoding="utf-8",
    )
    for sc_idx, sc_rate in enumerate((0.0, 1.0)):
        spot_img_counts.clear()
        r6_rid_out = tmp_path / f"out_r6_rid_{sc_idx}"
        r6_rid_sum = run_batch_cot_synthesis(
            r6_rid_file,
            r6_rid_out,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                _R6SpotAndLeakStub(), embodiment_cfg=fa_cfg, strategy="2A"
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=8,
            spot_check_rate=sc_rate,
        )
        assert r6_rid_sum["quarantined_records"] == 7
        assert r6_rid_sum["records_synthesized"] == 1
        assert r6_rid_sum["blind_spot_checked_records"] == (1 if sc_rate > 0 else 0)
        if sc_rate > 0:
            assert spot_img_counts == [4]

    # Both auto-ID cross-table records spot-checked with 4 boundary frames each and 2 audited verdicts
    r6_auto_id_file = tmp_path / "r6_auto_id.jsonl"
    r6_auto_id_file.write_text(
        "\n".join(json.dumps(x) for x in (clean_t0, clean_t1)) + "\n",
        encoding="utf-8",
    )
    spot_img_counts.clear()
    r6_auto_out = tmp_path / "out_r6_auto_id"
    r6_auto_sum = run_batch_cot_synthesis(
        r6_auto_id_file,
        r6_auto_out,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _R6SpotAndLeakStub(), embodiment_cfg=fa_cfg, strategy="2A"
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=2,
        spot_check_rate=1.0,
    )
    assert r6_auto_sum["records_synthesized"] == 2
    assert r6_auto_sum["blind_spot_checked_records"] == 2
    assert spot_img_counts == [4, 4]
    r6_auto_audits = [
        json.loads(line)
        for line in (r6_auto_out / "causal_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert (
        sum(
            1
            for a in r6_auto_audits
            if a.get("blind_spot_check_verdict") == "consistent"
        )
        == 2
    )

    for leak_tag in ("oxford_comma", "will_spoiler"):
        seen_tbl_prompts.clear()
        r6_leak_out = tmp_path / f"out_r6_{leak_tag}"
        r6_leak_sum = run_batch_cot_synthesis(
            r5_endash_file,
            r6_leak_out,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                _R6SpotAndLeakStub(mode_tag=leak_tag),
                embodiment_cfg=fa_cfg,
                strategy="2A",
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
        )
        assert r6_leak_sum["quarantined_records"] == 1
        assert r6_leak_sum["records_synthesized"] == 1
        r6_leak_rows = [
            json.loads(line)
            for line in (r6_leak_out / "cot_actions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert r6_leak_rows[0]["state_before"]["prior_memory"] == []

    # Round-8 paired batch checks:
    # 1) Valid `path` + empty/whitespace `image_base64` in `run_blind_spot_check()` rejected with 0 calls, while valid `path` alone sends non-empty base64!
    valid_jpg_file = tmp_path / "valid_spot.jpg"
    valid_jpg_file.write_bytes(_jpeg_bytes(120, (24, 24)))
    sent_b64_lengths: list[list[int]] = []

    class _SpotCaptureStub:
        backend = "spot_cap"
        mode = "single_call"

        def invoke(self, req: Any) -> InvokeResult:
            sent_b64_lengths.append([len(f.image_base64 or "") for f in req.frames])
            ans = {
                "verdict": "consistent",
                "observed_summary": "Object position verified across views.",
                "uncertainty_note": None,
            }
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=50, output_tokens=15, total_tokens=65),
                backend="spot_cap",
                mode="single_call",
            )

    from wmllm.dataset.cot.synthesis import (
        MissingVisualEvidenceError,
        run_blind_spot_check,
    )

    sample_spot_rec = r6_leak_rows[0]
    sf0 = int(sample_spot_rec["state_before"]["frame"])
    cf0 = int(sample_spot_rec["result"]["confirmed_frame"])
    ok_path_cf = CameraFrame(camera="cam", path=str(valid_jpg_file), image_base64=None)
    run_blind_spot_check(
        sample_spot_rec,
        {sf0: [ok_path_cf], cf0: [ok_path_cf]},
        reviewer=_SpotCaptureStub(),
    )
    assert len(sent_b64_lengths) == 1 and all(n > 100 for n in sent_b64_lengths[0])
    sent_b64_lengths.clear()
    for bad_dual_cf in (
        CameraFrame(camera="cam", path=str(valid_jpg_file), image_base64=""),
        CameraFrame(camera="cam", path=str(valid_jpg_file), image_base64="   "),
    ):
        with pytest.raises(MissingVisualEvidenceError):
            run_blind_spot_check(
                sample_spot_rec,
                {sf0: [ok_path_cf], cf0: [bad_dual_cf]},
                reviewer=_SpotCaptureStub(),
            )
    assert sent_b64_lengths == []

    # 2) Trailing `\u0085` / `\u001c` quarantined pre-call with 0 calls, AND every output JSONL parses cleanly line-by-line via `.splitlines()`!
    ctrl_pkts_file = tmp_path / "r8_ctrl.jsonl"
    ctrl_pkts_file.write_text(
        "\n".join(
            json.dumps(x)
            for x in (
                {**clean_t0, "group": "foo\u0085"},
                {**clean_t0, "task": "foo\u0085"},
                {**clean_t0, "group": "foo\u001c"},
                {**clean_t0, "task": "foo\u001c"},
                {**clean_t1, "group": "  fineart:clean  "},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    r8_ctrl_out = tmp_path / "out_r8_ctrl"
    r8_ctrl_sum = run_batch_cot_synthesis(
        ctrl_pkts_file,
        r8_ctrl_out,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _R6SpotAndLeakStub(), embodiment_cfg=fa_cfg, strategy="2A"
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=5,
    )
    assert r8_ctrl_sum["quarantined_records"] == 4
    assert r8_ctrl_sum["records_synthesized"] == 1
    assert r8_ctrl_sum["total_calls"] == 1
    for jf in ("cot_actions.jsonl", "causal_audit.jsonl", "quarantine.jsonl"):
        lines = (r8_ctrl_out / jf).read_text(encoding="utf-8").splitlines()
        parsed_rows = [json.loads(ln) for ln in lines if ln.strip()]
        assert len(parsed_rows) >= 1

    # 3) Two-packet `2C` batch with 5,000 token budget where call #3 raises `InvalidUsageError` (`1.25`, `[]`, `"unknown"`):
    #    MUST stop budget safely, record `total_calls == 3`, and preserve & write packet 1 (`records_synthesized == 1`) + all audit/SHA256 files!
    class _ThirdCallInvalidUsageStub(_R6SpotAndLeakStub):
        def __init__(self, bad_val: Any) -> None:
            super().__init__()
            self._bad_val = bad_val
            self._calls = 0

        def invoke(self, req: Any) -> InvokeResult:
            self._calls += 1
            if self._calls == 3:
                from wmllm.agent.backends.invoke import _usage_aliased_opt_int

                _usage_aliased_opt_int(
                    {
                        "prompt_tokens": 100,
                        "promptTokens": self._bad_val,
                    },
                    ("prompt_tokens", "promptTokens"),
                    invalid_box=[False],
                    field="prompt_tokens",
                )
            return super().invoke(req)

    for idx_bad_u, bad_alias_val in enumerate((1.25, [], "unknown")):
        r8_u_out = tmp_path / f"out_r8_bad_u_{idx_bad_u}"
        r8_u_sum = run_batch_cot_synthesis(
            r6_auto_id_file,
            r8_u_out,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                _ThirdCallInvalidUsageStub(bad_alias_val),
                embodiment_cfg=fa_cfg,
                strategy="2C",
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
            max_total_tokens=5000,
        )
        assert r8_u_sum["total_calls"] == 3
        assert r8_u_sum["budget_stopped"] is True
        assert r8_u_sum["usage_metered"] is False
        assert r8_u_sum["records_synthesized"] == 1
        assert (r8_u_out / "cot_actions.jsonl").is_file()
        assert (r8_u_out / "causal_audit.jsonl").is_file()
        assert (r8_u_out / "quarantine.jsonl").is_file()
        assert (r8_u_out / "summary.json").is_file()
        assert (r8_u_out / "SHA256SUMS").is_file()
        u_saved = [
            json.loads(ln)
            for ln in (r8_u_out / "cot_actions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        u_audits = [
            json.loads(ln)
            for ln in (r8_u_out / "causal_audit.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(u_saved) == 1
        assert len(u_audits) == 2
        assert u_audits[0]["status"] == "accepted"
        assert u_audits[1]["status"] == "aborted_budget_mid_packet"
        assert u_audits[1]["calls"] == 1
        assert u_audits[1]["usage_metered"] is False
        assert (
            r6_auto_audits[0]["record_id"] and len(r6_auto_audits[0]["record_id"]) == 24
        )
        assert (
            r6_auto_audits[1]["record_id"] and len(r6_auto_audits[1]["record_id"]) == 24
        )
        assert r6_auto_audits[0]["record_id"] != r6_auto_audits[1]["record_id"]
        assert u_saved[0]["record_id"] == r6_auto_audits[0]["record_id"]
        assert u_audits[0]["record_id"] == r6_auto_audits[0]["record_id"]
        assert u_audits[1]["record_id"] == r6_auto_audits[1]["record_id"]
        assert u_saved[0]["source"]["episode_id"] == clean_t0["episode_id"]
        assert (
            u_audits[0]["group"]
            == f"fineart:{clean_t0['table']}:{clean_t0['episode_id']}"
        )
        assert (
            u_audits[1]["group"]
            == f"fineart:{clean_t1['table']}:{clean_t1['episode_id']}"
        )
        from wmllm.dataset.cot.motion import file_sha256

        sha_lines = [
            ln.strip()
            for ln in (r8_u_out / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(sha_lines) >= 4
        manifest_paths: list[str] = []
        for sha_ln in sha_lines:
            exp_h, rel_f = sha_ln.split("  ", 1)
            manifest_paths.append(rel_f)
            assert file_sha256(r8_u_out / rel_f) == exp_h
        assert len(manifest_paths) == len(set(manifest_paths))
        actual_files = {
            p.relative_to(r8_u_out).as_posix()
            for p in r8_u_out.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS"
        }
        assert set(manifest_paths) == actual_files

    # Round-12 paired formal batch regressions:
    # A) Sequential two-action `2C + Auto` batch (`A01 [10..19]` -> `A02 [19..37]`):
    #    - `10帧—约30帧` / `10—约30帧` / `10帧-约30帧` / `10帧~约30帧` in A01 (`confirmed_frame=19`) MUST hard-quarantine A01,
    #      leak into 0/4 A02 requests, and leave exported A02 `prior_memory == []`!
    #    - Paired duration ranges `接触持续 180 到 200 帧，第15帧烛台滑落。` and `接触持续 180 帧到 200 帧，第15帧烛台滑落。` (`15 <= 19`)
    #      MUST accept A01, appear in 4/4 A02 requests, and export both records!
    from wmllm.agent.backends.invoke import AutoEscalatingInvoker

    r12_a02_prompts: list[str] = []

    class _R12PairedMemAutoPrimary:
        backend = "stub_r12"
        mode = "single_call"

        def __init__(self, a01_mem_text: str) -> None:
            self._a01_mem_text = a01_mem_text

        def invoke(self, req: Any) -> InvokeResult:
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in req.messages
                if m.get("role") == "user"
            )
            is_a02 = (
                '"start_frame": 19' in u_txt
                or "frame=19" in u_txt
                and "frame=10" not in u_txt
            )
            if is_a02:
                r12_a02_prompts.append(u_txt)
            if req.schema_name.startswith("cot_stage1_pre_state"):
                ans: dict[str, Any] = {
                    "state_before": {
                        "summary": "Holder rests upright on the mat.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 32.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 28.0,
                                "aperture_grade": "widely_open",
                            },
                        },
                        "objects": [
                            {
                                "id": "wooden_holder",
                                "state": "resting upright on table",
                                "held_by": None,
                                "supported_by": "table",
                                "contact_note": None,
                            }
                        ],
                        "relations": ["wooden_holder rests on table"],
                    },
                    "object_inventory": {
                        "objects": ["wooden_holder"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
            else:
                ans = {
                    "state_before": {
                        "summary": "Holder rests upright on the mat.",
                        "grippers": {
                            "left": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 32.0,
                                "aperture_grade": "widely_open",
                            },
                            "right": {
                                "opening_state": "open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 28.0,
                                "aperture_grade": "widely_open",
                            },
                        },
                        "objects": [
                            {
                                "id": "wooden_holder",
                                "state": "resting upright on table",
                                "held_by": None,
                                "supported_by": "table",
                                "contact_note": None,
                            }
                        ],
                        "relations": ["wooden_holder rests on table"],
                    },
                    "action": {
                        "name": "Inspect wooden holder",
                        "phase": "goal_directed_transition",
                        "description": "The right arm hovers over the wooden holder.",
                    },
                    "result": {
                        "summary": "The wooden holder remains upright on the table.",
                        "outcome": "succeeded",
                        "state_changes": ["wooden_holder rests on table"],
                        "transition_reasoning": "No contact occurs while hovering above the table.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": (
                                "A02_CLEAN_MEM wooden holder remains upright."
                                if is_a02
                                else self._a01_mem_text
                            ),
                        },
                    },
                    "object_inventory": {
                        "objects": ["wooden_holder"],
                        "supports": ["table"],
                        "ignored_background": [],
                    },
                }
            if req.schema_name.endswith("_auto_probe"):
                wrapped = {
                    "answer": ans,
                    "probe": {
                        "needs_exploration": True,
                        "ambiguity_reason": "verify_four_hops",
                    },
                }
                return InvokeResult(
                    text=json.dumps(wrapped),
                    data=wrapped,
                    usage=TokenUsage(
                        input_tokens=80, output_tokens=30, total_tokens=110
                    ),
                    backend="stub_r12",
                    mode="single_call",
                )
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=90, output_tokens=35, total_tokens=125),
                backend="stub_r12",
                mode="single_call",
            )

    for idx_taint, tainted_a01_mem in enumerate(
        (
            "R12_TAINT_MEM 接触持续约5帧，烛台在15—约30帧之间滑落。",
            "R12_TAINT_MEM 接触持续约5帧，烛台在15帧—约30帧之间滑落。",
            "R12_TAINT_MEM 接触持续约5帧，烛台在15帧—大 约30帧一直移动。",
            "R12_TAINT_MEM 接触持续约5帧，烛台在15帧-约30帧一直移动。",
            "R12_TAINT_MEM 接触持续约5帧，烛台在15帧~约30帧一直移动。",
            "R12_TAINT_MEM 接触持续约5帧，约15帧—30帧之间，烛台滑落。",
            "R12_TAINT_MEM 烛台滑落的帧号范围为约15帧至30帧。",
            "R12_TAINT_MEM 烛台滑落的帧号范围约为15至30。",
            "R12_TAINT_MEM 烛台滑落的帧号范围在15到30之间。",
            "R12_TAINT_MEM 烛台滑落的帧号区间约为15—30。",
            "R12_TAINT_MEM 烛台滑落的帧号范围从15开始，到30结束。",
            "R12_TAINT_MEM 烛台滑落的帧号范围下限为15，上限为30。",
            "R12_TAINT_MEM 烛台接触和滑落的帧号分别为15，30。",
            "R12_TAINT_MEM 烛台接触和滑落的帧号分别为[15, 30]。",
            "R12_TAINT_MEM 烛台接触和滑落的帧号分别为（15, 30）。",
            "R12_TAINT_MEM 烛台接触和滑落的帧号分别为(15, 30)。",
            "R12_TAINT_MEM 烛台接触和滑落的帧号分别为15，30左右。",
            "R12_TAINT_MEM 烛台接触和滑落的帧号分别为15（接触），30（滑落）。",
            "R12_TAINT_MEM 烛台接触、倾斜和滑落的帧号分别为15，30和35。",
            "R12_TAINT_MEM 右夹爪在帧号30处张开。",
            "R12_TAINT_MEM 右夹爪在帧号30张开。",
            "R12_TAINT_MEM 右夹爪在帧号30升起。",
            "R12_TAINT_MEM 左夹爪在帧号30把烛台放下。",
            "R12_TAINT_MEM 烛台在帧号30只剩底边接触桌面。",
            "R12_TAINT_MEM 帧号列表为[15（第一次接触）, 30（第二次接触）]。",
            "R12_TAINT_MEM 帧号列表为[15（第1次接触）, 30（第2次接触）]。",
            "R12_TAINT_MEM 烛台接触和滑落的帧号分别为15（0.50秒），30（1.00秒）。",
            "R12_TAINT_MEM 烛台接触和滑落的帧号分别为15（0.50 s）和30（1.00 s）。",
            "R12_TAINT_MEM 帧号范围从15（0.50秒）到30（1.00秒）。",
            "R12_TAINT_MEM 帧号分别为15（接触，0.50秒），30（滑落，1.00秒）。",
            "R12_TAINT_MEM 帧号列表为[15（00:00:00）, 30（00:00:01）]。",
            "R12_TAINT_MEM 帧号列表为[15（与1号烛台接触）, 30（与2号烛台接触）]。",
            "R12_TAINT_MEM 帧号列表为[15（第1处接触）, 30（第2处接触）]。",
            "R12_TAINT_MEM 帧号列表为[15（握持力2 N）, 30（握持力3 N）]。",
            "R12_TAINT_MEM 帧号分别为15（接触），17（倾斜），30回落到桌面。",
            "R12_TAINT_MEM 帧号分别为15，17，最后一个是30。",
            "R12_TAINT_MEM 帧号列表为[15, 17, 约为30]。",
            "R12_TAINT_MEM 帧号列表为[15, 17, 待核实]。",
            "R12_TAINT_MEM Frames are 15, 17, and approximately 30.",
            "R12_TAINT_MEM Frames are 15, 17, and unknown.",
            "R12_TAINT_MEM Frames are 15, 17, and ~30.",
            "R12_TAINT_MEM Frames are 15, 17, and ≈30.",
            "R12_TAINT_MEM Frames are 15, 17, and the last is 30.",
            "R12_TAINT_MEM 帧号列表为[15,17,第3项为30]。",
            "R12_TAINT_MEM 帧号列表为[15,17,≈30]。",
            "R12_TAINT_MEM 帧号列表为[15,17,释放：30]。",
            "R12_TAINT_MEM 帧号分别为15，17，约在30。",
            "R12_TAINT_MEM 帧号为15（另见f00030）。",
            "R12_TAINT_MEM 帧号为15（参见frame 30）。",
            "R12_TAINT_MEM 帧号为15（或30，待核实）。",
            "R12_TAINT_MEM 帧号为15（或30左右）。",
            "R12_TAINT_MEM 帧号范围为[15至待核实]。",
            "R12_TAINT_MEM Frame range: [15–unknown].",
            "R12_TAINT_MEM 帧号列表为[15,17,第3项待核实]。",
            "R12_TAINT_MEM 帧号列表为[15,17,待核实（物体2）]。",
            "R12_TAINT_MEM 帧号为15（帧号列表为[15,17,待核实]）。",
            "R12_TAINT_MEM 帧号为[15,17,释放：30]。",
            "R12_TAINT_MEM 帧号为[15,17,第3项为30]。",
            "R12_TAINT_MEM 帧号为[15,17,待核实]。",
            "R12_TAINT_MEM 帧号为15（或17，待核实，另见第30帧）。",
            "R12_TAINT_MEM 帧号为15（或17，待核实，帧号范围为[15至待核实]）。",
            "R12_TAINT_MEM 帧号为15（参见frame30）。",
            "R12_TAINT_MEM 帧号为15（或约30）。",
            "R12_TAINT_MEM 帧号列表为[15,17,待确认 （物体2）]。",
            "R12_TAINT_MEM 帧号列表为[15,17,待确认【物体2】]。",
            "R12_TAINT_MEM Frames are 15, 17, and ?.",
            "R12_TAINT_MEM 帧号[15,17,释放：30]。",
            "R12_TAINT_MEM 帧号【15，17，30】。",
            "R12_TAINT_MEM 帧号[15,17,待核实]。",
            "R12_TAINT_MEM 帧号为15（或17至30）。",
            "R12_TAINT_MEM 帧号为15（或17、30）。",
            "R12_TAINT_MEM 帧号为15（或17至待核实）。",
            "R12_TAINT_MEM 帧号为15（或17至？）。",
            "R12_TAINT_MEM 帧号为15，17，释放：30。",
            "R12_TAINT_MEM 帧号为15，17，？",
            "R12_TAINT_MEM 帧号为15，17，待核实。",
            "R12_TAINT_MEM 空间坐标为[15,17,18]。",
            "R12_TAINT_MEM 帧号为15（或者30）。",
            "R12_TAINT_MEM 帧号为15（或17或30）。",
            "R12_TAINT_MEM 帧号为[15,17]（或30）。",
            "R12_TAINT_MEM 帧号为15（接触）（或30）。",
            "R12_TAINT_MEM 帧号为15（或17，释放：待核实）。",
            "R12_TAINT_MEM 帧号为15，17，释放：30；物体稳定。",
            "R12_TAINT_MEM 帧号为15，17，释放：30已确认。",
            "R12_TAINT_MEM Frames 15, 17, release: 30.",
            "R12_TAINT_MEM 空间坐标分别为[15,17,18]。",
            "R12_TAINT_MEM 空间坐标列表为[15,17,18]。",
            "R12_TAINT_MEM 目标帧号为[15,30]。",
            "R12_TAINT_MEM 候选帧为[15,30]。",
            "R12_TAINT_MEM 物体编号为2，帧号为[15,30]。",
            "R12_TAINT_MEM object_id=2, Frames: [15, 30].",
            "R12_TAINT_MEM 帧号为[15,17]，释放：30。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：待核实。",
            "R12_TAINT_MEM 帧号为[15（空间坐标为[1,2,3]）,17,18]。",
            "R12_TAINT_MEM 在[15,30,17]帧检查接触。",
            "R12_TAINT_MEM 检查第[15,17,待核实]帧。",
            "R12_TAINT_MEM 检查第[15,17,？]帧。",
            "R12_TAINT_MEM 帧号为15，17或者？",
            "R12_TAINT_MEM 帧号为15，17，释放：18或者？",
            "R12_TAINT_MEM 帧号为15，17；？",
            "R12_TAINT_MEM Frames 15, 17; ?",
            "R12_TAINT_MEM 帧号为：[15,30]。",
            "R12_TAINT_MEM 检查第[15,17（或30）]帧。",
            "R12_TAINT_MEM 检查第[15,17（或者？）]帧。",
            "R12_TAINT_MEM 第[15,17]帧或者",
            "R12_TAINT_MEM 帧号为[15,17]，释放：[18,30]。",
            "R12_TAINT_MEM 第[15,17]帧、释放：30。",
            "R12_TAINT_MEM Frames 15, , 17.",
            "R12_TAINT_MEM 帧号为15，17，释放：",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2，释放：30。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：18时烛台和托盘接触，确认：30。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：18时烛台和托盘接触，确认：待核实。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：[16,18]或30。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：[16,18]、确认：30。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：[16,18]或者？",
            "R12_TAINT_MEM 帧号为[15,17]，释放：[16,18]、确认：",
            "R12_TAINT_MEM 帧号为[15,17]时烛台和托盘接触，确认：30。",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2，释放：18（或30）。",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2，释放：18，30。",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2，释放：[16,18]（或30）。",
            "R12_TAINT_MEM 检查第[15,17（或）]帧。",
            "R12_TAINT_MEM 请检查第[]帧是否接触。",
            "R12_TAINT_MEM Frames [15,17], gripper XYZ: [1,2,3].",
            "R12_TAINT_MEM Frames [15,17], gripper pose: [1,2,3].",
            "R12_TAINT_MEM Frames [15,17], translation: [1,2,3].",
            "R12_TAINT_MEM 帧号为[15,17]，夹爪XYZ：[1,2,3]。",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2、释放：30。",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2以及释放：30。",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2、释放：[16,30]。",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2、释放：待核实。",
            "R12_TAINT_MEM 帧号为[15,17]时烛台和托盘接触、确认：30。",
            "R12_TAINT_MEM Frames [15,17], pressure: 200 and release: 30.",
            "R12_TAINT_MEM 帧号为[15,17]（或[16,30]）。",
            "R12_TAINT_MEM Frames [15,17] (or [16,30]).",
            "R12_TAINT_MEM 检查第[15,17（或[16,30]）]帧。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：[16,18]（或[]）。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：[16,18]（或[16,待核实]）。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：[16,18]（或[17,]）。",
            "R12_TAINT_MEM Gripper XYZ in the base frame: [1,2,3].",
            "R12_TAINT_MEM The gripper position in the robot frame is [12,14,15].",
            "R12_TAINT_MEM Position in the world frame: [1,2,3].",
            "R12_TAINT_MEM Frames [15,17], gripper XYZ in the base frame: [1,2,3].",
            "R12_TAINT_MEM 帧号为[15,17]，夹爪XYZ：[1，2，3]。",
            "R12_TAINT_MEM 帧号为[15,17]，夹爪XYZ：（1,2,3）。",
            "R12_TAINT_MEM Frames [15,17] through 30.",
            "R12_TAINT_MEM Frames [15,17] to 30.",
            "R12_TAINT_MEM Frames [15,17]–30.",
            "R12_TAINT_MEM In wrist camera frame #30, the holder falls.",
            "R12_TAINT_MEM The holder falls in camera frame number 30.",
            "R12_TAINT_MEM The holder falls in camera frames 18 through 30.",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2，释放：16、[18,30]。",
            "R12_TAINT_MEM Frames [15,17], pressure: 200, release: 16 and [17,30].",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2，释放：16至。",
            "R12_TAINT_MEM Frames [15,17], pressure: 200, release: 16 through.",
            "R12_TAINT_MEM 帧号为[15,17]（或约[16,30]）。",
            "R12_TAINT_MEM 帧号为[15,17]（或约[16,待核实]）。",
            "R12_TAINT_MEM 帧号为[15,17]（或约[]）。",
            "R12_TAINT_MEM 帧号为[15,17]，释放：约[16,30]。",
            "R12_TAINT_MEM Frames [15,17] (or approximately [16,30]).",
            "R12_TAINT_MEM Frames [15,17] (through 30).",
            "R12_TAINT_MEM Frames [15,17] (thru 30).",
            "R12_TAINT_MEM Frames [15,17] (or [16,17] (through 30)).",
            "R12_TAINT_MEM Gripper XYZ in the camera optical frame: [1,2,3].",
            "R12_TAINT_MEM Gripper XYZ in the robot's frame: [1,2,3].",
            "R12_TAINT_MEM Frames [15,17], position in the robot's frame: [1,2,3].",
            "R12_TAINT_MEM 夹爪XYZ：［1，2，3］。",
            "R12_TAINT_MEM The gripper position changes in video frame 30.",
            "R12_TAINT_MEM The gripper changes position from frame 15 to frame 30.",
            "R12_TAINT_MEM Gripper XYZ, camera frame: [1,2,3].",
            "R12_TAINT_MEM Gripper XYZ in the camera frame: [+1,2,3].",
            "R12_TAINT_MEM Gripper XYZ in the camera frame: [−1,2,3].",
            "R12_TAINT_MEM Frames [15,17], release: approximately [16,30].",
            "R12_TAINT_MEM Frames [15,17], release: approximately [16,unknown].",
            "R12_TAINT_MEM Frames [15,17], release: approximately [].",
            "R12_TAINT_MEM Frames [15,17], pressure: 200 and release: approximately [16,30].",
            "R12_TAINT_MEM Frames [15,17] (or release: approximately [16,30]).",
            "R12_TAINT_MEM Frames [15,17], release: 16 and approximately (17,30).",
            "R12_TAINT_MEM 帧号为[15,17]，释放：16、约（17，30）。",
            "R12_TAINT_MEM Frames [15,17], pressure: 200, release: approximately TBD.",
            "R12_TAINT_MEM Frames [15,17], pressure: 200 and release: approximately TBD.",
            "R12_TAINT_MEM 帧号为[15,17]，物体编号为2，释放：≈待核实。",
            "R12_TAINT_MEM Frames [15,17] to approximately (30).",
            "R12_TAINT_MEM The holder falls in video keyframe #30.",
            "R12_TAINT_MEM Video window frame #30 shows the holder falling.",
            "R12_TAINT_MEM Gripper XYZ in the camera frame: [+.1,−.2,.3].",
            "R12_TAINT_MEM Gripper XYZ in the camera frame: [1.2e－3,−2e＋2,3.5].",
            "R12_TAINT_MEM 第12、14帧，释放：约[15,30]。",
            "R12_TAINT_MEM 第12、14帧，释放：约[15,未知]。",
            "R12_TAINT_MEM 第12、14帧，释放：约[]。",
            "R12_TAINT_MEM 第12、14帧，物体编号为2，释放：≈待核实。",
            "R12_TAINT_MEM 第12、14帧，释放：15、约（16，30）。",
            "R12_TAINT_MEM 帧号为[12,14]，释放：[15〜30]。",
            "R12_TAINT_MEM 帧号为[12,14]，释放：15〜约（16，30）。",
            "R12_TAINT_MEM 帧号为[12,14]，释放：15〜待核实。",
            "R12_TAINT_MEM 第12、14帧，释放：15帧〜30。",
            "R12_TAINT_MEM 第12、14帧，释放：约[15帧〜30]。",
            "R12_TAINT_MEM 第12、14帧，释放：15帧〜待核实。",
            "R12_TAINT_MEM 第12、14帧，释放：15帧〜约（16，30）。",
            "R12_TAINT_MEM 第12、14帧，释放：第15帧至30。",
            "R12_TAINT_MEM 第12、14帧，释放：第15帧至待核实。",
            "R12_TAINT_MEM See frames [12,14] to confirm contact; release: [15,30].",
            "R12_TAINT_MEM See frames [12,14] to confirm contact; release: [15,unknown].",
            "R12_TAINT_MEM The release keyframe is No. 30.",
            "R12_TAINT_MEM The video window frame is number 30.",
            "R12_TAINT_MEM In this video, the window frame is #30.",
            "R12_TAINT_MEM 第12帧时夹爪闭合，随后在第15帧至待核实。",
            "R12_TAINT_MEM 第12帧发生接触，物体在第15帧至30持续滑动，释放：第18帧。",
            "R12_TAINT_MEM 第12帧发生接触，物体在第15帧至待核实，释放：第18帧。",
            "R12_TAINT_MEM The release keyframe is numbered 30.",
            "R12_TAINT_MEM The holder is visible from frame 12 until 30.",
            "R12_TAINT_MEM See frames [12,14] to confirm contact; release: No. 15 until No. 30.",
            "R12_TAINT_MEM See frames [12,14] to confirm contact; release: No. TBD.",
            "R12_TAINT_MEM The release keyframe is No. 15 or No. TBD.",
            "R12_TAINT_MEM The release keyframe is numbered TBD.",
            "R12_TAINT_MEM 第12、14帧，释放：frame 30。",
            "R12_TAINT_MEM 第12、14帧，释放：F0015 to frame 30。",
            "R12_TAINT_MEM 第12、14帧，释放：No. 15 until No. TBD。",
            "R12_TAINT_MEM 第12、14帧，在未知帧发生接触。",
            "R12_TAINT_MEM The holder is visible in frame 14, in an unknown frame.",
            "R12_TAINT_MEM The holder is visible from frame No. 12 up to No. 30.",
            "R12_TAINT_MEM The holder is visible from frame 12 up until 30.",
            "R12_TAINT_MEM See frames [12,14] to confirm contact; release: No. 15 up to No. 30.",
            "R12_TAINT_MEM 第12帧发生接触，物体从第15帧直至30持续滑动，释放：第18帧。",
            "R12_TAINT_MEM 第12帧发生接触，物体从第15帧直至待核实，释放：第18帧。",
            "R12_TAINT_MEM The release keyframe, numbered 30, shows contact.",
            "R12_TAINT_MEM The release keyframe has been numbered 30.",
            "R12_TAINT_MEM The release keyframe is now numbered 30.",
            "R12_TAINT_MEM The release keyframe is numbered TBD due to occlusion.",
            "R12_TAINT_MEM The release keyframe is No. 15 or No. TBD due to occlusion.",
            "R12_TAINT_MEM See frames [12,14] to confirm contact; release: No. TBD due to occlusion.",
            "R12_TAINT_MEM The release keyframe is No. 15 or No. ?",
            "R12_TAINT_MEM The release keyframe is numbered ?.",
            "R12_TAINT_MEM The release keyframe, now numbered 30, shows contact.",
            "R12_TAINT_MEM The release keyframe, which is numbered 30, shows contact.",
            "R12_TAINT_MEM The release keyframe, which has been numbered 30, shows contact.",
            "R12_TAINT_MEM The release keyframe, now numbered TBD, shows contact.",
            "R12_TAINT_MEM The release keyframe, currently numbered TBD, shows contact.",
            "R12_TAINT_MEM The release keyframe, which is numbered TBD, shows contact.",
            "R12_TAINT_MEM The holder is visible from frame 12 up through 30.",
            "R12_TAINT_MEM 从第15帧开始直至30均可见。",
            "R12_TAINT_MEM 从第15帧开始到30均可见。",
            "R12_TAINT_MEM 从第15帧起至30仍可见。",
            "R12_TAINT_MEM 从第15帧开始直至待核实。",
            "R12_TAINT_MEM The release keyframe that is numbered 30 shows contact.",
            "R12_TAINT_MEM The release keyframe which has been numbered 30 shows contact.",
            "R12_TAINT_MEM The release keyframe that is numbered TBD shows contact.",
            "R12_TAINT_MEM The release keyframe, which was previously numbered 30, shows contact.",
            "R12_TAINT_MEM The release keyframe, now numbered No. 30, shows contact.",
            "R12_TAINT_MEM 从第15帧开始，直到约30为止，夹爪都没有移动。",
            "R12_TAINT_MEM 从第15帧开始直至待核实为止。",
            "R12_TAINT_MEM The release keyframe that is numbered [30] shows contact.",
            "R12_TAINT_MEM The release keyframe that is numbered [TBD] shows contact.",
            "R12_TAINT_MEM The release keyframe, now numbered No. [30], shows contact.",
            "R12_TAINT_MEM The release keyframes that are numbered [15, 30] show contact.",
            "R12_TAINT_MEM The release keyframe that is numbered: No. 30 shows contact.",
            "R12_TAINT_MEM The release keyframe that is numbered: No. TBD shows contact.",
            "R12_TAINT_MEM The release keyframe whose number is 30 shows contact.",
            "R12_TAINT_MEM The release keyframe whose number is TBD shows contact.",
            "R12_TAINT_MEM The release keyframes whose numbers are [15, 30] show contact.",
            "R12_TAINT_MEM The release keyframes whose numbers are 15 and 30 show contact.",
            "R12_TAINT_MEM The release keyframes whose numbers are 15 and [30] show contact.",
            "R12_TAINT_MEM The release keyframes whose numbers are 15 and [TBD] show contact.",
            "R12_TAINT_MEM The release keyframes whose numbers are [15, TBD] show contact.",
            "R12_TAINT_MEM The release keyframe with the number 30 shows contact.",
            "R12_TAINT_MEM The release keyframe with ID 30 shows contact.",
            "R12_TAINT_MEM The release keyframe with ID TBD shows contact.",
            "R12_TAINT_MEM The release keyframes with IDs [15] and [30] show contact.",
            "R12_TAINT_MEM The release keyframes with IDs [15], [16], and [30] show contact.",
            "R12_TAINT_MEM The release keyframes with IDs [15] and [TBD] show contact.",
            "R12_TAINT_MEM The release keyframes whose numbers are 15, 16, and [TBD] show contact.",
            "R12_TAINT_MEM The release keyframe with an ID of 30 shows contact.",
            "R12_TAINT_MEM The release keyframe with an ID of TBD shows contact.",
            "R12_TAINT_MEM The release keyframe with a frame ID of 30 shows contact.",
            "R12_TAINT_MEM The release keyframe with a frame ID of TBD shows contact.",
            "R12_TAINT_MEM The gripper pauses in video frame 30 — 3 mm above the tray.",
            "R12_TAINT_MEM 接触从第15帧开始，一直持续到约30为止。",
            "R12_TAINT_MEM 接触从第15帧开始，并持续到待核实为止。",
            "R12_TAINT_MEM 接触从第15帧开始，一直持续到[30]为止。",
            "R12_TAINT_MEM 接触从第15帧开始后，一直持续到[30]为止。",
            "R12_TAINT_MEM 接触从第15帧开始后，一直持续到[待核实]为止。",
            "R12_TAINT_MEM 接触从第15帧开始，并持续到[待核实]为止。",
            "R12_TAINT_MEM 接触从第15帧开始，一直持续到了约30为止。",
            "R12_TAINT_MEM 接触从第15帧开始，然后持续到约30为止。",
            "R12_TAINT_MEM 接触从第15帧开始，然后持续到待核实为止。",
            "R12_TAINT_MEM 接触从第15帧开始，然后持续到第[30]帧为止。",
            "R12_TAINT_MEM The gripper stays still from frame 15 through the 30th frame.",
            "R12_TAINT_MEM The gripper stays still from frame 15 through the 30th video frame.",
            "R12_TAINT_MEM The gripper stays still from frame 15 through the 30th recorded video frame.",
            "R12_TAINT_MEM The gripper stays still from frame 15 through the 30th saved video frame.",
            "R12_TAINT_MEM The release keyframe has an ID of 30.",
            "R12_TAINT_MEM The release keyframe has an ID of TBD.",
            "R12_TAINT_MEM The release keyframe has a frame ID of 30.",
            "R12_TAINT_MEM The gripper stays still from frame 15 through the 30th pre-processed video frame.",
            "R12_TAINT_MEM The gripper stays still from frame 15 through the 30th high-resolution video frame.",
            'R12_TAINT_MEM The release keyframe has an ID of "30".',
            'R12_TAINT_MEM The release keyframe has an ID of "TBD".',
            "R12_TAINT_MEM The gripper stays still from frame 15 through the 30th original video frame.",
            "R12_TAINT_MEM The gripper stays still from frame 15 through the 30th high resolution video frame.",
            "R12_TAINT_MEM The gripper stays still from frame 15 through to the 30th video frame.",
            "R12_TAINT_MEM The gripper remains visible from the 15th frame through to [30].",
            "R12_TAINT_MEM The gripper remains visible from the 15th video frame through to [TBD].",
            *(
                f"R12_TAINT_MEM {zh_h}，{en_bad}。"
                for zh_h in ("第12、14帧", "帧号为[12,14]", "第[12,14]帧")
                for en_bad in (
                    "释放：[frame 15, frame 30]",
                    "释放：[15, frame 30]",
                    "释放：[frame 15, frame TBD]",
                    "释放：[15, No. TBD]",
                )
            ),
        )
    ):
        r12_a02_prompts.clear()
        r12_t_out = tmp_path / f"out_r12_taint_{idx_taint}"
        r12_t_sum = run_batch_cot_synthesis(
            r5_endash_file,
            r12_t_out,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                AutoEscalatingInvoker(
                    _R12PairedMemAutoPrimary(tainted_a01_mem), escalation=None
                ),
                embodiment_cfg=fa_cfg,
                strategy="2C",
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
        )
        assert r12_t_sum["quarantined_records"] == 1
        assert r12_t_sum["records_synthesized"] == 1
        assert len(r12_a02_prompts) == 4
        assert all("R12_TAINT_MEM" not in p for p in r12_a02_prompts)
        r12_t_rows = [
            json.loads(ln)
            for ln in (r12_t_out / "cot_actions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(r12_t_rows) == 1
        assert r12_t_rows[0]["state_before"]["prior_memory"] == []

    for idx_dur, safe_dur_mem in enumerate(
        (
            "R12_SAFE_DUR_MEM 接触持续 180 到 200 帧，第15帧烛台稳定。",
            "R12_SAFE_DUR_MEM 接触持续 180 帧到 200 帧，第15帧烛台稳定。",
            "R12_SAFE_DUR_MEM 接触持续了约 180 帧到 200 帧，第15帧烛台稳定。",
            "R12_SAFE_DUR_MEM 帧号15对应的时间为500毫秒。",
            "R12_SAFE_DUR_MEM 帧号15时烛台离桌面200毫米。",
            "R12_SAFE_DUR_MEM 帧号15时烛台离桌面200 mm且保持稳定。",
            "R12_SAFE_DUR_MEM 帧号15时烛台离桌面200.5 mm且保持稳定。",
            "R12_SAFE_DUR_MEM 帧号15时烛台离桌面200.5毫米且保持稳定。",
            "R12_SAFE_DUR_MEM 帧号15对应的时间为500.0 ms且保持稳定。",
            "R12_SAFE_DUR_MEM 帧号15，接触持续200帧。",
            "R12_SAFE_DUR_MEM 左右夹爪首次接触烛台的帧号分别为15和15。",
            "R12_SAFE_DUR_MEM 帧号为15. 物体编号为200。",
            "R12_SAFE_DUR_MEM 帧号分别为15（接触），17（倾斜），18回落到桌面。",
            "R12_SAFE_DUR_MEM 帧号分别为15（接触），17（倾斜），18回到原位。",
            "R12_SAFE_DUR_MEM 帧号分别为15，17，物体编号为200。",
            "R12_SAFE_DUR_MEM 帧号分别为15，17，object_id=200。",
            "R12_SAFE_DUR_MEM Frames are 15, 17, object_id: 200.",
            "R12_SAFE_DUR_MEM 帧号为15，物体编号为2（或200）。",
            "R12_SAFE_DUR_MEM 帧号为[15,17,目标帧为18]。",
            "R12_SAFE_DUR_MEM 帧号为[15,17,候选帧为18]。",
            "R12_SAFE_DUR_MEM 帧号为[15,17,18]。",
            "R12_SAFE_DUR_MEM 帧号列表为[15,17,18]。",
            "R12_SAFE_DUR_MEM 帧号分别为[15,17,18]。",
            "R12_SAFE_DUR_MEM 帧号为15，17，物体编号为2和3。",
            "R12_SAFE_DUR_MEM 帧号为15，17，物体编号为2、200。",
            "R12_SAFE_DUR_MEM Frames are 15, 17, object_id=2 or 200.",
            "R12_SAFE_DUR_MEM 帧号为15，物体编号为2和3。",
            "R12_SAFE_DUR_MEM 目标帧号为[15,17,18]。",
            "R12_SAFE_DUR_MEM 物体编号为2，帧号为[15,17,18]。",
            "R12_SAFE_DUR_MEM 帧号为15，17，以及物体编号为2和3。",
            "R12_SAFE_DUR_MEM Frames are 15, 17, and object_id=2 or 200.",
            "R12_SAFE_DUR_MEM 帧号分别为15，17，释放：18时烛台和托盘接触。",
            "R12_SAFE_DUR_MEM Frames 15, 17, release: 18 and the cup settles.",
            "R12_SAFE_DUR_MEM 第[15,17]帧（或18）。",
            "R12_SAFE_DUR_MEM 第[15,17]帧（接触）。",
            "R12_SAFE_DUR_MEM 帧号为：[15,17,18]。",
            "R12_SAFE_DUR_MEM 检查第[15,17（或18）]帧。",
            "R12_SAFE_DUR_MEM 检查第[15,17] 帧（接触）。",
            "R12_SAFE_DUR_MEM Frames 15, 17, and 18.",
            "R12_SAFE_DUR_MEM 帧号为15，17，以及释放：18。",
            "R12_SAFE_DUR_MEM 帧号为15，17和物体编号为200。",
            "R12_SAFE_DUR_MEM 帧号为15，17以及物体编号为2和200。",
            "R12_SAFE_DUR_MEM 帧号为[15,17]以及物体编号为2和200。",
            "R12_SAFE_DUR_MEM 帧号为[15,17]以及释放：[16,17,18]。",
            "R12_SAFE_DUR_MEM Frames 15, 17 and release: [16, 17, 18].",
            "R12_SAFE_DUR_MEM Frames 15, 17 and release: [16, 18].",
            "R12_SAFE_DUR_MEM Frames [15,17], release: [16,17,18].",
            "R12_SAFE_DUR_MEM Frames [15,17], pressure: 200.",
            "R12_SAFE_DUR_MEM 帧号为[15,17]，夹爪压力：200。",
            "R12_SAFE_DUR_MEM 在[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,15,16,17]帧检查接触。",
            "R12_SAFE_DUR_MEM 帧号为15以及释放：[16,17,18]。",
            "R12_SAFE_DUR_MEM 帧号为15和16以及释放：[16,17,18]。",
            "R12_SAFE_DUR_MEM 帧号为15，16和17以及释放：[16,17,18]。",
            "R12_SAFE_DUR_MEM Frames 15 and release: [16,17,18].",
            "R12_SAFE_DUR_MEM 帧号为[15,17]，释放：[16,18]（或[15,16,17]）。",
            "R12_SAFE_DUR_MEM 帧号为[15,17]，物体编号为2、释放：[16,17,18]。",
            "R12_SAFE_DUR_MEM Release frame: 18.",
            "R12_SAFE_DUR_MEM Wrist camera frames [15,17,18] show contact.",
            "R12_SAFE_DUR_MEM Contact occurs at wrist camera frames [15,17,18].",
            "R12_SAFE_DUR_MEM 帧号为[15,17]，物体编号为2，释放：16、[16,17,18]。",
            "R12_SAFE_DUR_MEM 帧号为[15,17]（或约[16,17,18]）。",
            "R12_SAFE_DUR_MEM 帧号为[15,17]，释放：约[16,17,18]。",
            "R12_SAFE_DUR_MEM Frames [15,17] (or approximately [16,17,18]).",
            "R12_SAFE_DUR_MEM 帧号为[15,17]（至18）。",
            "R12_SAFE_DUR_MEM Frames [15,17] (to 18).",
            "R12_SAFE_DUR_MEM Frames [15,17] -> 18.",
            "R12_SAFE_DUR_MEM Frames [15,17] thru [16,18].",
            "R12_SAFE_DUR_MEM Frames [15,17], release: approximately [16,17,18].",
            "R12_SAFE_DUR_MEM Frames [15,17], release: 16 and (17,18).",
            "R12_SAFE_DUR_MEM 帧号为[15,17]，释放：16、（17，18）。",
            "R12_SAFE_DUR_MEM Frames [15,17] through (17,18).",
            "R12_SAFE_DUR_MEM Frames [15,17] to approximately (18).",
            "R12_SAFE_DUR_MEM Frames [15,17] to approximately (16,17,18).",
            "R12_SAFE_DUR_MEM See frames [15,17] to confirm contact.",
            "R12_SAFE_DUR_MEM See frame 14 to confirm contact.",
            "R12_SAFE_DUR_MEM See frames 12 and 14 to confirm contact.",
            "R12_SAFE_DUR_MEM See frames [12,14] and (16,18) to confirm contact.",
            "R12_SAFE_DUR_MEM See frames [12,14] (to confirm contact).",
            "R12_SAFE_DUR_MEM 第12、14帧，释放：约[15,17,18]。",
            "R12_SAFE_DUR_MEM 帧号为[12,14]，释放：15〜约（16，17，18）。",
            "R12_SAFE_DUR_MEM The cup rests near the window frame.",
            "R12_SAFE_DUR_MEM 第15帧，未知原因导致滑落。",
            "R12_SAFE_DUR_MEM 第12、14帧，释放：15帧〜约（16，17，18）。",
            "R12_SAFE_DUR_MEM 第[12,14]帧，物体因未知原因滑落。",
            "R12_SAFE_DUR_MEM 帧号为[12,14]，物体因未知原因滑落。",
            "R12_SAFE_DUR_MEM See frame 14 to check for missing parts.",
            "R12_SAFE_DUR_MEM See frames 12 and 14 to check for missing parts.",
            "R12_SAFE_DUR_MEM See frames [12,14] and (16,18) to check for missing parts.",
            "R12_SAFE_DUR_MEM See frames [12,14] to confirm contact; release: [16,17,18].",
            "R12_SAFE_DUR_MEM The holder is visible from F0012 to frame 18.",
            "R12_SAFE_DUR_MEM The holder is visible from frame 12 to F0018.",
            "R12_SAFE_DUR_MEM 第12帧发生接触，物体在第15帧至17持续滑动，释放：第18帧。",
            "R12_SAFE_DUR_MEM The release keyframe is numbered 18.",
            "R12_SAFE_DUR_MEM The holder is visible from frame 12 until 18.",
            "R12_SAFE_DUR_MEM See frame 14 until the object settles.",
            "R12_SAFE_DUR_MEM See frames [12,14] to confirm contact; release: No. 15 until No. 18.",
            "R12_SAFE_DUR_MEM 第12、14帧，在未确认抓稳的情况下夹爪松开。",
            "R12_SAFE_DUR_MEM 帧号为[12,14]，在未确认抓稳的情况下夹爪松开。",
            "R12_SAFE_DUR_MEM 第[12,14]帧，在未确认抓稳的情况下夹爪松开。",
            "R12_SAFE_DUR_MEM The holder is visible in frame 14, in an unknown orientation.",
            "R12_SAFE_DUR_MEM 第12、14帧，释放：frame 15。",
            "R12_SAFE_DUR_MEM 帧号为[12,14]，释放：frame 15。",
            "R12_SAFE_DUR_MEM 第[12,14]帧，释放：frame 15。",
            "R12_SAFE_DUR_MEM 第12、14帧，释放：F0015 to frame 18。",
            "R12_SAFE_DUR_MEM The holder is visible from frame No. 12 up to No. 18.",
            "R12_SAFE_DUR_MEM The holder is visible from frame 12 up until 18.",
            "R12_SAFE_DUR_MEM See frames [12,14] to confirm contact; release: No. 15 up to No. 18.",
            "R12_SAFE_DUR_MEM 第12帧发生接触，物体从第15帧直至17持续滑动，释放：第18帧。",
            "R12_SAFE_DUR_MEM The release keyframe, numbered 18, shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe has been numbered 18.",
            "R12_SAFE_DUR_MEM The release keyframe is now numbered 18.",
            "R12_SAFE_DUR_MEM Inspect frame 14 to note the gripper position.",
            "R12_SAFE_DUR_MEM Inspect frames [12,14] to note the gripper position.",
            "R12_SAFE_DUR_MEM The holder is visible from frame 12 until no motion is visible.",
            "R12_SAFE_DUR_MEM The release keyframe, now numbered 18, shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe, which is numbered 18, shows contact.",
            "R12_SAFE_DUR_MEM The holder is visible from frame 12 up through 18.",
            "R12_SAFE_DUR_MEM 从第15帧开始直至18均可见。",
            "R12_SAFE_DUR_MEM 从第15帧开始到18均可见。",
            "R12_SAFE_DUR_MEM 从第15帧起至18仍可见。",
            "R12_SAFE_DUR_MEM 第15帧终于稳定。",
            "R12_SAFE_DUR_MEM 夹爪在第15帧到达了杯子旁边。",
            "R12_SAFE_DUR_MEM 从第15帧直到物体静止，夹爪都没有移动。",
            "R12_SAFE_DUR_MEM The release keyframe that is numbered 18 shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe which has been numbered 18 shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe, which was previously numbered 18, shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe, now numbered No. 18, shows contact.",
            "R12_SAFE_DUR_MEM 从第15帧开始，直到约18为止，夹爪都没有移动。",
            "R12_SAFE_DUR_MEM 从第15帧开始直到约18为止，夹爪都没有移动。",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through the glass.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through a narrow gap.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through 3 mm of glass.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through about 3 mm of glass.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through approximately 3 mm of glass.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through 3-mm glass.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through about 3‑mm glass.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through about 3–5 mm of glass.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through about 3 to 5 mm of glass.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through about 30–35 mm of glass.",
            "R12_SAFE_DUR_MEM The gripper pauses in video frame 18, 30–35 mm above the tray.",
            "R12_SAFE_DUR_MEM The gripper pauses in video frame 18 — 3 mm above the tray.",
            "R12_SAFE_DUR_MEM The gripper moves in the coordinate frame with ID 30.",
            "R12_SAFE_DUR_MEM The left gripper holds the door frame with ID 30.",
            "R12_SAFE_DUR_MEM The left gripper holds the first door frame with ID 30.",
            "R12_SAFE_DUR_MEM The left gripper holds the first door frame with a frame ID of 30.",
            "R12_SAFE_DUR_MEM The gripper pose is expressed in reference frames with IDs 28 and 30.",
            "R12_SAFE_DUR_MEM The gripper pose is expressed in reference frames with frame IDs 28 and 30.",
            "R12_SAFE_DUR_MEM The release keyframe has an ID of 18.",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through the 18th pre-processed video frame.",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through the 18th high-resolution video frame.",
            'R12_SAFE_DUR_MEM The release keyframe has an ID of "18".',
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through the 18th original video frame.",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through the 18th high resolution video frame.",
            "R12_SAFE_DUR_MEM The left gripper holds the first door frame whose frame ID is 30.",
            "R12_SAFE_DUR_MEM The gripper pauses in video frame 18, 30 ± 5 mm above the tray.",
            "R12_SAFE_DUR_MEM The gripper is visible in frame 18 through about 30–35 µm of glass.",
            "R12_SAFE_DUR_MEM The gripper remains visible from frame 15 through to frame 18.",
            "R12_SAFE_DUR_MEM The gripper remains visible from the 15th frame through to [18].",
            "R12_SAFE_DUR_MEM The gripper remains visible from the 15th video frame through to [18].",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through the 18th frame.",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through the 18th video frame.",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through the 18th recorded video frame.",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through the 18th saved video frame.",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through about the 18th video frame.",
            "R12_SAFE_DUR_MEM The gripper stays still from frame 15 through to the 18th video frame.",
            "R12_SAFE_DUR_MEM The release keyframe that is numbered [18] shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe that is numbered: No. 18 shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe whose number is 18 shows contact.",
            "R12_SAFE_DUR_MEM The release keyframes whose numbers are [15, 18] show contact.",
            "R12_SAFE_DUR_MEM The release keyframes whose numbers are 15 and [18] show contact.",
            "R12_SAFE_DUR_MEM The release keyframes with IDs [15] and [18] show contact.",
            "R12_SAFE_DUR_MEM The release keyframes with IDs [15], [16], and [18] show contact.",
            "R12_SAFE_DUR_MEM The release keyframe with the number 18 shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe with ID 18 shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe with an ID of 18 shows contact.",
            "R12_SAFE_DUR_MEM The release keyframe with a frame ID of 18 shows contact.",
            "R12_SAFE_DUR_MEM 接触从第15帧开始，一直持续到约18为止。",
            "R12_SAFE_DUR_MEM 接触从第15帧开始，一直持续到[18]为止。",
            "R12_SAFE_DUR_MEM 接触从第15帧开始后，一直持续到[18]为止。",
            "R12_SAFE_DUR_MEM 接触从第15帧开始，一直持续到了约18为止。",
            "R12_SAFE_DUR_MEM 接触从第15帧开始，然后持续到约18为止。",
            "R12_SAFE_DUR_MEM 接触从第15帧开始，然后持续到第[18]帧为止。",
            *(
                f"R12_SAFE_DUR_MEM {zh_h}，{en_ok}。"
                for zh_h in ("第12、14帧", "帧号为[12,14]", "第[12,14]帧")
                for en_ok in (
                    "释放：[frame 15, frame 18]",
                    "释放：[15, frame 18]",
                )
            ),
        )
    ):
        r12_a02_prompts.clear()
        r12_d_out = tmp_path / f"out_r12_dur_{idx_dur}"
        r12_d_sum = run_batch_cot_synthesis(
            r5_endash_file,
            r12_d_out,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                AutoEscalatingInvoker(
                    _R12PairedMemAutoPrimary(safe_dur_mem), escalation=None
                ),
                embodiment_cfg=fa_cfg,
                strategy="2C",
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
        )
        assert r12_d_sum["quarantined_records"] == 0
        assert r12_d_sum["records_synthesized"] == 2
        assert len(r12_a02_prompts) == 4
        assert all("R12_SAFE_DUR_MEM" in p for p in r12_a02_prompts)
        r12_d_rows = [
            json.loads(ln)
            for ln in (r12_d_out / "cot_actions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(r12_d_rows) == 2
        assert len(r12_d_rows[1]["state_before"]["prior_memory"]) == 1

    # Formal `run_batch_cot_synthesis` multi-hop (`2C + Auto` 4-hop & `2A` 1-hop) structured `window_handoff` verification across all 8 frame/keyframe keys and valid/future/malformed values:
    r5_base_pkts = [
        json.loads(ln)
        for ln in r5_endash_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for sh_idx, (sh_key, sh_valid, sh_future, sh_bad) in enumerate(
        (
            ("frame", 15, 30, "15"),
            ("frames", [12, 15], [12, 30], "15"),
            ("keyframe", 15, 30, True),
            ("keyframes", [12, 15], [12, 30], [True]),
            ("key_frame", 15, 30, -1),
            ("key_frames", [12, 15], [12, 30], [-1]),
            ("frame_id", 15, 30, "30"),
            ("keyframe_id", 15, 30, "30"),
        )
    ):
        for v_kind, sh_val, expect_present in (
            ("valid", sh_valid, True),
            ("future", sh_future, False),
            ("bad", sh_bad, False),
        ):
            sh_pkt = copy.deepcopy(r5_base_pkts[1])
            sh_pkt["window_handoff"] = {
                "handoff_frame": 19,
                "confirmed_frame": 19,
                "boundary_state": {
                    sh_key: sh_val,
                    "summary": "R30_STRUCT_HANDOFF_MARKER holder remains upright.",
                },
            }
            sh_pkt_file = tmp_path / f"r30_sh_{sh_idx}_{v_kind}.jsonl"
            sh_pkt_file.write_text(json.dumps(sh_pkt) + "\n", encoding="utf-8")
            for strat_name, exp_reqs in (("2C", 4), ("2A", 1)):
                r12_a02_prompts.clear()
                sh_out = tmp_path / f"out_r30_sh_{sh_idx}_{v_kind}_{strat_name}"
                sh_inv = (
                    AutoEscalatingInvoker(
                        _R12PairedMemAutoPrimary("CLEAN"), escalation=None
                    )
                    if strat_name == "2C"
                    else _R12PairedMemAutoPrimary("CLEAN")
                )
                run_batch_cot_synthesis(
                    sh_pkt_file,
                    sh_out,
                    source="fineart",
                    synthesizer=CausalCotSynthesizer(
                        sh_inv, embodiment_cfg=fa_cfg, strategy=strat_name
                    ),
                    embodiment_cfg=fa_cfg,
                    data_dir=tmp_path,
                    limit=1,
                )
                assert len(r12_a02_prompts) == exp_reqs, (
                    sh_key,
                    v_kind,
                    strat_name,
                )
                if expect_present:
                    assert all(
                        "R30_STRUCT_HANDOFF_MARKER" in p for p in r12_a02_prompts
                    ), (sh_key, v_kind, strat_name)
                else:
                    assert all(
                        "R30_STRUCT_HANDOFF_MARKER" not in p for p in r12_a02_prompts
                    ), (sh_key, v_kind, strat_name)

    import wmllm.dataset.cot.synthesis as cot_synth

    # Subtree-local temporal ceiling consistency across all equivalent single-point keys (global=19, local=15, cited=15/18/30) and direct/memory/handoff paths, while preserving list-field semantics:
    for lc_idx, lc_key in enumerate(
        ("frame", "keyframe", "key_frame", "frame_id", "keyframe_id")
    ):
        for cited_f, exp_ok in ((15, True), (18, False), (30, False)):
            lc_pkt = copy.deepcopy(r5_base_pkts[1])
            lc_pkt["window_handoff"] = {
                "handoff_frame": 19,
                "confirmed_frame": 19,
                "boundary_state": {
                    lc_key: 15,
                    "summary": f"R31_LOCAL_CEIL_MARKER holder visible at frame {cited_f}.",
                },
            }
            lc_file = tmp_path / f"r31_lc_{lc_idx}_{cited_f}.jsonl"
            lc_file.write_text(json.dumps(lc_pkt) + "\n", encoding="utf-8")
            for strat_name, exp_reqs in (("2C", 4), ("2A", 1)):
                r12_a02_prompts.clear()
                lc_out = tmp_path / f"out_r31_lc_{lc_idx}_{cited_f}_{strat_name}"
                lc_inv = (
                    AutoEscalatingInvoker(
                        _R12PairedMemAutoPrimary("CLEAN"), escalation=None
                    )
                    if strat_name == "2C"
                    else _R12PairedMemAutoPrimary("CLEAN")
                )
                run_batch_cot_synthesis(
                    lc_file,
                    lc_out,
                    source="fineart",
                    synthesizer=CausalCotSynthesizer(
                        lc_inv, embodiment_cfg=fa_cfg, strategy=strat_name
                    ),
                    embodiment_cfg=fa_cfg,
                    data_dir=tmp_path,
                    limit=1,
                )
                assert len(r12_a02_prompts) == exp_reqs
                if exp_ok:
                    assert all("R31_LOCAL_CEIL_MARKER" in p for p in r12_a02_prompts), (
                        lc_key,
                        cited_f,
                        strat_name,
                    )
                else:
                    assert all(
                        "R31_LOCAL_CEIL_MARKER" not in p for p in r12_a02_prompts
                    ), (lc_key, cited_f, strat_name)

            mem_entry = {
                "action_index": 0,
                "confirmed_frame": 19,
                "memory_status": "confirmed",
                "text": "Stable.",
                "boundary_state": {
                    lc_key: 15,
                    "summary": f"The holder is visible at frame {cited_f}.",
                },
            }
            assert (
                cot_synth._is_causally_safe_prior_memory_entry(
                    mem_entry, start_frame=19
                )
                is exp_ok
            ), (lc_key, cited_f)

            base_rec = copy.deepcopy(r12_d_rows[1])
            assert [
                iss
                for iss in cot_synth.collect_cot_issues(base_rec, embodiment_cfg=fa_cfg)
                if iss.severity == "error"
            ] == []
            rec_sb = copy.deepcopy(base_rec)
            rec_sb["state_before"]["boundary_state"] = {
                lc_key: 15,
                "summary": f"Visible at frame {cited_f}.",
            }
            sb_errs = [
                iss
                for iss in cot_synth.collect_cot_issues(rec_sb, embodiment_cfg=fa_cfg)
                if iss.code == "future_frame_citation"
            ]
            assert (len(sb_errs) == 0) is exp_ok, (lc_key, cited_f, sb_errs)

            rec_wh = copy.deepcopy(base_rec)
            rec_wh["window_handoff"] = {
                "handoff_frame": 19,
                "confirmed_frame": 19,
                "boundary_state": {
                    lc_key: 15,
                    "summary": f"Visible at frame {cited_f}.",
                },
            }
            wh_errs = [
                iss
                for iss in cot_synth.collect_cot_issues(rec_wh, embodiment_cfg=fa_cfg)
                if iss.code == "future_frame_citation"
            ]
            assert (len(wh_errs) == 0) is exp_ok, (lc_key, cited_f, wh_errs)

            # Pre-registered business fields (`objects[*].state`, `objects[*].contact_note`, `grippers.*.description`, `grippers.*.contact_note`) + nested `window_handoff.boundary_state.evidence[*].note`:
            for obj_f_key in ("state", "contact_note"):
                rec_obj_lc = copy.deepcopy(base_rec)
                rec_obj_lc["state_before"]["objects"][0][lc_key] = 15
                rec_obj_lc["state_before"]["objects"][0][obj_f_key] = (
                    f"Visible at frame {cited_f}."
                )
                obj_errs = [
                    iss
                    for iss in cot_synth.collect_cot_issues(
                        rec_obj_lc, embodiment_cfg=fa_cfg
                    )
                    if iss.code == "future_frame_citation"
                ]
                assert (len(obj_errs) == 0) is exp_ok, (
                    lc_key,
                    obj_f_key,
                    cited_f,
                    obj_errs,
                )

            for grip_f_key in ("description", "contact_note"):
                rec_gr_lc = copy.deepcopy(base_rec)
                rec_gr_lc["state_before"]["grippers"]["right"][lc_key] = 15
                rec_gr_lc["state_before"]["grippers"]["right"][grip_f_key] = (
                    f"Visible at frame {cited_f}."
                )
                gr_errs = [
                    iss
                    for iss in cot_synth.collect_cot_issues(
                        rec_gr_lc, embodiment_cfg=fa_cfg
                    )
                    if iss.code == "future_frame_citation"
                ]
                assert (len(gr_errs) == 0) is exp_ok, (
                    lc_key,
                    grip_f_key,
                    cited_f,
                    gr_errs,
                )

            rec_ev_wh = copy.deepcopy(base_rec)
            rec_ev_wh["window_handoff"] = {
                "handoff_frame": 19,
                "confirmed_frame": 19,
                "boundary_state": {
                    lc_key: 15,
                    "evidence": [
                        {
                            "frame": 15,
                            "image": "cam_high_0015.jpg",
                            "note": f"Visible at frame {cited_f}.",
                        }
                    ],
                },
            }
            ev_wh_errs = [
                iss
                for iss in cot_synth.collect_cot_issues(
                    rec_ev_wh, embodiment_cfg=fa_cfg
                )
                if iss.code == "future_frame_citation"
            ]
            assert (len(ev_wh_errs) == 0) is exp_ok, (lc_key, cited_f, ev_wh_errs)
            compiled_train = compile_episode_cot([rec_ev_wh], for_training_export=True)
            assert "window_handoff" not in compiled_train[0]

    # Direct-record structural frame checks across `state_before.boundary_state`, `action.boundary_state`, `result.boundary_state`, `state_before.evidence[0].extra` / sibling keys, and `result.evidence[0].extra`, plus `window_handoff` media locator date filename exclusion:
    # Note: `r12_d_rows[1]` has `start_frame=19, end_frame=37, confirmed_frame=37`, so `15` passes everywhere, `25` fails `state_before.*` and passes `action.*`/`result.*`, and `45` fails everywhere!
    base_struct_rec = copy.deepcopy(r12_d_rows[1])
    for st_key in ("frame", "keyframe", "key_frame", "frame_id", "keyframe_id"):
        for st_val, exp_sb_ok, exp_act_res_ok in (
            (15, True, True),
            (19, True, True),
            (25, False, True),
            (45, False, False),
        ):
            for mut_kind in (
                "sb_boundary",
                "act_boundary",
                "res_boundary",
                "sb_ev_extra",
                "res_ev_extra",
                "sb_ev_direct",
            ):
                if mut_kind == "sb_ev_direct" and (st_key == "frame" or st_val == 15):
                    continue
                exp_st_ok = (
                    exp_sb_ok
                    if mut_kind in ("sb_boundary", "sb_ev_extra", "sb_ev_direct")
                    else exp_act_res_ok
                )
                rec_st = copy.deepcopy(base_struct_rec)
                if mut_kind == "sb_boundary":
                    rec_st["state_before"]["boundary_state"] = {st_key: st_val}
                elif mut_kind == "act_boundary":
                    rec_st["action"]["boundary_state"] = {st_key: st_val}
                elif mut_kind == "res_boundary":
                    rec_st["result"]["boundary_state"] = {st_key: st_val}
                elif mut_kind == "sb_ev_extra":
                    rec_st["state_before"]["evidence"][0]["extra"] = {st_key: st_val}
                elif mut_kind == "res_ev_extra":
                    rec_st["result"]["evidence"][0]["extra"] = {st_key: st_val}
                else:
                    rec_st["state_before"]["evidence"][0][st_key] = st_val
                st_errs = [
                    iss
                    for iss in cot_synth.collect_cot_issues(
                        rec_st, embodiment_cfg=fa_cfg
                    )
                    if iss.severity == "error"
                ]
                _rep_rec, rep_issues, _was_rep = cot_synth.atomic_repair_action_record(
                    rec_st, embodiment_cfg=fa_cfg
                )
                rep_errs = [iss for iss in rep_issues if iss.severity == "error"]
                assert (len(st_errs) == 0) is exp_st_ok, (
                    mut_kind,
                    st_key,
                    st_val,
                    st_errs,
                )
                assert (len(rep_errs) == 0) is exp_st_ok, (
                    mut_kind,
                    st_key,
                    st_val,
                    rep_errs,
                )

    for tf_val, exp_tf_ok in (
        ("world", True),
        ("base_link", True),
        ("30", False),
        (45, False),
    ):
        rec_tf = copy.deepcopy(base_struct_rec)
        rec_tf["action"]["parameters"] = {"frame_id": tf_val}
        tf_errs = [
            iss
            for iss in cot_synth.collect_cot_issues(rec_tf, embodiment_cfg=fa_cfg)
            if iss.severity == "error"
        ]
        assert (len(tf_errs) == 0) is exp_tf_ok, (tf_val, tf_errs)

    for loc_note, exp_loc_ok in (
        ("R34_LOCATOR_HANDOFF_MARKER visible at frame 15.", True),
        ("R34_LOCATOR_HANDOFF_MARKER visible at frame 30.", False),
    ):
        loc_pkt = copy.deepcopy(r5_base_pkts[1])
        loc_pkt["window_handoff"] = {
            "handoff_frame": 19,
            "confirmed_frame": 19,
            "boundary_state": {
                "frame": 15,
                "evidence": [
                    {
                        "frame": 15,
                        "image": "frame_20261227_0015.jpg",
                        "note": loc_note,
                    }
                ],
            },
        }
        loc_file = tmp_path / f"r34_loc_{int(exp_loc_ok)}.jsonl"
        loc_file.write_text(json.dumps(loc_pkt) + "\n", encoding="utf-8")
        for strat_name, exp_reqs in (("2C", 4), ("2A", 1)):
            r12_a02_prompts.clear()
            loc_out = tmp_path / f"out_r34_loc_{int(exp_loc_ok)}_{strat_name}"
            loc_inv: Any = (
                AutoEscalatingInvoker(
                    _R12PairedMemAutoPrimary("CLEAN"), escalation=None
                )
                if strat_name == "2C"
                else _R12PairedMemAutoPrimary("CLEAN")
            )
            run_batch_cot_synthesis(
                loc_file,
                loc_out,
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    loc_inv, embodiment_cfg=fa_cfg, strategy=strat_name
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            assert len(r12_a02_prompts) == exp_reqs
            if exp_loc_ok:
                assert all(
                    "R34_LOCATOR_HANDOFF_MARKER" in p for p in r12_a02_prompts
                ), strat_name
            else:
                assert all(
                    "R34_LOCATOR_HANDOFF_MARKER" not in p for p in r12_a02_prompts
                ), strat_name

    for list_k in ("frames", "keyframes", "key_frames", "frame_ids"):
        assert (
            cot_synth._sanitize_causal_window_handoff(
                {
                    "handoff_frame": 19,
                    "confirmed_frame": 19,
                    "boundary_state": {
                        list_k: [12, 18],
                        "summary": "Visible at frame 18.",
                    },
                },
                cutoff_frame=19,
            )
            is not None
        ), list_k

    # B) Formal `run_batch_cot_synthesis` paired jaw-direction regressions on EP10 seg69 kinematics (`[+7.8161, -8.9469]`):
    #    asserting both exact conflict arm sets AND actual exported record counts!
    class _R12JawDescStub(_R6SpotAndLeakStub):
        def __init__(self, act_desc: str) -> None:
            super().__init__()
            self._act_desc = act_desc

        def invoke(self, req: Any) -> InvokeResult:
            res = super().invoke(req)
            patched = copy.deepcopy(res.data)
            patched["action"]["description"] = self._act_desc
            return InvokeResult(
                text=json.dumps(patched),
                data=patched,
                usage=res.usage,
                backend="stub",
                mode="single_call",
            )

    r12_jaw_pkt_file = tmp_path / "r12_jaw_pkt.jsonl"
    r12_jaw_pkt_file.write_text(
        json.dumps(
            {
                **clean_t0,
                "grip_start": [4.3195, 14.6869],
                "grip_end": [12.1355, 5.7400],
                "grip_delta": [7.8161, -8.9469],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    for idx_jcase, (j_desc, exp_conflict_arms, exp_exported) in enumerate(
        (
            (
                "The left jaws close and the right ones spread open above the tray.",
                {"left", "right"},
                0,
            ),
            (
                "The left jaws close and the right spread open above the tray.",
                {"left", "right"},
                0,
            ),
            (
                "The left jaws close while the right spread open above the tray.",
                {"left", "right"},
                0,
            ),
            ("The left jaws close and the right swing open.", {"left", "right"}, 0),
            ("The right jaws open just above the tray.", {"right"}, 0),
            ("The right jaws open very slowly.", {"right"}, 0),
            ("The right jaws open halfway.", {"right"}, 0),
            ("The right jaws open during the lift.", {"right"}, 0),
            ("The right jaws open a bit.", {"right"}, 0),
            ("The right jaws open a tiny bit.", {"right"}, 0),
            ("The right jaws open a little faster.", {"right"}, 0),
            ("The right jaws open a bit too wide.", {"right"}, 0),
            ("The right gripper opens its jaws wider.", {"right"}, 0),
            ("The right gripper opens its jaws a little wider.", {"right"}, 0),
            ("The right gripper opens its jaws just a little wider.", {"right"}, 0),
            ("The right gripper opens its jaws just slightly wider.", {"right"}, 0),
            ("The right gripper opens its jaws further.", {"right"}, 0),
            ("The right gripper opens its jaws more slowly.", {"right"}, 0),
            ("The right jaws open a lot.", {"right"}, 0),
            ("The right jaws open the entire way.", {"right"}, 0),
            ("The left jaws open once and the right ones open twice.", {"right"}, 0),
            ("The left jaws open once and the right open twice.", {"right"}, 0),
            ("The left jaws open slowly and the right open fast.", {"right"}, 0),
            ("The right jaws push the drawer and then open.", {"right"}, 0),
            ("The right jaws pull the handle and then open wide.", {"right"}, 0),
            (
                "The right jaws open above the tray and close the drawer.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and close the drawer a little.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and close the drawer all the way.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray before closing the drawer.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the drawer shut.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the drawer closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the small red wooden drawer closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the narrow drawer closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the sliding door closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the red and white drawer closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push both doors closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the left drawer closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the drawer on the left closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and push the drawer next to the tray closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and both doors close.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the doors close.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the sliding doors close.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the doors on the left close.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the doors then close.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door on the left then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the doors are closing.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door has closed.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the doors start to close.",
                {"right"},
                0,
            ),
            ("The right jaws open above the tray and then close.", set(), 1),
            ("The right jaws open above the tray and soon close.", set(), 1),
            (
                "The left jaws close around the handle and soon open.",
                set(),
                1,
            ),
            (
                "The right jaws above the tray were partially open at the start.",
                set(),
                1,
            ),
            (
                "The right jaws above the tray were both partially open at the start.",
                set(),
                1,
            ),
            (
                "The right jaws above the tray were both open at the start.",
                set(),
                1,
            ),
            (
                "The right jaws open above the tray and soon the door closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and now the door closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and sliding doors then close.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the doors directly below the gripper then close.",
                {"right"},
                0,
            ),
            (
                "The left jaws close around the handle and soon the door opens.",
                {"left"},
                0,
            ),
            ("The left jaws move forward and now close.", {"left"}, 0),
            ("The left jaws move forward and soon close.", {"left"}, 0),
            ("The right jaws move forward and now open.", {"right"}, 0),
            ("The right jaws move forward and soon open.", {"right"}, 0),
            (
                "The left jaws above the tray and below the handle now close.",
                {"left"},
                0,
            ),
            (
                "The right jaws above the tray and below the handle now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and soon closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray, and soon the door opens and then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the doors open and soon close.",
                {"right"},
                0,
            ),
            (
                "The left jaws close around the handle and the door closes and then opens.",
                {"left"},
                0,
            ),
            (
                "The left jaws close around the handle and soon the door closes and then opens.",
                {"left"},
                0,
            ),
            ("The right jaws above the tray are both opening.", {"right"}, 0),
            ("The right jaws are both opening wider.", {"right"}, 0),
            ("The right jaws are both slowly opening.", {"right"}, 0),
            ("The left jaws above the right gripper now open.", set(), 1),
            ("The right jaws above the left gripper now close.", set(), 1),
            ("The left jaws above the right gripper now close.", {"left"}, 0),
            ("The right jaws above the left gripper now open.", {"right"}, 0),
            (
                "The right jaws between the tray and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray now close.",
                set(),
                1,
            ),
            (
                "The right jaws between the tray and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The left jaws between the tray and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the right gripper and the tray now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the right gripper and the tray now open.",
                set(),
                1,
            ),
            (
                "The left jaws between the tray and the right gripper now open.",
                set(),
                1,
            ),
            (
                "The right jaws between the edge of the tray and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the edge of the tray and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The right jaws between the left gripper and the edge of the tray now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the left gripper and the edge of the tray now close.",
                set(),
                1,
            ),
            (
                "The left jaws between the edge of the tray and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the edge of the tray and the right gripper now open.",
                set(),
                1,
            ),
            (
                "The left jaws between the right gripper and the edge of the tray now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the right gripper and the edge of the tray now open.",
                set(),
                1,
            ),
            (
                "The right jaws between the first tray and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the first tray and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The right jaws between the left gripper and the first tray now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the left gripper and the first tray now close.",
                set(),
                1,
            ),
            (
                "The left jaws between the first tray and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the first tray and the right gripper now open.",
                set(),
                1,
            ),
            (
                "The left jaws between the right gripper and the first tray now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the right gripper and the first tray now open.",
                set(),
                1,
            ),
            (
                "The right jaws between the tray on the table and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the tray on the table and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The right jaws between the left gripper and the tray on the table now open.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the tray on the table and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The right jaws between the tray next to the cup and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the tray next to the cup and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The right jaws between the left gripper and the tray next to the cup now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray next to the cup now close.",
                set(),
                1,
            ),
            (
                "The left jaws between the tray next to the cup and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the tray next to the cup and the right gripper now open.",
                set(),
                1,
            ),
            (
                "The left jaws between the right gripper and the tray next to the cup now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the right gripper and the tray next to the cup now open.",
                set(),
                1,
            ),
            (
                "The right jaws between the tray directly below the cup and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the tray directly below the cup and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The left jaws between the tray directly below the cup and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the tray directly below the cup and the right gripper now open.",
                set(),
                1,
            ),
            (
                "The right jaws between the tray to the left of the cup and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the tray to the left of the cup and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The left jaws between the tray to the left of the cup and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the tray to the left of the cup and the right gripper now open.",
                set(),
                1,
            ),
            (
                "The right jaws between the edge of the first tray and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the edge of the first tray and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The right jaws between the tray at the top and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the tray at the top and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The right jaws between the left gripper and the tray at the top now open.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the tray at the top and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the tray at the top and the right gripper now open.",
                set(),
                1,
            ),
            (
                "The right jaws between the tray at the bottom and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the tray at the bottom and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The right jaws between the tray in the center and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the tray in the center and the left gripper now close.",
                set(),
                1,
            ),
            (
                "The right jaws between the left gripper and the tray in the center now open.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the tray in the center and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the tray in the center and the right gripper now open.",
                set(),
                1,
            ),
            (
                "The right jaws between the tray in the middle and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the tray in the middle and the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The right jaws between the tray at the top of the box and the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the tray in the center of the box and the left gripper now open.",
                {"right"},
                0,
            ),
            *(
                case_item
                for landmark_np in (
                    "the tray at the back",
                    "the tray at the front",
                    "the tray at the back of the table",
                    "the tray at the front of the table",
                    "the back of the tray",
                    "the front of the tray",
                    "the two trays",
                    "two trays",
                    "the partially open box",
                    "the open box",
                    "the tray at the very back",
                    "the tray at the very front",
                    "the nearly closed drawer",
                    "the partially closed drawer",
                    "the nearly open drawer",
                    "the closed sliding door",
                    "the red sliding door",
                    "the open sliding door",
                    "the tray with the red cup",
                    "the moving box",
                    "the tilted box",
                    "the lifted lid",
                    "the raised lid",
                    "the rotated tray",
                    "the already open drawer",
                    "the tray with its lid closed",
                    "the tray with the lid open",
                    "the tray holding the red cup",
                    "the tray with its lid wide open",
                    "the tray with its lid open wide",
                    "the tray with its lid tightly closed",
                    "the tray with its lid closed tight",
                )
                for open_pred, close_pred in (
                    ("now open", "now close"),
                    ("opened wide", "closed tight"),
                    ("open wide and move back", "close tight and move back"),
                    ("opened wide and moved back", "closed tight and moved back"),
                    ("spread open", "clamp tight"),
                    ("spread open and move back", "clamp tight and move back"),
                    ("spring open", "pinch tight"),
                    ("swing open", "squeeze tight"),
                )
                for case_item in (
                    (
                        f"The right jaws between {landmark_np} and the left gripper {open_pred}.",
                        {"right"},
                        0,
                    ),
                    (
                        f"The right jaws between {landmark_np} and the left gripper {close_pred}.",
                        set(),
                        1,
                    ),
                    (
                        f"The right jaws between the left gripper and {landmark_np} {open_pred}.",
                        {"right"},
                        0,
                    ),
                    (
                        f"The right jaws between the left gripper and {landmark_np} {close_pred}.",
                        set(),
                        1,
                    ),
                    (
                        f"The left jaws between {landmark_np} and the right gripper {close_pred}.",
                        {"left"},
                        0,
                    ),
                    (
                        f"The left jaws between {landmark_np} and the right gripper {open_pred}.",
                        set(),
                        1,
                    ),
                    (
                        f"The left jaws between the right gripper and {landmark_np} {close_pred}.",
                        {"left"},
                        0,
                    ),
                    (
                        f"The left jaws between the right gripper and {landmark_np} {open_pred}.",
                        set(),
                        1,
                    ),
                )
            ),
            (
                "The right jaws between the left gripper and the tray at the very back open wide.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the right gripper and the tray at the very back close tight.",
                {"left"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray with the red cup open and move back.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the right gripper and the tray with the red cup closed and moved back.",
                {"left"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray with the red cup open wide, and move back.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the right gripper and the tray with the red cup closed tight, then moved back.",
                {"left"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray with the red cup open wide to reach the cup.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray with the red cup open wide without touching the cup.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray with the red cup open wide, moving back.",
                {"right"},
                0,
            ),
            (
                "The right jaws between the left gripper and the tray with the red cup open wide, slowly moving back.",
                {"right"},
                0,
            ),
            (
                "The left jaws between the right gripper and the tray with the red cup closed tight, moving back.",
                {"left"},
                0,
            ),
            (
                "The left jaws between the right gripper and the tray with the red cup closed tight, slowly moving back.",
                {"left"},
                0,
            ),
            (
                "The right jaws hovering between the left gripper and the tray with the red cup open wide and move back.",
                {"right"},
                0,
            ),
            (
                "The left jaws hovering between the right gripper and the tray with the red cup closed tight and moved back.",
                {"left"},
                0,
            ),
            (
                "The left jaws hovering between the tray with its lid closed tight and the right gripper spread open.",
                set(),
                1,
            ),
            (
                "The right jaws hovering between the left gripper and the tray with its lid closed tight spread open.",
                {"right"},
                0,
            ),
            *(
                dyn_item
                for dyn_open in (
                    *(
                        f"{vf} open"
                        for forms in cot_synth._DYNAMIC_JAW_OPEN_VERB_PARADIGMS.values()
                        for vf in forms
                        if not vf.endswith("s") and not vf.endswith("ing")
                    ),
                    "have sprung open",
                    "have swung open",
                    "have fallen open",
                )
                for dyn_item in (
                    (
                        f"The left jaws between the tray with its lid closed tight and the right gripper {dyn_open}.",
                        set(),
                        1,
                    ),
                    (
                        f"The right jaws between the tray with its lid closed tight and the left gripper {dyn_open}.",
                        {"right"},
                        0,
                    ),
                    (
                        f"The left jaws between the right gripper and the tray with its lid closed tight {dyn_open}.",
                        set(),
                        1,
                    ),
                    (
                        f"The right jaws between the left gripper and the tray with its lid closed tight {dyn_open}.",
                        {"right"},
                        0,
                    ),
                )
            ),
            (
                "The right gripper has sprung open.",
                {"right"},
                0,
            ),
            (
                "The right gripper has fallen open.",
                {"right"},
                0,
            ),
            *(
                mod_item
                for pass_mod in (
                    "hovering",
                    "positioned",
                    "located",
                    "held",
                    "placed",
                    "kept",
                    "aligned",
                    "held in place",
                    "placed by the operator",
                    "positioned by the operator",
                    "put in place",
                    "firmly held in place",
                    "held in position",
                    "held in a fixed position",
                    "held in a fixed place",
                    "held by a clamp",
                )
                for mod_item in (
                    (
                        f"The right jaws {pass_mod} between the left gripper and the tray with the red cup open wide and move back.",
                        {"right"},
                        0,
                    ),
                    (
                        f"The left jaws {pass_mod} between the right gripper and the tray with the red cup closed tight and moved back.",
                        {"left"},
                        0,
                    ),
                    (
                        f"The right jaws {pass_mod} between the left gripper and the tray with the red cup close tight and move back.",
                        set(),
                        1,
                    ),
                    (
                        f"The left jaws {pass_mod} between the right gripper and the tray with the red cup open wide and move back.",
                        set(),
                        1,
                    ),
                )
            ),
            *(
                trans_item
                for trans_verb in (
                    "placed",
                    "positioned",
                    "put",
                    "set",
                    "held",
                    "kept",
                    "located",
                )
                for obj_np in (
                    "the cup",
                    "the cups",
                    "cups",
                    "red cups",
                    "cutlery",
                    "the cutlery",
                    "fruit",
                    "soap",
                    "tableware",
                    "tubing",
                    "the tubing",
                    "clothing",
                    "packaging",
                    "wiring",
                    "padding",
                )
                for trans_item in (
                    (
                        f"The right jaws {trans_verb} {obj_np} between the left gripper and the tray with its lid open wide.",
                        set(),
                        1,
                    ),
                    (
                        f"The left jaws {trans_verb} {obj_np} between the right gripper and the tray with its lid closed tight.",
                        set(),
                        1,
                    ),
                )
            ),
            (
                "The right jaws held by a clamp have sprung open.",
                {"right"},
                0,
            ),
            (
                "The right jaws held by a clamp have fallen open.",
                {"right"},
                0,
            ),
            (
                "The right jaws have sprung open near a clamp.",
                {"right"},
                0,
            ),
            (
                "The left gripper approaches the clamp.",
                set(),
                1,
            ),
            (
                "The left gripper moves toward a clamp.",
                set(),
                1,
            ),
            (
                "The left jaws move past the clamp.",
                set(),
                1,
            ),
            (
                "The left gripper holds the clamp.",
                set(),
                1,
            ),
            (
                "The left gripper approaches clamps.",
                set(),
                1,
            ),
            (
                "The left gripper approaches metal clamps.",
                set(),
                1,
            ),
            (
                "The left gripper approaches the metal clamps.",
                set(),
                1,
            ),
            (
                "The left gripper approaches aluminum clamps.",
                set(),
                1,
            ),
            (
                "The left gripper holds metal clamps.",
                set(),
                1,
            ),
            (
                "The left gripper approaches a bench clamp.",
                set(),
                1,
            ),
            (
                "The left jaws move past metal clamps.",
                set(),
                1,
            ),
            (
                "The right gripper triggers a latch release.",
                set(),
                1,
            ),
            (
                "The right jaws held by a spring clamp have sprung open.",
                {"right"},
                0,
            ),
            (
                "The left jaws clamp tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws above the tray clamp tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws above the tray pinch tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws above the red tray squeeze tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws near the table clamp tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws behind the block pinch tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws in a fixed position clamp tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws held by a fixture clamp tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws above the metal clamp pinch tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws holding the cup clamp tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws gripping the handle pinch tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws holding the cup squeeze tight.",
                {"left"},
                0,
            ),
            (
                "The left jaws that hold the cup clamp tight.",
                {"left"},
                0,
            ),
            (
                "The left gripper moves the clamp.",
                set(),
                1,
            ),
            (
                "The left gripper moves metal clamps.",
                set(),
                1,
            ),
            (
                "The left gripper rotates a metal clamp.",
                set(),
                1,
            ),
            (
                "The left gripper rotates a bench clamp.",
                set(),
                1,
            ),
            (
                "The left gripper picks up the clamp.",
                set(),
                1,
            ),
            (
                "The left gripper picks up metal clamps.",
                set(),
                1,
            ),
            (
                "The left gripper carries metal clamps.",
                set(),
                1,
            ),
            (
                "The left gripper supports the clamp.",
                set(),
                1,
            ),
            *(
                (
                    f"The left jaws {ing_mod} {close_vp}.",
                    {"left"},
                    0,
                )
                for ing_mod in (
                    "holding the tubing",
                    "gripping the wiring",
                    "holding the padding",
                    "holding the packaging",
                    "holding the door open",
                    "holding the door open and steady",
                    "holding the door open and rotating",
                    "holding the door open while rotating clockwise",
                    "that hold the tubing",
                    "that are holding the tubing",
                    "that are holding the tubing and the wiring",
                    "that are holding the tubing, the wiring and the cable",
                    "that are holding the tubing, the wiring, and the cable",
                    "that are moving and rotating the tool",
                    "that are holding the door open",
                    "that are holding the door open and steady",
                    "that are holding the door open while rotating",
                    "that are holding the door open while rotating clockwise",
                    "that are holding the door open while rotating counterclockwise",
                    "that are holding the door open and rotating",
                    "that are holding the door open and rotating slowly",
                    "that hold the door open",
                    "that hold the door open and steady",
                    "that are keeping the lid open",
                    "that are holding the cup",
                    "that are gripping the wiring",
                )
                for close_vp in (
                    "clamp tight",
                    "clamp shut",
                    "pinch shut",
                    "pinch the rod",
                    "squeeze tightly",
                    "squeeze together",
                    "close tightly",
                    "close completely",
                    "close around it",
                    "close around the handle",
                )
            ),
            *(
                (
                    f"The right jaws {open_ing_mod} open wide.",
                    {"right"},
                    0,
                )
                for open_ing_mod in (
                    "holding the metal rod",
                    "holding the rod with the blue label",
                    "that are holding the metal rod",
                    "that are rotating and holding the metal rod",
                    "that are rotating while holding the metal rod",
                    "that are no longer holding the rod",
                    "that have stopped holding the rod",
                    "that had stopped holding the metal rod",
                    "that are not holding the rod",
                    "that are holding and rotating the metal rod",
                    "that hold the metal rod",
                    "that are holding the tubing and the wiring",
                )
            ),
            (
                "The right jaws that have stopped holding the rod open by 10 mm.",
                {"right"},
                0,
            ),
            (
                "The right gripper, which keeps the lid open above the tray, moves forward.",
                set(),
                1,
            ),
            (
                "The right gripper, which keeps the lid open with a rod, moves forward.",
                set(),
                1,
            ),
            (
                "The right gripper, which keeps the lid open and steady, moves forward.",
                set(),
                1,
            ),
            *(
                (
                    f"The right gripper{res_subj_mod} {res_vp}.",
                    set(),
                    1,
                )
                for res_subj_mod in (
                    "",
                    " above the tray",
                    " that is above the tray",
                    ", which is above the tray,",
                    " that is holding the tubing and the wiring",
                    " that is rotating and holding the handle",
                )
                for res_vp in (
                    "holds the door open",
                    "keeps the lid open",
                    "kept the lid open",
                    "leaves the lid open",
                    "pushes the drawer closed",
                )
            ),
            *(
                (
                    f"The left gripper{subj_mod} {clamp_vp}.",
                    set(),
                    1,
                )
                for subj_mod in (
                    "",
                    " above the tray",
                    " above the tray and near the bowl",
                    " above the tray and next to the bowl",
                    " that is above the tray",
                    " that is above the tray and next to the bowl",
                    " that is next to the bowl",
                    " that hovers and rotates above the tray",
                    " that hovers above the tray and rotates",
                    " that hovers above the tray and rotates slowly",
                    ", which hovers above the tray,",
                    ", which hovers above the tray and rotates slowly,",
                    ", which hovers above the tray and rotates clockwise,",
                    ", which keeps the lid open,",
                    ", which keeps the lid open above the tray,",
                    ", which keeps the lid open with a rod,",
                    ", which keeps the lid open and steady,",
                    " that keeps the lid open above the tray",
                    " that keeps the lid open with a rod",
                    " that keeps the lid open and steady",
                    " holding the door open above the tray",
                    " holding the door open and steady",
                    " holding the door open and rotating",
                    " that rotates while holding the tubing",
                    " that holds the door open",
                    " that is holding the door open",
                    " that keeps the lid open",
                    " that is holding the tubing and the wiring",
                    " that is holding the tubing, the wiring, and the cable",
                    " holding the tubing",
                    " holding the door open",
                )
                for clamp_vp in (
                    "moves a bench clamp",
                    "moves two clamps together",
                    "picks up two C‑clamps together",
                    "is moving and rotating a bench clamp",
                )
            ),
            (
                "The left gripper moves a tubing clamp.",
                set(),
                1,
            ),
            (
                "The left gripper moves two clamps together.",
                set(),
                1,
            ),
            (
                "The left gripper moves the clamp together with the cup.",
                set(),
                1,
            ),
            (
                "The left gripper picks up two C-clamps together.",
                set(),
                1,
            ),
            (
                "The left gripper moves and rotates a bench clamp.",
                set(),
                1,
            ),
            (
                "The left gripper starts moving and rotating a bench clamp.",
                set(),
                1,
            ),
            (
                "The left gripper is moving and rotating a bench clamp.",
                set(),
                1,
            ),
            (
                "The left gripper picks up and moves metal clamps.",
                set(),
                1,
            ),
            (
                "The left gripper starts moving a bench clamp.",
                set(),
                1,
            ),
            (
                "The left gripper starts slowly moving a bench clamp.",
                set(),
                1,
            ),
            (
                "The left gripper begins to slowly move a tubing clamp.",
                set(),
                1,
            ),
            (
                "The left gripper moves a C-clamp.",
                set(),
                1,
            ),
            (
                "The left gripper moves a C‑clamp.",
                set(),
                1,
            ),
            (
                "The left gripper moves a heavy-duty clamp.",
                set(),
                1,
            ),
            (
                "The left gripper moves a quick-release clamp.",
                set(),
                1,
            ),
            (
                "The right gripper moves quick-release clamps.",
                set(),
                1,
            ),
            (
                "The left gripper rotates a C-clamp.",
                set(),
                1,
            ),
            (
                "The right jaws between the left gripper and the tray with its lid open wide held steady.",
                set(),
                1,
            ),
            (
                "The right jaws aligned between the left gripper and the tray with its lid open wide.",
                set(),
                1,
            ),
            (
                "The right jaws above and behind the left gripper now open.",
                {"right"},
                0,
            ),
            (
                "The left jaws above and behind the right gripper now close.",
                {"left"},
                0,
            ),
            (
                "The right jaws open above the tray and the door starts opening and then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door begins opening and then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it closes.",
                {"right"},
                0,
            ),
            (
                "The left jaws close around the handle and the door closes and then it opens.",
                {"left"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens before closing.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it moves back before closing.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it opens wider before closing.",
                {"right"},
                0,
            ),
            (
                "The left jaws close above the tray and the door closes and then it moves back before opening.",
                {"left"},
                0,
            ),
            (
                "The right jaws open above the tray and the doors open and then they move back before closing.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it moves and closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens, pauses, and then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens, pauses, then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens, pauses then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it moves then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it reverses and closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it changes direction and closes.",
                {"right"},
                0,
            ),
            (
                "The right gripper opens and then it moves back before closing.",
                set(),
                1,
            ),
            (
                "The right gripper opens, pauses then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens and then it reverses and closes.",
                set(),
                1,
            ),
            (
                "The right jaws open above the tray and the door opens, comes to a stop then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens, comes to rest then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens, comes to rest, then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it comes to rest and closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws open above the tray and the door opens and then it comes to rest then closes.",
                {"right"},
                0,
            ),
            (
                "The right gripper opens, comes to rest then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens and then it comes to rest and closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, approaches the box then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, approaches the box, then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, touches the box then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, approaches the door then closes.",
                set(),
                1,
            ),
            (
                "The left gripper closes, approaches the box then opens.",
                set(),
                1,
            ),
            (
                "The right gripper opens, hovers above the box then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, hovers above the box, then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, hovers above the cup then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, pauses above the box then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, presses against the door then closes.",
                set(),
                1,
            ),
            (
                "The right gripper opens, rests on the box then closes.",
                set(),
                1,
            ),
            (
                "The left gripper closes, hovers above the box then opens.",
                set(),
                1,
            ),
            (
                "The left gripper closes, pauses above the box then opens.",
                set(),
                1,
            ),
            (
                "The left gripper closes, presses against the door then opens.",
                set(),
                1,
            ),
            (
                "The left gripper closes, rests on the box then opens.",
                set(),
                1,
            ),
            (
                "The left jaws close above the tray and the box then opens.",
                {"left"},
                0,
            ),
            (
                "The right jaws open above the tray and the box then closes.",
                {"right"},
                0,
            ),
            (
                "The right jaws are both opening and the door starts opening and then closes.",
                {"right"},
                0,
            ),
            ("The right jaws above the tray open.", {"right"}, 0),
            ("The right jaws above the tray open the drawer.", set(), 1),
            ("The left jaws now close.", {"left"}, 0),
            ("The left gripper first closed.", {"left"}, 0),
            ("The left jaws above the tray close.", {"left"}, 0),
            ("The left gripper above the tray closed.", {"left"}, 0),
            (
                "The left jaws close around the handle and the doors then open.",
                {"left"},
                0,
            ),
            (
                "The left jaws close around the handle and the door on the right then opens.",
                {"left"},
                0,
            ),
            ("The right jaws pull the drawer open.", set(), 1),
            ("The right jaws open the drawer.", set(), 1),
            ("The right jaws open the drawer a little.", set(), 1),
            ("The right jaws open a wider drawer.", set(), 1),
            ("The right gripper opens the drawer.", set(), 1),
            ("The right jaws open a small bag.", set(), 1),
            ("The right jaws open a little bag.", set(), 1),
            ("The left jaws close the drawer.", set(), 1),
            ("The left jaws close the drawer all the way.", set(), 1),
            (
                "The left jaws close around the handle and pull the drawer open.",
                {"left"},
                0,
            ),
            (
                "The left jaws close around the handle and open the drawer.",
                {"left"},
                0,
            ),
            (
                "The left jaws close around the handle and open the drawer a little.",
                {"left"},
                0,
            ),
            (
                "The left jaws close around the handle and open a small drawer.",
                {"left"},
                0,
            ),
            (
                "The left jaws close around the handle and open a little drawer.",
                {"left"},
                0,
            ),
            (
                "The left gripper closes around the handle and opens the drawer.",
                {"left"},
                0,
            ),
            ("The left gripper closes its jaws tighter.", {"left"}, 0),
            ("The left gripper closes its jaws just a little tighter.", {"left"}, 0),
        )
    ):
        r12_j_out = tmp_path / f"out_r12_jaw_{idx_jcase}"
        r12_j_sum = run_batch_cot_synthesis(
            r12_jaw_pkt_file,
            r12_j_out,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                _R12JawDescStub(j_desc), embodiment_cfg=fa_cfg, strategy="2A"
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=1,
        )
        assert r12_j_sum["records_synthesized"] == exp_exported, j_desc
        assert r12_j_sum["quarantined_records"] == (1 - exp_exported), j_desc
        exported_rows = [
            json.loads(ln)
            for ln in (r12_j_out / "cot_actions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(exported_rows) == exp_exported, j_desc
        if exported_rows:
            assert exported_rows[0]["action"]["description"] == j_desc
        q_rows = [
            json.loads(ln)
            for ln in (r12_j_out / "quarantine.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        got_arms: set[str] = set()
        for qr in q_rows:
            for iss_d in qr.get("errors") or ():
                if (
                    iss_d.get("code") == "jaw_direction_conflict"
                    and iss_d.get("field") == "action.description"
                ):
                    det = str(iss_d.get("detail") or "")
                    if det.startswith("[left]"):
                        got_arms.add("left")
                    elif det.startswith("[right]"):
                        got_arms.add("right")
        assert got_arms == exp_conflict_arms, (j_desc, got_arms, exp_conflict_arms)

    # Round-39 formal `run_batch_cot_synthesis` verification for:
    # (1) Top-level `object_inventory.{objects,supports,ignored_background}` causal checks across `2A` and `2C + Auto`
    # (2) `2C` and `2C + Auto` Stage-1 (`cot_stage1_pre_state`) pre-state causal gate BEFORE Stage-2 (`action_cot_v1_3`) invocation
    r39_pkt0 = copy.deepcopy(r5_base_pkts[0])
    r39_s0 = int(r39_pkt0["start_frame"])
    r39_c0 = int(
        r39_pkt0.get("confirmed_frame")
        or r39_pkt0.get("action_end_frame")
        or r39_pkt0["end_frame"]
    )
    assert r39_c0 > r39_s0
    r39_pkt_file = tmp_path / "r39_obj_inv_pkt.jsonl"
    r39_pkt_file.write_text(json.dumps(r39_pkt0) + "\n", encoding="utf-8")

    r39_stage1_prompts: list[str] = []
    r39_stage2_prompts: list[str] = []

    class _R39StageAndInventoryStub:
        backend = "stub_r39"
        mode = "single_call"

        def __init__(
            self,
            *,
            stage1_sb_summary: str = "Holder rests upright on the mat.",
            stage1_inv_override: dict[str, list[str]] | None = None,
            stage2_inv_override: dict[str, list[str]] | None = None,
            obj_id_override: str = "wooden_holder",
            supported_by_override: str = "table",
            probe_reason: str = "r39_verify_hops",
            omit_stage1_sb_key: str | None = None,
        ) -> None:
            self._s1_sb_summary = stage1_sb_summary
            self._s1_inv = stage1_inv_override
            self._s2_inv = stage2_inv_override
            self._obj_id = obj_id_override
            self._supp_by = supported_by_override
            self._probe_reason = probe_reason
            self._omit_s1_sb_key = omit_stage1_sb_key

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            user_msgs = [
                str(m.get("content") or "")
                for m in req.messages
                if m.get("role") == "user"
            ]
            assert user_msgs
            user_txt = "\n".join(user_msgs)
            base_sb: dict[str, Any] = {
                "summary": self._s1_sb_summary,
                "grippers": {
                    "left": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 32.0,
                        "aperture_grade": "widely_open",
                    },
                    "right": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 28.0,
                        "aperture_grade": "widely_open",
                    },
                },
                "objects": [
                    {
                        "id": self._obj_id,
                        "state": "resting upright on table",
                        "held_by": None,
                        "supported_by": self._supp_by,
                        "contact_note": None,
                    }
                ],
                "relations": [f"{self._obj_id} rests on {self._supp_by}"],
            }
            clean_inv = {
                "objects": [self._obj_id],
                "supports": [self._supp_by],
                "ignored_background": [],
            }
            if req.schema_name.startswith("cot_stage1_pre_state"):
                r39_stage1_prompts.append(user_txt)
                s1_sb = copy.deepcopy(base_sb)
                if self._omit_s1_sb_key is not None:
                    s1_sb.pop(self._omit_s1_sb_key, None)
                ans: dict[str, object] = {
                    "state_before": s1_sb,
                    "object_inventory": copy.deepcopy(self._s1_inv or clean_inv),
                }
            else:
                r39_stage2_prompts.append(user_txt)
                s2_sb = copy.deepcopy(base_sb)
                s2_sb["summary"] = "Holder rests upright on the mat."
                ans = {
                    "state_before": s2_sb,
                    "action": {
                        "name": "Inspect wooden holder",
                        "phase": "goal_directed_transition",
                        "description": "The right arm hovers over the wooden holder.",
                    },
                    "result": {
                        "summary": "The wooden holder remains upright on the table.",
                        "outcome": "succeeded",
                        "state_changes": [f"{self._obj_id} rests on {self._supp_by}"],
                        "transition_reasoning": "No contact occurs while hovering above the table.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": "The wooden holder remains upright on the table.",
                        },
                    },
                    "object_inventory": copy.deepcopy(self._s2_inv or clean_inv),
                }
            if req.schema_name.endswith("_auto_probe"):
                wrapped = {
                    "answer": ans,
                    "probe": {
                        "needs_exploration": True,
                        "ambiguity_reason": self._probe_reason,
                    },
                }
                return InvokeResult(
                    text=json.dumps(wrapped),
                    data=wrapped,
                    usage=TokenUsage(
                        input_tokens=80, output_tokens=30, total_tokens=110
                    ),
                    backend="stub_r39",
                    mode="single_call",
                )
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=90, output_tokens=35, total_tokens=125),
                backend="stub_r39",
                mode="single_call",
            )

    # (1) Final top-level `object_inventory` causal checks across all 3 arrays × `2A` and `2C + Auto`:
    for inv_k in ("objects", "supports", "ignored_background"):
        for case_tag, inv_item, exp_ok in (
            (
                "ok_start",
                f"wooden_tray_at_frame_{r39_s0} visible in frame {r39_s0}",
                True,
            ),
            (
                "ok_conf",
                f"wooden_tray_at_frame_{r39_c0} visible in frame {r39_c0}",
                True,
            ),
            ("bad_future", f"wooden_tray visible in frame {r39_c0 + 10}", False),
            ("bad_tbd", f"wooden_tray visible in frames [{r39_s0}, TBD]", False),
        ):
            s2_inv = {
                "objects": ["wooden_holder"],
                "supports": ["table"],
                "ignored_background": [],
            }
            s2_inv[inv_k] = [*s2_inv[inv_k], inv_item]
            for strat_tag in ("2A", "2C_auto"):
                r39_stage1_prompts.clear()
                r39_stage2_prompts.clear()
                stub = _R39StageAndInventoryStub(stage2_inv_override=s2_inv)
                inv_obj = (
                    AutoEscalatingInvoker(stub, escalation=None)
                    if strat_tag == "2C_auto"
                    else stub
                )
                strat_name = "2C" if strat_tag == "2C_auto" else "2A"
                out_dir = tmp_path / f"out_r39_fin_{inv_k}_{case_tag}_{strat_tag}"
                s_res = run_batch_cot_synthesis(
                    r39_pkt_file,
                    out_dir,
                    source="fineart",
                    synthesizer=CausalCotSynthesizer(
                        inv_obj, embodiment_cfg=fa_cfg, strategy=strat_name
                    ),
                    embodiment_cfg=fa_cfg,
                    data_dir=tmp_path,
                    limit=1,
                )
                if exp_ok:
                    assert s_res["records_synthesized"] == 1, (
                        inv_k,
                        case_tag,
                        strat_tag,
                    )
                    assert s_res["quarantined_records"] == 0, (
                        inv_k,
                        case_tag,
                        strat_tag,
                    )
                else:
                    assert s_res["records_synthesized"] == 0, (
                        inv_k,
                        case_tag,
                        strat_tag,
                    )
                    assert s_res["quarantined_records"] == 1, (
                        inv_k,
                        case_tag,
                        strat_tag,
                    )
                    q_items = [
                        json.loads(ln)
                        for ln in (out_dir / "quarantine.jsonl")
                        .read_text(encoding="utf-8")
                        .splitlines()
                        if ln.strip()
                    ]
                    assert any(
                        e.get("code") == "future_frame_citation"
                        and str(e.get("field") or "").startswith(
                            f"object_inventory.{inv_k}["
                        )
                        for e in (q_items[0].get("errors") or ())
                    ), (inv_k, case_tag, strat_tag, q_items)

    # (2) Stage-1 (`cot_stage1_pre_state`) pre-state causal gate BEFORE Stage-2 (`action_cot_v1_3`) across plain `2C` and `2C + Auto`:
    s1_gate_cases: list[tuple[str, str, dict[str, list[str]] | None, bool]] = [
        (
            "s1_ok_at_start",
            f"Holder rests upright on the mat in frame {r39_s0}.",
            {
                "objects": ["wooden_holder"],
                "supports": ["table"],
                "ignored_background": [f"blue towel visible in frame {r39_s0}"],
            },
            True,
        ),
        (
            "s1_sb_exceeds_start_at_conf",
            f"R39_S1_TAINT Contact is visible in frame {r39_c0}.",
            None,
            False,
        ),
        (
            "s1_sb_exceeds_conf",
            f"R39_S1_TAINT Contact is visible in frame {r39_c0 + 10}.",
            None,
            False,
        ),
        (
            "s1_sb_spoiler",
            "R39_S1_TAINT The right gripper will grasp the holder next.",
            None,
            False,
        ),
    ]
    for inv_k in ("objects", "supports", "ignored_background"):
        for bad_f_tag, bad_f_txt in (
            ("at_conf", f"R39_S1_TAINT item visible in frame {r39_c0}"),
            ("past_conf", f"R39_S1_TAINT item visible in frame {r39_c0 + 10}"),
            ("tbd", f"R39_S1_TAINT item visible in frames [{r39_s0}, TBD]"),
        ):
            bad_s1_inv = {
                "objects": ["wooden_holder"],
                "supports": ["table"],
                "ignored_background": [],
            }
            bad_s1_inv[inv_k] = [*bad_s1_inv[inv_k], bad_f_txt]
            s1_gate_cases.append(
                (
                    f"s1_inv_{inv_k}_{bad_f_tag}",
                    "Holder rests upright on the mat.",
                    bad_s1_inv,
                    False,
                )
            )

    for s1_tag, s1_sb_txt, s1_inv_dict, exp_s1_ok in s1_gate_cases:
        for mode_tag, exp_s1_calls, exp_s2_calls in (
            ("2C_plain", 1, 1 if exp_s1_ok else 0),
            ("2C_auto", 2, 2 if exp_s1_ok else 0),
        ):
            r39_stage1_prompts.clear()
            r39_stage2_prompts.clear()
            stub = _R39StageAndInventoryStub(
                stage1_sb_summary=s1_sb_txt,
                stage1_inv_override=s1_inv_dict,
            )
            inv_obj = (
                AutoEscalatingInvoker(stub, escalation=None)
                if mode_tag == "2C_auto"
                else stub
            )
            out_dir = tmp_path / f"out_r39_s1gate_{s1_tag}_{mode_tag}"
            s_res = run_batch_cot_synthesis(
                r39_pkt_file,
                out_dir,
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    inv_obj, embodiment_cfg=fa_cfg, strategy="2C"
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            assert len(r39_stage1_prompts) == exp_s1_calls, (s1_tag, mode_tag)
            assert len(r39_stage2_prompts) == exp_s2_calls, (
                s1_tag,
                mode_tag,
                r39_stage2_prompts,
            )
            assert all("R39_S1_TAINT" not in p for p in r39_stage2_prompts), (
                s1_tag,
                mode_tag,
            )
            audit_rows = [
                json.loads(ln)
                for ln in (out_dir / "causal_audit.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if ln.strip()
            ]
            assert len(audit_rows) == 1
            assert audit_rows[0]["calls"] == exp_s1_calls + exp_s2_calls, (
                s1_tag,
                mode_tag,
                audit_rows[0],
            )
            assert audit_rows[0]["usage_metered"] is True
            if exp_s1_ok:
                assert s_res["records_synthesized"] == 1, (s1_tag, mode_tag)
                assert s_res["quarantined_records"] == 0, (s1_tag, mode_tag)
            else:
                assert s_res["records_synthesized"] == 0, (s1_tag, mode_tag)
                assert s_res["quarantined_records"] == 1, (s1_tag, mode_tag)

    # (3) Round-40 exact `_analyze_frame_citations` unit-exclusion & spatial-frame assertions (`T6`, `T9..T16`):
    for exact_txt, exp_cited, exp_inc in (
        ("The release keyframe has an ID of 210.", [210], False),
        ("The release keyframe has an ID of TBD.", [], True),
        (
            "The gripper stays still from frame 191 through the 210th pre-processed video frame.",
            [191, 210],
            False,
        ),
        (
            "The gripper stays still from frame 191 through the 210th high-resolution video frame.",
            [191, 210],
            False,
        ),
        (
            "The gripper pauses in video frame 210 — 3 mm above the tray.",
            [210],
            False,
        ),
        (
            "The gripper pauses in video frame 191, 210–220 mm above the tray.",
            [191],
            False,
        ),
        (
            "The gripper is visible in frame 191 through about 3–5 mm of glass.",
            [191],
            False,
        ),
        (
            "The gripper is visible in frame 191 through about 210–220 mm of glass.",
            [191],
            False,
        ),
        (
            "The left gripper holds the first door frame with a frame ID of 210.",
            [],
            False,
        ),
        (
            "The left gripper holds the door frame with a frame ID of 12 in video frame 210.",
            [210],
            False,
        ),
        (
            "The gripper pose is expressed in reference frames with frame IDs 208 and 210.",
            [],
            False,
        ),
        ('The release keyframe has an ID of "210".', [210], False),
        ('The release keyframe has an ID of "TBD".', [], True),
        ("The gripper pauses in frame `210`.", [210], False),
        (
            "The gripper stays still from frame 191 through the 210th original video frame.",
            [191, 210],
            False,
        ),
        (
            "The gripper stays still from frame 191 through the 210th high resolution video frame.",
            [191, 210],
            False,
        ),
        (
            "The left gripper holds the first door frame whose frame ID is 210.",
            [],
            False,
        ),
        (
            "The gripper pauses in video frame 191, 210 ± 5 mm above the tray.",
            [191],
            False,
        ),
        (
            "The gripper is visible in frame 191 through about 210–220 µm of glass.",
            [191],
            False,
        ),
        ('The tray is visible in frames "191–210".', [191, 210], False),
        ('The tray is visible in frames "191"–"210".', [191, 210], False),
        ('The tray is visible in frames "191, 210".', [191, 210], False),
        ('The release keyframe has an ID of "N/A".', [], True),
        (
            "The gripper stays still from frame 191 through the 210th 4K video frame.",
            [191, 210],
            False,
        ),
        ("The tray is visible in the 210th 1080p video frame.", [210], False),
        ("The gripper holds a door frame (frame ID: 210).", [], False),
        (
            "The gripper holds a door frame (frame ID: 210) in video frame 191.",
            [191],
            False,
        ),
        (
            "The gripper pauses in video frame 191, 210 ± .5 mm above the tray.",
            [191],
            False,
        ),
        ("At frame 191, 210 N of force is applied to the handle.", [191], False),
        ('The tray is visible in video frame (ID: "191").', [191], False),
    ):
        assert cot_synth._analyze_frame_citations(exact_txt) == (
            exp_cited,
            exp_inc,
        ), exact_txt

    # (4) Structural identifiers (`state_before.objects[0].id` & `supported_by`) across `2A`, plain `2C`, and `2C + Auto`:
    for id_fld, id_tag, id_val, exp_id_ok in (
        ("id", "ok_num", f"wooden_tray_{r39_c0 + 20}", True),
        ("id", "ok_start_f", f"wooden_tray_seen_in_frame_{r39_s0}", True),
        ("id", "bad_future_f", f"wooden_tray_seen_in_frame_{r39_c0 + 20}", False),
        ("id", "bad_tbd_f", "wooden_tray_seen_in_frame_tbd", False),
        ("supported_by", "ok_num", f"wooden_tray_{r39_c0 + 20}", True),
        ("supported_by", "ok_start_f", f"wooden_tray_seen_in_frame_{r39_s0}", True),
        (
            "supported_by",
            "bad_future_f",
            f"wooden_tray_seen_in_frame_{r39_c0 + 20}",
            False,
        ),
        ("supported_by", "bad_tbd_f", "wooden_tray_seen_in_frame_tbd", False),
    ):
        for strat_m in ("2A", "2C_plain", "2C_auto"):
            r39_stage1_prompts.clear()
            r39_stage2_prompts.clear()
            clean_s2_only_inv = {
                "objects": ["wooden_holder"],
                "supports": ["table"],
                "ignored_background": [],
            }
            stub_id = _R39StageAndInventoryStub(
                obj_id_override=(id_val if id_fld == "id" else "wooden_holder"),
                supported_by_override=(id_val if id_fld == "supported_by" else "table"),
                stage1_inv_override=clean_s2_only_inv,
                stage2_inv_override=clean_s2_only_inv,
            )
            inv_id = (
                AutoEscalatingInvoker(stub_id, escalation=None)
                if strat_m == "2C_auto"
                else stub_id
            )
            s_id_res = run_batch_cot_synthesis(
                r39_pkt_file,
                tmp_path / f"out_r40_id_{id_fld}_{id_tag}_{strat_m}",
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    inv_id,
                    embodiment_cfg=fa_cfg,
                    strategy=("2A" if strat_m == "2A" else "2C"),
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            if exp_id_ok:
                assert s_id_res["records_synthesized"] == 1, (id_fld, id_tag, strat_m)
                assert s_id_res["quarantined_records"] == 0, (id_fld, id_tag, strat_m)
            else:
                assert s_id_res["records_synthesized"] == 0, (id_fld, id_tag, strat_m)
                assert s_id_res["quarantined_records"] == 1, (id_fld, id_tag, strat_m)
                if strat_m != "2A":
                    assert r39_stage2_prompts == [], (id_fld, id_tag, strat_m)

    # (5) `Auto` escalation `ambiguity_reason` causal gate across `2C + Auto` and `2A + Auto`:
    for rsn_tag, rsn_txt, exp_rsn_kept in (
        ("ok_start", f"R40_RSN_OK Check contact at frame {r39_s0}.", True),
        ("bad_future", f"R40_RSN_TAINT Check towel in frame {r39_c0 + 20}.", False),
        (
            "bad_quoted_f",
            f'R40_RSN_TAINT keyframe has an ID of "{r39_c0 + 20}".',
            False,
        ),
        ("bad_quoted_tbd", 'R40_RSN_TAINT keyframe has an ID of "TBD".', False),
        (
            "bad_orig_vf",
            f"R40_RSN_TAINT Check the {r39_c0 + 20}th original video frame.",
            False,
        ),
        (
            "bad_hires_vf",
            f"R40_RSN_TAINT Check the {r39_c0 + 20}th high resolution video frame.",
            False,
        ),
        ("bad_tbd", "R40_RSN_TAINT Check towel in frame TBD.", False),
        ("bad_q", "R40_RSN_TAINT Check towel in frame ?.", False),
    ):
        for auto_strat in ("2C", "2A"):
            r39_stage1_prompts.clear()
            r39_stage2_prompts.clear()
            stub_rsn = _R39StageAndInventoryStub(probe_reason=rsn_txt)
            out_rsn = tmp_path / f"out_r40_rsn_{rsn_tag}_{auto_strat}"
            s_rsn_res = run_batch_cot_synthesis(
                r39_pkt_file,
                out_rsn,
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    AutoEscalatingInvoker(stub_rsn, escalation=None),
                    embodiment_cfg=fa_cfg,
                    strategy=auto_strat,
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            assert s_rsn_res["records_synthesized"] == 1
            all_seen_user_prompts = [*r39_stage1_prompts, *r39_stage2_prompts]
            if exp_rsn_kept:
                assert any("R40_RSN_OK" in p for p in all_seen_user_prompts), (
                    rsn_tag,
                    auto_strat,
                )
            else:
                assert all("R40_RSN_TAINT" not in p for p in all_seen_user_prompts), (
                    rsn_tag,
                    auto_strat,
                    all_seen_user_prompts,
                )

    # (6) Custom `ModelInvoker` omitting Stage-1 required `state_before.{summary,objects,relations,grippers}`:
    for miss_k in ("summary", "objects", "relations", "grippers"):
        r39_stage1_prompts.clear()
        r39_stage2_prompts.clear()
        stub_miss = _R39StageAndInventoryStub(omit_stage1_sb_key=miss_k)
        s_miss_res = run_batch_cot_synthesis(
            r39_pkt_file,
            tmp_path / f"out_r40_miss_{miss_k}",
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                stub_miss, embodiment_cfg=fa_cfg, strategy="2C"
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=1,
        )
        assert len(r39_stage1_prompts) == 1, miss_k
        assert r39_stage2_prompts == [], miss_k
        assert s_miss_res["records_synthesized"] == 0, miss_k
        assert s_miss_res["quarantined_records"] == 1, miss_k

    # (7) Round-41 verification:
    # (7a) `window_handoff` & `prior_memory` `object_states` dict keys (`wooden_tray_seen_in_frame_*` vs `wooden_tray_210`):
    for map_oid_tag, map_oid_key, exp_map_ok in (
        ("ok_num", f"wooden_tray_{r39_c0 + 20}", True),
        ("ok_start", f"wooden_tray_seen_in_frame_{r39_s0}", True),
        ("bad_future", f"wooden_tray_seen_in_frame_{r39_c0 + 20}", False),
        ("bad_tbd", "wooden_tray_seen_in_frame_tbd", False),
    ):
        wh_map_pkt = copy.deepcopy(r39_pkt0)
        wh_map_pkt["window_handoff"] = {
            "handoff_frame": r39_s0,
            "boundary_state": {
                "object_states": {map_oid_key: "R41_WH_OBJKEY_MARKER resting on table"}
            },
        }
        wh_map_file = tmp_path / f"r41_wh_map_{map_oid_tag}.jsonl"
        wh_map_file.write_text(json.dumps(wh_map_pkt) + "\n", encoding="utf-8")
        for strat_wh in ("2A", "2C_auto"):
            r39_stage1_prompts.clear()
            r39_stage2_prompts.clear()
            stub_wh = _R39StageAndInventoryStub()
            inv_wh = (
                AutoEscalatingInvoker(stub_wh, escalation=None)
                if strat_wh == "2C_auto"
                else stub_wh
            )
            run_batch_cot_synthesis(
                wh_map_file,
                tmp_path / f"out_r41_whmap_{map_oid_tag}_{strat_wh}",
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    inv_wh,
                    embodiment_cfg=fa_cfg,
                    strategy=("2C" if strat_wh == "2C_auto" else "2A"),
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            seen_wh = [*r39_stage1_prompts, *r39_stage2_prompts]
            assert len(seen_wh) == (4 if strat_wh == "2C_auto" else 1)
            if exp_map_ok:
                assert all("R41_WH_OBJKEY_MARKER" in p for p in seen_wh), (
                    map_oid_tag,
                    strat_wh,
                )
            else:
                assert all("R41_WH_OBJKEY_MARKER" not in p for p in seen_wh), (
                    map_oid_tag,
                    strat_wh,
                )
        pm_map_entry = {
            "action_index": 0,
            "confirmed_frame": r39_s0,
            "memory_status": "confirmed",
            "text": "R41_PM_OBJKEY_MARKER tray stable.",
            "object_states": {map_oid_key: "resting on table"},
        }
        assert (
            cot_synth._is_causally_safe_prior_memory_entry(
                pm_map_entry, start_frame=r39_s0
            )
            is exp_map_ok
        ), map_oid_tag

    # (7b) Stage-1 `object_inventory.objects` snake_case spoiler (`wooden_tray_will_be_released`, `wooden_tray_will_fall`) blocked before Stage 2:
    for bad_sp_tok in ("wooden_tray_will_be_released", "wooden_tray_will_fall"):
        for sp_mode in ("2C_plain", "2C_auto"):
            r39_stage1_prompts.clear()
            r39_stage2_prompts.clear()
            stub_sp = _R39StageAndInventoryStub(
                stage1_inv_override={
                    "objects": ["wooden_holder", bad_sp_tok],
                    "supports": ["table"],
                    "ignored_background": [],
                }
            )
            inv_sp = (
                AutoEscalatingInvoker(stub_sp, escalation=None)
                if sp_mode == "2C_auto"
                else stub_sp
            )
            s_sp_res = run_batch_cot_synthesis(
                r39_pkt_file,
                tmp_path / f"out_r41_sp_{bad_sp_tok}_{sp_mode}",
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    inv_sp, embodiment_cfg=fa_cfg, strategy="2C"
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            assert r39_stage2_prompts == [], (bad_sp_tok, sp_mode)
            assert s_sp_res["records_synthesized"] == 0
            assert s_sp_res["quarantined_records"] == 1

    # (7c) Two-packet batch resilience, authoritative pipeline fields, nested required fields, and `memory_status` consistency:
    two_pkt_file = r5_endash_file

    class _R41SecondPacketFaultStub:
        backend = "stub_r41"
        mode = "single_call"

        def __init__(self, fault_kind: str) -> None:
            self._fault_kind = fault_kind
            self._pkt_seen = 0

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in req.messages
                if m.get("role") == "user"
            )
            is_second_pkt = '"start_frame":19' in u_txt.replace(" ", "")
            base_sb: dict[str, Any] = {
                "summary": "Holder rests upright on the mat.",
                "grippers": {
                    "left": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 32.0,
                        "aperture_grade": "widely_open",
                    },
                    "right": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 28.0,
                        "aperture_grade": "widely_open",
                    },
                },
                "objects": [
                    {
                        "id": "wooden_holder",
                        "state": "resting upright on table",
                        "held_by": None,
                        "supported_by": "table",
                        "contact_note": None,
                    }
                ],
                "relations": ["wooden_holder rests on table"],
            }
            clean_inv = {
                "objects": ["wooden_holder"],
                "supports": ["table"],
                "ignored_background": [],
            }
            if req.schema_name.startswith("cot_stage1_pre_state"):
                ans: dict[str, Any] = {
                    "state_before": copy.deepcopy(base_sb),
                    "object_inventory": copy.deepcopy(clean_inv),
                }
                if is_second_pkt:
                    if self._fault_kind == "s1_miss_summary":
                        ans["state_before"].pop("summary", None)
                    elif self._fault_kind == "s1_relations_int":
                        ans["state_before"]["relations"] = 1
                    elif self._fault_kind == "s1_miss_grip_contact":
                        ans["state_before"]["grippers"]["left"].pop("contact_state")
                    elif self._fault_kind == "s1_miss_obj_supp":
                        ans["state_before"]["objects"][0].pop("supported_by")
                    elif self._fault_kind == "s1_inject_prior_mem":
                        ans["state_before"]["prior_memory"] = [
                            {
                                "action_index": 0,
                                "confirmed_frame": 999,
                                "memory_status": "confirmed",
                                "text": "FAKE_PRIOR",
                            }
                        ]
            else:
                ans = {
                    "state_before": copy.deepcopy(base_sb),
                    "action": {
                        "name": "Inspect wooden holder",
                        "phase": "goal_directed_transition",
                        "description": "The right arm hovers over the wooden holder.",
                    },
                    "result": {
                        "summary": "The wooden holder remains upright on the table.",
                        "outcome": "succeeded",
                        "state_changes": ["wooden_holder rests on table"],
                        "transition_reasoning": "No contact occurs while hovering above the table.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": "R41_PKT1_CLEAN_MEM wooden holder upright.",
                        },
                    },
                    "object_inventory": copy.deepcopy(clean_inv),
                }
                if is_second_pkt:
                    if self._fault_kind == "s2_state_changes_bool":
                        ans["result"]["state_changes"] = True
                    elif self._fault_kind == "s2_overwrite_conf_and_ev":
                        ans["result"]["action_end_frame"] = 210
                        ans["result"]["confirmed_frame"] = 210
                        ans["result"]["summary"] = "The tray is visible in frame 210."
                        ans["result"]["evidence"] = [
                            {"frame": 210, "image": "fake_210.jpg", "camera": "cam"}
                        ]
                    elif self._fault_kind == "s2_miss_mem_status":
                        ans["result"]["memory_update"].pop("memory_status")
                    elif self._fault_kind == "s2_invalid_mem_status":
                        ans["result"]["memory_update"]["memory_status"] = "INVALID"
            if req.schema_name.endswith("_auto_probe"):
                wrapped = {
                    "answer": ans,
                    "probe": {
                        "needs_exploration": True,
                        "ambiguity_reason": "Check holder posture.",
                    },
                }
                return InvokeResult(
                    text=json.dumps(wrapped),
                    data=wrapped,
                    usage=TokenUsage(
                        input_tokens=80, output_tokens=30, total_tokens=110
                    ),
                    backend="stub_r41",
                    mode="single_call",
                )
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=90, output_tokens=35, total_tokens=125),
                backend="stub_r41",
                mode="single_call",
            )

    for fault_k, strat_f, use_auto, exp_tot_calls in (
        ("s1_miss_summary", "2C", True, 5),
        ("s1_relations_int", "2C", False, 3),
        ("s1_miss_grip_contact", "2C", False, 3),
        ("s1_miss_obj_supp", "2C", False, 3),
        ("s1_inject_prior_mem", "2C", False, 3),
        ("s2_state_changes_bool", "2A", False, 2),
        ("s2_overwrite_conf_and_ev", "2A", False, 2),
        ("s2_overwrite_conf_and_ev", "2C", False, 4),
        ("s2_miss_mem_status", "2A", False, 2),
        ("s2_invalid_mem_status", "2A", False, 2),
    ):
        stub_f = _R41SecondPacketFaultStub(fault_k)
        inv_f: Any = (
            AutoEscalatingInvoker(stub_f, escalation=None) if use_auto else stub_f
        )
        out_f = tmp_path / f"out_r41_fault_{fault_k}_{strat_f}_{int(use_auto)}"
        sum_f = run_batch_cot_synthesis(
            two_pkt_file,
            out_f,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                inv_f, embodiment_cfg=fa_cfg, strategy=strat_f
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
            max_total_tokens=50000,
        )
        assert sum_f["records_synthesized"] == 1, (fault_k, strat_f, use_auto, sum_f)
        assert sum_f["quarantined_records"] == 1, (fault_k, strat_f, use_auto, sum_f)
        assert sum_f["total_calls"] == exp_tot_calls, (
            fault_k,
            strat_f,
            use_auto,
            sum_f,
        )
        assert sum_f["usage_metered"] is True
        f_audits = [
            json.loads(ln)
            for ln in (out_f / "causal_audit.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(f_audits) == 2
        assert f_audits[0]["status"] == "accepted"
        assert f_audits[1]["status"] == "quarantined_hard_error"

    # Direct `compile_episode_cot` check: missing or invalid `memory_status` on `wmllm_action_cot/*` NEVER enters downstream `prior_memory`:
    comp_a0 = copy.deepcopy(r12_d_rows[0])
    comp_a1 = copy.deepcopy(r12_d_rows[1])
    for bad_ms in (None, "INVALID", "uncertain"):
        a0_mut = copy.deepcopy(comp_a0)
        if bad_ms is None:
            a0_mut["result"]["memory_update"].pop("memory_status", None)
        else:
            a0_mut["result"]["memory_update"]["memory_status"] = bad_ms
        compiled_pair = compile_episode_cot([a0_mut, copy.deepcopy(comp_a1)])
        assert compiled_pair[1]["state_before"]["prior_memory"] == [], bad_ms

    # (8) Round-42 verification:
    # (8a) Formal batch verification of `T25..T33` across `memory_update.text` -> downstream `prior_memory`,
    #      `state_before.summary`, `window_handoff.boundary_state.summary`, and `Auto` `ambiguity_reason`:
    r42_pair_pkts = [
        {
            **clean_t0,
            "group": "fineart:r42_t",
            "action_index": 5,
            "start_frame": 10,
            "action_end_frame": 19,
            "confirmed_frame": 19,
            "process_frames": [10, 19],
        },
        {
            **clean_t0,
            "group": "fineart:r42_t",
            "action_index": 6,
            "start_frame": 19,
            "action_end_frame": 28,
            "confirmed_frame": 28,
            "process_frames": [19, 28],
        },
    ]
    r42_t_cases = (
        ("t25_qrange", 'R42_TMARK The tray is visible in frames "10–40".', False),
        ("t26_qlist", 'R42_TMARK The tray is visible in frames "10, 40".', False),
        ("t27_qna", 'R42_TMARK The release keyframe has an ID of "N/A".', False),
        (
            "t28_4kvf",
            "R42_TMARK The gripper stays still from frame 10 through the 40th 4K video frame.",
            False,
        ),
        (
            "t29_1080pvf",
            "R42_TMARK The tray is visible in the 40th 1080p video frame.",
            False,
        ),
        (
            "t30_door_paren",
            "R42_TMARK The gripper holds a door frame (frame ID: 40).",
            True,
        ),
        (
            "t31_dot_tol",
            "R42_TMARK The gripper pauses in video frame 10, 40 ± .5 mm above the tray.",
            True,
        ),
        (
            "t32_newton",
            "R42_TMARK At frame 10, 40 N of force is applied to the handle.",
            True,
        ),
        (
            "t33_paren_id",
            'R42_TMARK The tray is visible in video frame (ID: "10").',
            True,
        ),
    )

    class _R42TemporalBatchStub:
        backend = "stub_r42_t"
        mode = "single_call"

        def __init__(self, *, mode_slot: str, txt: str) -> None:
            self._mode_slot = mode_slot
            self._txt = txt
            self.seen_user_msgs: list[str] = []

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in req.messages
                if m.get("role") == "user"
            )
            self.seen_user_msgs.append(u_txt)
            is_act6 = '"start_frame":19' in u_txt.replace(" ", "")
            sb_sum = (
                self._txt
                if (self._mode_slot == "sb_act6" and is_act6)
                else "Holder rests upright on the mat."
            )
            mem_t = (
                self._txt
                if (self._mode_slot == "mem_act5" and not is_act6)
                else "Wooden holder remains upright on the mat."
            )
            sb_obj = {
                "summary": sb_sum,
                "grippers": {
                    "left": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 32.0,
                        "aperture_grade": "widely_open",
                    },
                    "right": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 28.0,
                        "aperture_grade": "widely_open",
                    },
                },
                "objects": [
                    {
                        "id": "wooden_holder",
                        "state": "resting upright on table",
                        "held_by": None,
                        "supported_by": "table",
                        "contact_note": None,
                    }
                ],
                "relations": ["wooden_holder rests on table"],
            }
            inv_obj = {
                "objects": ["wooden_holder"],
                "supports": ["table"],
                "ignored_background": [],
            }
            if req.schema_name.startswith("cot_stage1_pre_state"):
                ans: dict[str, Any] = {
                    "state_before": sb_obj,
                    "object_inventory": inv_obj,
                }
            else:
                ans = {
                    "state_before": sb_obj,
                    "action": {
                        "name": "Inspect wooden holder",
                        "phase": "goal_directed_transition",
                        "description": "The right arm hovers over the wooden holder.",
                    },
                    "result": {
                        "summary": "The wooden holder remains upright on the table.",
                        "outcome": "succeeded",
                        "state_changes": ["wooden_holder rests on table"],
                        "transition_reasoning": "No contact occurs while hovering above the table.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": mem_t,
                        },
                    },
                    "object_inventory": inv_obj,
                }
            if req.schema_name.endswith("_auto_probe"):
                p_reason = (
                    self._txt if self._mode_slot == "auto_reason" else "Check holder."
                )
                wrapped = {
                    "answer": ans,
                    "probe": {
                        "needs_exploration": True,
                        "ambiguity_reason": p_reason,
                    },
                }
                return InvokeResult(
                    text=json.dumps(wrapped),
                    data=wrapped,
                    usage=TokenUsage(
                        input_tokens=80, output_tokens=30, total_tokens=110
                    ),
                    backend="stub_r42_t",
                    mode="single_call",
                )
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=90, output_tokens=35, total_tokens=125),
                backend="stub_r42_t",
                mode="single_call",
            )

    r42_pair_file = tmp_path / "r42_pair.jsonl"
    r42_pair_file.write_text(
        "\n".join(json.dumps(p) for p in r42_pair_pkts) + "\n", encoding="utf-8"
    )
    for t_tag, t_txt, exp_t_ok in r42_t_cases:
        for strat_t in ("2A_auto", "2C_auto"):
            strat_base = "2A" if strat_t == "2A_auto" else "2C"
            # 1) Action 5 `memory_update.text` -> Action 6 prompts & compiled `prior_memory`
            st_mem = _R42TemporalBatchStub(mode_slot="mem_act5", txt=t_txt)
            out_mem = tmp_path / f"out_r42_mem_{t_tag}_{strat_t}"
            sum_mem = run_batch_cot_synthesis(
                r42_pair_file,
                out_mem,
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    AutoEscalatingInvoker(st_mem, escalation=None),
                    embodiment_cfg=fa_cfg,
                    strategy=strat_base,
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=2,
            )
            exported_mem = [
                json.loads(ln)
                for ln in (out_mem / "cot_actions.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if ln.strip()
            ]
            if exp_t_ok:
                assert sum_mem["records_synthesized"] == 2, (t_tag, strat_t)
                assert "R42_TMARK" in json.dumps(
                    exported_mem[1]["state_before"]["prior_memory"]
                )
            else:
                assert sum_mem["records_synthesized"] == 1, (t_tag, strat_t)
                assert sum_mem["quarantined_records"] == 1, (t_tag, strat_t)
                assert exported_mem[0]["state_before"]["prior_memory"] == []
                assert all("R42_TMARK" not in m for m in st_mem.seen_user_msgs), (
                    t_tag,
                    strat_t,
                )

            # 2) Action 6 `state_before.summary`
            st_sb = _R42TemporalBatchStub(mode_slot="sb_act6", txt=t_txt)
            out_sb = tmp_path / f"out_r42_sb_{t_tag}_{strat_t}"
            sum_sb = run_batch_cot_synthesis(
                r42_pair_file,
                out_sb,
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    AutoEscalatingInvoker(st_sb, escalation=None),
                    embodiment_cfg=fa_cfg,
                    strategy=strat_base,
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=2,
            )
            assert sum_sb["records_synthesized"] == (2 if exp_t_ok else 1), (
                t_tag,
                strat_t,
            )

            # 3) `window_handoff.boundary_state.summary` & 4) `Auto` `ambiguity_reason`
            wh_t_pkt = copy.deepcopy(r42_pair_pkts[1])
            wh_t_pkt["window_handoff"] = {
                "handoff_frame": 19,
                "boundary_state": {"summary": t_txt},
            }
            wh_t_file = tmp_path / f"r42_wh_{t_tag}_{strat_t}.jsonl"
            wh_t_file.write_text(json.dumps(wh_t_pkt) + "\n", encoding="utf-8")
            st_wh = _R42TemporalBatchStub(mode_slot="clean", txt=t_txt)
            run_batch_cot_synthesis(
                wh_t_file,
                tmp_path / f"out_r42_wh_{t_tag}_{strat_t}",
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    AutoEscalatingInvoker(st_wh, escalation=None),
                    embodiment_cfg=fa_cfg,
                    strategy=strat_base,
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            if exp_t_ok:
                assert all("R42_TMARK" in m for m in st_wh.seen_user_msgs), (
                    t_tag,
                    strat_t,
                )
            else:
                assert all("R42_TMARK" not in m for m in st_wh.seen_user_msgs), (
                    t_tag,
                    strat_t,
                )

            st_ar = _R42TemporalBatchStub(mode_slot="auto_reason", txt=t_txt)
            run_batch_cot_synthesis(
                r42_pair_file,
                tmp_path / f"out_r42_ar_{t_tag}_{strat_t}",
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    AutoEscalatingInvoker(st_ar, escalation=None),
                    embodiment_cfg=fa_cfg,
                    strategy=strat_base,
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            if exp_t_ok:
                assert any("R42_TMARK" in m for m in st_ar.seen_user_msgs), (
                    t_tag,
                    strat_t,
                )
            else:
                assert all("R42_TMARK" not in m for m in st_ar.seen_user_msgs), (
                    t_tag,
                    strat_t,
                )

    # (8b) Formal batch verification of `J20..J25` on EP10 Action 68 kinematics (`grip_delta=[+7.8161, -8.9469]`) across `2A` and `2C + Auto`:
    r42_jaw_pkt = {
        **clean_t0,
        "group": "fineart:r42_jaw",
        "action_index": 68,
        "grip_start": [18.0, 26.0],
        "grip_end": [25.8161, 17.0531],
        "grip_delta": [7.8161, -8.9469],
    }
    r42_jaw_file = tmp_path / "r42_jaw68.jsonl"
    r42_jaw_file.write_text(json.dumps(r42_jaw_pkt) + "\n", encoding="utf-8")

    class _R42JawStub:
        backend = "stub_r42_jaw"
        mode = "single_call"

        def __init__(self, desc: str) -> None:
            self._desc = desc

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            sb_j = {
                "summary": "Holder rests upright on the mat.",
                "grippers": {
                    "left": {
                        "opening_state": "partially_open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 18.0,
                        "aperture_grade": "partly_open",
                    },
                    "right": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 26.0,
                        "aperture_grade": "widely_open",
                    },
                },
                "objects": [
                    {
                        "id": "wooden_holder",
                        "state": "resting upright on table",
                        "held_by": None,
                        "supported_by": "table",
                        "contact_note": None,
                    }
                ],
                "relations": ["wooden_holder rests on table"],
            }
            inv_j = {
                "objects": ["wooden_holder"],
                "supports": ["table"],
                "ignored_background": [],
            }
            ans: dict[str, Any] = (
                {"state_before": sb_j, "object_inventory": inv_j}
                if req.schema_name.startswith("cot_stage1_pre_state")
                else {
                    "state_before": sb_j,
                    "action": {
                        "name": "Manipulate workspace objects",
                        "phase": "physical_interaction",
                        "description": self._desc,
                    },
                    "result": {
                        "summary": "The workspace state updates cleanly.",
                        "outcome": "succeeded",
                        "state_changes": ["wooden_holder remains supported on table"],
                        "transition_reasoning": "Gripper motion completes within the measured interval.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": "Workspace objects remain stable on the table.",
                        },
                    },
                    "object_inventory": inv_j,
                }
            )
            if req.schema_name.endswith("_auto_probe"):
                wrapped = {
                    "answer": ans,
                    "probe": {
                        "needs_exploration": True,
                        "ambiguity_reason": "Check jaw motion.",
                    },
                }
                return InvokeResult(
                    text=json.dumps(wrapped),
                    data=wrapped,
                    usage=TokenUsage(
                        input_tokens=80, output_tokens=30, total_tokens=110
                    ),
                    backend="stub_r42_jaw",
                    mode="single_call",
                )
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=90, output_tokens=35, total_tokens=125),
                backend="stub_r42_jaw",
                mode="single_call",
            )

    for j_tag, j_desc, exp_j_exported in (
        (
            "j20_bad_left_close",
            "The left jaws that are holding the door open while rotating clockwise close around the handle.",
            0,
        ),
        (
            "j21_bad_right_open",
            "The right jaws that have stopped holding the rod open by 10 mm.",
            0,
        ),
        (
            "j22_ok_res_pp_above",
            "The right gripper, which keeps the lid open above the tray, moves forward.",
            1,
        ),
        (
            "j23_ok_res_pp_with",
            "The right gripper, which keeps the lid open with a rod, moves forward.",
            1,
        ),
        (
            "j24_ok_res_coord_adj",
            "The right gripper, which keeps the lid open and steady, moves forward.",
            1,
        ),
        (
            "j25_ok_adv_clamp_noun",
            "The left gripper, which hovers above the tray and rotates slowly, moves a bench clamp.",
            1,
        ),
    ):
        for strat_j in ("2A", "2C_auto"):
            st_j = _R42JawStub(j_desc)
            inv_j_run: Any = (
                AutoEscalatingInvoker(st_j, escalation=None)
                if strat_j == "2C_auto"
                else st_j
            )
            out_j = tmp_path / f"out_r42_jaw_{j_tag}_{strat_j}"
            sum_j = run_batch_cot_synthesis(
                r42_jaw_file,
                out_j,
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    inv_j_run,
                    embodiment_cfg=fa_cfg,
                    strategy=("2C" if strat_j == "2C_auto" else "2A"),
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            assert sum_j["records_synthesized"] == exp_j_exported, (
                j_tag,
                strat_j,
                sum_j,
            )
            assert sum_j["quarantined_records"] == 1 - exp_j_exported, (
                j_tag,
                strat_j,
                sum_j,
            )
            if exp_j_exported == 0:
                q_j = [
                    json.loads(ln)
                    for ln in (out_j / "quarantine.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                    if ln.strip()
                ]
                assert any(
                    e.get("code") == "jaw_direction_conflict"
                    for e in (q_j[0].get("errors") or ())
                ), (j_tag, strat_j, q_j)

    # (8c) Direct online `synthesize_window_action(..., prior_memory=...)` missing `memory_status` NEVER enters LLM requests:
    online_fbs = {
        19: [CameraFrame(camera="cam_high", path=str(img_dir / "f19.jpg"))],
        28: [CameraFrame(camera="cam_high", path=str(img_dir / "f28.jpg"))],
    }
    for strat_on in ("2A", "2C_plain", "2C_auto"):
        st_on = _R42TemporalBatchStub(mode_slot="clean", txt="clean")
        inv_on: Any = (
            AutoEscalatingInvoker(st_on, escalation=None)
            if strat_on == "2C_auto"
            else st_on
        )
        syn_on = CausalCotSynthesizer(
            inv_on,
            embodiment_cfg=fa_cfg,
            strategy=("2A" if strat_on == "2A" else "2C"),
        )
        res_on = syn_on.synthesize_window_action(
            copy.deepcopy(r42_pair_pkts[1]),
            online_fbs,
            prior_memory=[
                {
                    "action_index": 5,
                    "confirmed_frame": 19,
                    "text": "UNVERIFIEDMARK tray remains level.",
                }
            ],
            allowed_roots=[tmp_path],
            default_base=tmp_path,
        )
        assert all("UNVERIFIEDMARK" not in m for m in st_on.seen_user_msgs), strat_on
        assert [i for i in res_on["issues"] if i["severity"] == "error"] == [], strat_on

    # (8d) Raw dynamic Schema consistency across `2A`, plain `2C`, and `2C + Auto`:
    class _R42RawSchemaMutStub:
        backend = "stub_r42_raw"
        mode = "single_call"

        def __init__(self, mut_kind: str) -> None:
            self._mut_kind = mut_kind

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in req.messages
                if m.get("role") == "user"
            )
            is_second = '"start_frame":19' in u_txt.replace(" ", "")
            base = _R42TemporalBatchStub(mode_slot="clean", txt="clean").invoke(
                InvokeRequest(
                    messages=req.messages,
                    frames=req.frames,
                    schema=None,
                    schema_name=(
                        "cot_stage1_pre_state"
                        if req.schema_name.startswith("cot_stage1_pre_state")
                        else "action_cot_v1_3"
                    ),
                )
            )
            ans = copy.deepcopy(base.data)
            assert isinstance(ans, dict)
            if is_second:
                if self._mut_kind == "bad_opening_state":
                    ans["state_before"]["grippers"]["left"]["opening_state"] = "INVALID"
                elif self._mut_kind == "bad_carriage_mm":
                    ans["state_before"]["grippers"]["left"]["carriage_mm"] = "oops"
                elif (
                    self._mut_kind == "s2_missing_sb"
                    and not req.schema_name.startswith("cot_stage1_pre_state")
                ):
                    ans.pop("state_before", None)
                elif self._mut_kind == "s1_extra_action" and req.schema_name.startswith(
                    "cot_stage1_pre_state"
                ):
                    ans["action"] = {
                        "name": "Extra action",
                        "phase": "goal_directed_transition",
                        "description": "Extra stage-1 field.",
                    }
                elif (
                    self._mut_kind == "short_act_name"
                    and not req.schema_name.startswith("cot_stage1_pre_state")
                ):
                    ans["action"]["name"] = "Go"
                elif self._mut_kind == "short_obj_state":
                    ans["state_before"]["objects"][0]["state"] = "up"
            if req.schema_name.endswith("_auto_probe"):
                wrapped = {
                    "answer": ans,
                    "probe": {"needs_exploration": True, "ambiguity_reason": "Check."},
                }
                return InvokeResult(
                    text=json.dumps(wrapped),
                    data=wrapped,
                    usage=TokenUsage(
                        input_tokens=80, output_tokens=30, total_tokens=110
                    ),
                    backend="stub_r42_raw",
                    mode="single_call",
                )
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=90, output_tokens=35, total_tokens=125),
                backend="stub_r42_raw",
                mode="single_call",
            )

    for mut_k, applicable_strats in (
        ("bad_opening_state", ("2A", "2C_plain", "2C_auto")),
        ("bad_carriage_mm", ("2A", "2C_plain", "2C_auto")),
        ("s2_missing_sb", ("2A", "2C_plain", "2C_auto")),
        ("s1_extra_action", ("2C_plain", "2C_auto")),
        ("short_act_name", ("2A", "2C_plain", "2C_auto")),
        ("short_obj_state", ("2A", "2C_plain", "2C_auto")),
    ):
        for strat_m in applicable_strats:
            st_m = _R42RawSchemaMutStub(mut_k)
            inv_m: Any = (
                AutoEscalatingInvoker(st_m, escalation=None)
                if strat_m == "2C_auto"
                else st_m
            )
            sum_m = run_batch_cot_synthesis(
                r42_pair_file,
                tmp_path / f"out_r42_raw_{mut_k}_{strat_m}",
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    inv_m,
                    embodiment_cfg=fa_cfg,
                    strategy=("2A" if strat_m == "2A" else "2C"),
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=2,
            )
            assert sum_m["records_synthesized"] == 1, (mut_k, strat_m, sum_m)
            assert sum_m["quarantined_records"] == 1, (mut_k, strat_m, sum_m)

    # (8e) Snake_case camera IDs (`cam_high`, `cam_high_shows_the_tray`, `wooden_tray_seen_in_cam_high`) blocked in dict keys & inventory:
    for cam_tok in (
        "cam_high",
        "cam_high_shows_the_tray",
        "wooden_tray_seen_in_cam_high",
    ):
        wh_cam_pkt = copy.deepcopy(r39_pkt0)
        wh_cam_pkt["window_handoff"] = {
            "handoff_frame": r39_s0,
            "boundary_state": {
                "object_states": {cam_tok: "R42_CAMKEY_MARKER resting on table"}
            },
        }
        wh_cam_file = tmp_path / f"r42_wh_cam_{cam_tok}.jsonl"
        wh_cam_file.write_text(json.dumps(wh_cam_pkt) + "\n", encoding="utf-8")
        for strat_c in ("2A", "2C_auto"):
            r39_stage1_prompts.clear()
            r39_stage2_prompts.clear()
            st_c = _R39StageAndInventoryStub()
            inv_c: Any = (
                AutoEscalatingInvoker(st_c, escalation=None)
                if strat_c == "2C_auto"
                else st_c
            )
            run_batch_cot_synthesis(
                wh_cam_file,
                tmp_path / f"out_r42_whcam_{cam_tok}_{strat_c}",
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    inv_c,
                    embodiment_cfg=fa_cfg,
                    strategy=("2C" if strat_c == "2C_auto" else "2A"),
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            seen_cam_p = [*r39_stage1_prompts, *r39_stage2_prompts]
            assert len(seen_cam_p) == (4 if strat_c == "2C_auto" else 1)
            assert all("R42_CAMKEY_MARKER" not in p for p in seen_cam_p), (
                cam_tok,
                strat_c,
            )
            assert all("window_handoff" not in p for p in seen_cam_p), (
                cam_tok,
                strat_c,
            )

        assert (
            cot_synth._is_causally_safe_prior_memory_entry(
                {
                    "action_index": 0,
                    "confirmed_frame": r39_s0,
                    "memory_status": "confirmed",
                    "text": "Tray stable.",
                    "object_states": {cam_tok: "resting on table"},
                },
                start_frame=r39_s0,
            )
            is False
        ), cam_tok

        for strat_ci in ("2A", "2C_plain", "2C_auto"):
            r39_stage1_prompts.clear()
            r39_stage2_prompts.clear()
            bad_cam_inv = {
                "objects": ["wooden_holder", cam_tok],
                "supports": ["table"],
                "ignored_background": [],
            }
            st_ci = _R39StageAndInventoryStub(
                stage1_inv_override=bad_cam_inv,
                stage2_inv_override=bad_cam_inv,
            )
            inv_ci: Any = (
                AutoEscalatingInvoker(st_ci, escalation=None)
                if strat_ci == "2C_auto"
                else st_ci
            )
            sum_ci = run_batch_cot_synthesis(
                r39_pkt_file,
                tmp_path / f"out_r42_caminv_{cam_tok}_{strat_ci}",
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    inv_ci,
                    embodiment_cfg=fa_cfg,
                    strategy=("2A" if strat_ci == "2A" else "2C"),
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=1,
            )
            assert sum_ci["records_synthesized"] == 0, (cam_tok, strat_ci)
            assert sum_ci["quarantined_records"] == 1, (cam_tok, strat_ci)
            if strat_ci != "2A":
                assert r39_stage2_prompts == [], (cam_tok, strat_ci)

    # (8f) Formal `create_invoker(endpoint=...)` (`HttpSingleCallInvoker`) structural error metering & active-budget stop:
    import urllib.request
    import urllib.response
    from email.message import Message
    from unittest.mock import patch

    from wmllm.agent.backends import create_invoker

    class _R42InMemoryHTTPTransport:
        def __init__(self, bodies: list[dict[str, Any]]) -> None:
            self._bodies = list(bodies)
            self.sent_urls: list[str] = []
            self._patcher: Any = None

        def _handle(self, req: urllib.request.Request) -> Any:
            self.sent_urls.append(req.full_url)
            body = self._bodies.pop(0)
            payload = json.dumps(body).encode("utf-8")
            hdrs = Message()
            hdrs["Content-Type"] = "application/json"
            resp = urllib.response.addinfourl(
                io.BytesIO(payload), hdrs, req.full_url, 200
            )
            resp.msg = "status_200"
            return resp

        def __enter__(self) -> Self:
            outer = self

            class _Handler(urllib.request.BaseHandler):
                def http_open(self, req: urllib.request.Request) -> Any:
                    return outer._handle(req)

                def https_open(self, req: urllib.request.Request) -> Any:
                    return outer._handle(req)

            def _build(
                *handlers: urllib.request.BaseHandler,
            ) -> urllib.request.OpenerDirector:
                op = urllib.request.OpenerDirector()
                for h in handlers:
                    if not isinstance(h, urllib.request.ProxyHandler):
                        op.add_handler(h)
                op.add_handler(_Handler())
                op.add_handler(urllib.request.HTTPErrorProcessor())
                op.add_handler(urllib.request.HTTPDefaultErrorHandler())
                return op

            self._patcher = patch("urllib.request.build_opener", side_effect=_build)
            self._patcher.start()
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            if self._patcher is not None:
                self._patcher.stop()

    valid_http_cot = (
        _R42TemporalBatchStub(mode_slot="clean", txt="clean")
        .invoke(
            InvokeRequest(
                messages=[{"role": "user", "content": "init"}],
                frames=(),
                schema=None,
                schema_name="action_cot_v1_3",
            )
        )
        .data
    )
    bad_http_cot = copy.deepcopy(valid_http_cot)
    assert isinstance(bad_http_cot, dict)
    bad_http_cot["result"]["state_changes"] = True

    def _chat_envelope(
        content_obj: Any, *, include_usage: bool = True
    ) -> dict[str, Any]:
        env: dict[str, Any] = {
            "id": "chatcmpl-r42",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(content_obj),
                    },
                }
            ],
        }
        if include_usage:
            env["usage"] = {
                "prompt_tokens": 4800,
                "completion_tokens": 200,
                "total_tokens": 5000,
            }
        return env

    r42_three_pkts = [
        *r42_pair_pkts,
        {
            **clean_t0,
            "group": "fineart:r42_t",
            "action_index": 7,
            "start_frame": 28,
            "action_end_frame": 37,
            "confirmed_frame": 37,
            "process_frames": [28, 37],
        },
    ]
    r42_three_file = tmp_path / "r42_three_http.jsonl"
    r42_three_file.write_text(
        "\n".join(json.dumps(p) for p in r42_three_pkts) + "\n", encoding="utf-8"
    )
    for second_has_usage in (True, False):
        http_bodies = [
            _chat_envelope(valid_http_cot, include_usage=True),
            _chat_envelope(bad_http_cot, include_usage=second_has_usage),
            _chat_envelope(valid_http_cot, include_usage=True),
        ]
        with _R42InMemoryHTTPTransport(http_bodies) as http_mock:
            http_inv = create_invoker(
                "local:Qwen4-35B-A3B",
                endpoint="http://127.0.0.1:9999/v1",
                api_key="dummy-key",
            )
            out_http = tmp_path / f"out_r42_http_budget_{int(second_has_usage)}"
            sum_http = run_batch_cot_synthesis(
                r42_three_file,
                out_http,
                source="fineart",
                synthesizer=CausalCotSynthesizer(
                    http_inv, embodiment_cfg=fa_cfg, strategy="2A"
                ),
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                limit=3,
                max_total_tokens=10000,
            )
        assert len(http_mock.sent_urls) == 2, second_has_usage
        assert sum_http["records_synthesized"] == 1
        assert sum_http["quarantined_records"] == 1
        assert sum_http["total_calls"] == 2
        assert sum_http["unmetered_calls"] == 1
        assert sum_http["usage_metered"] is False
        assert sum_http["total_input_tokens"] == 4800
        assert sum_http["total_output_tokens"] == 200
        assert sum_http["total_tokens"] == 5000
        assert sum_http["budget_stopped"] is True
        http_audits = [
            json.loads(ln)
            for ln in (out_http / "causal_audit.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(http_audits) == 2
        assert http_audits[0]["status"] == "accepted"
        assert http_audits[0]["calls"] == 1
        assert http_audits[0]["usage_metered"] is True
        assert http_audits[1]["status"] == "quarantined_hard_error"
        assert http_audits[1]["calls"] == 1
        assert http_audits[1]["usage_metered"] is False

    # (8g) Blind spot-check fault isolation & strict `_BLIND_SPOT_CHECK_SCHEMA` validation (HTTP `{}`, Auto `{}`, custom `{}`, `{"verdict":"bad"}`, `["bad"]`):
    with _R42InMemoryHTTPTransport(
        [
            _chat_envelope(valid_http_cot, include_usage=True),
            _chat_envelope(valid_http_cot, include_usage=True),
            _chat_envelope({}, include_usage=True),
        ]
    ) as http_spot_mock:
        http_spot_inv = create_invoker(
            "local:Qwen4-35B-A3B",
            endpoint="http://127.0.0.1:9999/v1",
            api_key="dummy-key",
        )
        out_hspot = tmp_path / "out_r42_http_spot_empty"
        sum_hspot = run_batch_cot_synthesis(
            r42_pair_file,
            out_hspot,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                http_spot_inv, embodiment_cfg=fa_cfg, strategy="2A"
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
            spot_check_rate=0.5,
            max_total_tokens=40000,
        )
    assert len(http_spot_mock.sent_urls) == 3
    assert sum_hspot["records_synthesized"] == 2
    assert sum_hspot["blind_spot_checked_records"] == 0
    assert sum_hspot["total_calls"] == 3
    assert sum_hspot["unmetered_calls"] == 1
    assert sum_hspot["usage_metered"] is False
    assert (out_hspot / "cot_actions.jsonl").is_file()
    assert (out_hspot / "SHA256SUMS").is_file()

    class _R42BadSpotReviewer:
        backend = "stub_r42_spot"
        mode = "single_call"

        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            out_d = (
                {
                    "answer": self._payload,
                    "probe": {"needs_exploration": False, "ambiguity_reason": ""},
                }
                if req.schema_name.endswith("_auto_probe")
                else self._payload
            )
            return InvokeResult(
                text=json.dumps(out_d),
                data=out_d,
                usage=TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55),
                backend="stub_r42_spot",
                mode="single_call",
            )

    for idx_sp, (bad_sp_payload, wrap_auto_sp) in enumerate(
        (
            ({}, False),
            ({"verdict": "bad"}, False),
            (["bad"], False),
            ({}, True),
        )
    ):
        raw_rev = _R42BadSpotReviewer(bad_sp_payload)
        rev_obj: Any = (
            AutoEscalatingInvoker(raw_rev, escalation=None) if wrap_auto_sp else raw_rev
        )
        out_bsp = tmp_path / f"out_r42_bad_spot_{idx_sp}"
        sum_bsp = run_batch_cot_synthesis(
            r42_pair_file,
            out_bsp,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                _R42TemporalBatchStub(mode_slot="clean", txt="clean"),
                embodiment_cfg=fa_cfg,
                strategy="2A",
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
            spot_check_rate=0.5,
            spot_check_reviewer=rev_obj,
        )
        assert sum_bsp["records_synthesized"] == 2, idx_sp
        assert sum_bsp["blind_spot_checked_records"] == 0, idx_sp
        bsp_audits = [
            json.loads(ln)
            for ln in (out_bsp / "causal_audit.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert any(
            a.get("blind_spot_check_verdict") == "error"
            and a.get("review_status") == "needs_human_review"
            for a in bsp_audits
        ), (idx_sp, bsp_audits)

    # (8h) Non-finite floats (`json.loads("[1e400]")` -> `[inf]` and `float("nan")`) in quarantined payloads serialize strictly to valid JSONL:
    class _R42NonFiniteFaultStub:
        backend = "stub_r42_nan"
        mode = "single_call"

        def __init__(self, stage_target: str) -> None:
            self._stage_target = stage_target

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in req.messages
                if m.get("role") == "user"
            )
            is_second = '"start_frame":19' in u_txt.replace(" ", "")
            base = _R42TemporalBatchStub(mode_slot="clean", txt="clean").invoke(req)
            ans = copy.deepcopy(base.data)
            assert isinstance(ans, dict)
            if is_second:
                if self._stage_target == "s1_nan" and req.schema_name.startswith(
                    "cot_stage1_pre_state"
                ):
                    ans["extra_nan"] = float("nan")
                elif self._stage_target == "s2_inf" and not req.schema_name.startswith(
                    "cot_stage1_pre_state"
                ):
                    ans["result"]["state_changes"] = json.loads("[1e400]")
            return InvokeResult(
                text="{}",
                data=ans,
                usage=TokenUsage(input_tokens=90, output_tokens=35, total_tokens=125),
                backend="stub_r42_nan",
                mode="single_call",
            )

    def _forbid_json_const(tok: str) -> None:
        raise ValueError(f"Non-standard JSON constant {tok!r} emitted")

    for nf_kind, nf_strat in (
        ("s2_inf", "2A"),
        ("s2_inf", "2C"),
        ("s1_nan", "2C"),
    ):
        out_nf = tmp_path / f"out_r42_nf_{nf_kind}_{nf_strat}"
        sum_nf = run_batch_cot_synthesis(
            r42_pair_file,
            out_nf,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                _R42NonFiniteFaultStub(nf_kind),
                embodiment_cfg=fa_cfg,
                strategy=nf_strat,
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
        )
        assert sum_nf["records_synthesized"] == 1, (nf_kind, nf_strat)
        assert sum_nf["quarantined_records"] == 1, (nf_kind, nf_strat)
        for fn_j in ("cot_actions.jsonl", "causal_audit.jsonl", "quarantine.jsonl"):
            for ln in (out_nf / fn_j).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    json.loads(ln, parse_constant=_forbid_json_const)


def test_default_audit_only_gate_mode_retains_records_and_keeps_objective_hard_guards(
    tmp_path: Path,
) -> None:
    """Verify unmodified default `gate_mode='audit_only'` retains semantic/kinematic flagged records for human review while preserving corrupt-media, JSON-Schema, and token-budget hard protections."""
    from wmllm.agent.backends import InvokeResult, TokenUsage
    from wmllm.dataset.cot import pipeline as cot_pipeline
    from wmllm.dataset.cot.synthesis import (
        DEFAULT_GATE_MODE,
        CausalCotSynthesizer,
        run_batch_cot_synthesis,
    )

    assert DEFAULT_GATE_MODE == "audit_only"
    assert "gate_mode" in cot_pipeline.FIELDS["synthesize"]

    fa_cfg = CFG["sources"]["fineart"]
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (img_dir / "black.jpg").write_bytes(_jpeg_bytes(2))
    (img_dir / "f10.jpg").write_bytes(_jpeg_bytes(70))
    (img_dir / "f19.jpg").write_bytes(_jpeg_bytes(110))
    (img_dir / "f28.jpg").write_bytes(_jpeg_bytes(150))

    step_imgs = {
        str(f_no): {"observation.images.cam_high": f"imgs/f{f_no}.jpg"}
        for f_no in (10, 19, 28)
    }

    class _AuditOnlyStub:
        backend = "stub_audit_only"
        mode = "single_call"

        def __init__(
            self,
            *,
            break_schema_on_second: bool = False,
            clean_memory: bool = False,
        ) -> None:
            self._break_schema_on_second = break_schema_on_second
            self._clean_memory = clean_memory
            self.calls = 0

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            self.calls += 1
            u_txt = "\n".join(
                str(m.get("content") or "")
                for m in req.messages
                if m.get("role") == "user"
            )
            is_second = '"start_frame":19' in u_txt.replace(" ", "")
            # Deliberately include multiple natural-language / kinematic flags (`cam_high`, future frame 99, `obj_1`, jaw close on opening arm):
            sb = {
                "summary": "cam_high shows obj_1 will move in frame 99.",
                "grippers": {
                    "left": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 18.0,
                        "aperture_grade": "partly_open",
                    },
                    "right": {
                        "opening_state": "open",
                        "holding": None,
                        "contact_state": "no_contact",
                        "carriage_mm": 26.0,
                        "aperture_grade": "partly_open",
                    },
                },
                "objects": [
                    {
                        "id": "obj_1",
                        "state": "resting on table",
                        "held_by": None,
                        "supported_by": "table",
                        "contact_note": None,
                    }
                ],
                "relations": ["obj_1 rests on table"],
            }
            inv = {
                "objects": ["obj_1"],
                "supports": ["table"],
                "ignored_background": [],
            }
            if req.schema_name.startswith("cot_stage1_pre_state"):
                ans: dict[str, Any] = {"state_before": sb, "object_inventory": inv}
            else:
                mem_txt = (
                    "CLEAN_AUDIT_MEM holder stabilized at frame 19."
                    if self._clean_memory
                    else "AUDIT_MEM_TAG obj_1 seen in frame 99."
                )
                ans = {
                    "state_before": sb,
                    "action": {
                        "name": "Try to close left jaws",
                        "phase": "physical_interaction",
                        "description": "The left jaws close tightly around obj_1 in frame 99.",
                    },
                    "result": {
                        "summary": "cam_high shows obj_1 at frame 99.",
                        "outcome": "succeeded",
                        "state_changes": ["obj_1 moved on table"],
                        "transition_reasoning": "Jaw motion completed within the interval.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": mem_txt,
                        },
                    },
                    "object_inventory": inv,
                }
                if self._break_schema_on_second and is_second:
                    ans["result"]["state_changes"] = True
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=400, output_tokens=100, total_tokens=500),
                backend="stub_audit_only",
                mode="single_call",
            )

    pkts = [
        # Packet 0: corrupt all-black start frame -> STILL blocked pre-call with 0 LLM calls!
        {
            "source": "fineart",
            "group": "fineart:audit_ep",
            "episode_id": 9,
            "action_index": 0,
            "task": "Move holder",
            "start_frame": 0,
            "action_end_frame": 10,
            "confirmed_frame": 10,
            "process_frames": [0, 10],
            "grip_start": [18.0, 26.0],
            "grip_end": [26.0, 18.0],
            "grip_delta": [8.0, -8.0],
            "images_by_step": {
                "0": {"observation.images.cam_high": "imgs/black.jpg"},
                "10": {"observation.images.cam_high": "imgs/f10.jpg"},
            },
        },
        # Packet 1: structurally valid JSON with multiple semantic/jaw/frame/camera flags -> RETAINED in default `audit_only`!
        {
            "source": "fineart",
            "group": "fineart:audit_ep",
            "episode_id": 9,
            "action_index": 1,
            "task": "Move holder",
            "start_frame": 10,
            "action_end_frame": 19,
            "confirmed_frame": 19,
            "process_frames": [10, 19],
            "grip_start": [18.5, 26.25],
            "grip_end": [26.5, 18.25],
            "grip_delta": [8.0, -8.0],
            "images_by_step": step_imgs,
        },
        # Packet 2: second valid action in same episode -> receives Packet 1 `prior_memory` and tests JSON Schema / budget hard guards!
        {
            "source": "fineart",
            "group": "fineart:audit_ep",
            "episode_id": 9,
            "action_index": 2,
            "task": "Move holder",
            "start_frame": 19,
            "action_end_frame": 28,
            "confirmed_frame": 28,
            "process_frames": [19, 28],
            "grip_start": [26.5, 18.25],
            "grip_end": [34.5, 12.25],
            "grip_delta": [8.0, -6.0],
            "images_by_step": step_imgs,
        },
    ]
    pkt_file = tmp_path / "audit_pkts.jsonl"
    pkt_file.write_text("\n".join(json.dumps(p) for p in pkts) + "\n", encoding="utf-8")

    # 1) Default `CausalCotSynthesizer` (no `gate_mode` arg -> `audit_only`) across BOTH `2A` and `2C`:
    for strat_def in ("2A", "2C"):
        syn_default = CausalCotSynthesizer(
            _AuditOnlyStub(), embodiment_cfg=fa_cfg, strategy=strat_def
        )
        assert syn_default.gate_mode == "audit_only"
        out_def = tmp_path / f"out_default_audit_{strat_def}"
        sum_def = run_batch_cot_synthesis(
            pkt_file,
            out_def,
            source="fineart",
            synthesizer=syn_default,
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=3,
        )
        assert sum_def["gate_mode"] == "audit_only"
        assert sum_def["records_synthesized"] == 2, (strat_def, sum_def)
        assert sum_def["quarantined_records"] == 1  # ONLY Packet 0 (black image)!
        assert sum_def["needs_human_review_records"] == 2
        exported_rows = [
            json.loads(ln)
            for ln in (out_def / "cot_actions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(exported_rows) == 2
        # Deterministic sensor truth injection STILL active (`18.5` mm -> `partly_open`)!
        assert (
            exported_rows[0]["state_before"]["grippers"]["left"]["carriage_mm"] == 18.5
        )
        # Contaminated `frame 99` memory MUST be quarantined from `prior_memory` even in `audit_only`, while the record itself is retained!
        assert "AUDIT_MEM_TAG" not in json.dumps(
            exported_rows[1]["state_before"]["prior_memory"]
        )
        assert exported_rows[1]["state_before"]["prior_memory"] == []
        review_rows = [
            json.loads(ln)
            for ln in (out_def / "needs_human_review.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert len(review_rows) == 2
        assert "jaw_direction_conflict" in review_rows[0]["flagged_semantic_codes"]
        assert "future_frame_citation" in review_rows[0]["flagged_semantic_codes"]

    # Causally safe memory on an `audit_only`-retained record MUST propagate normally to subsequent actions!
    out_clean_mem = tmp_path / "out_default_audit_clean_mem"
    sum_clean_mem = run_batch_cot_synthesis(
        pkt_file,
        out_clean_mem,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _AuditOnlyStub(clean_memory=True),
            embodiment_cfg=fa_cfg,
            strategy="2A",
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=3,
    )
    assert sum_clean_mem["records_synthesized"] == 2
    clean_mem_rows = [
        json.loads(ln)
        for ln in (out_clean_mem / "cot_actions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert "CLEAN_AUDIT_MEM" in json.dumps(
        clean_mem_rows[1]["state_before"]["prior_memory"]
    )

    # 2) Objective JSON Schema violation (`state_changes=True`) & `--max-total-tokens` budget gate STILL hard-block in `audit_only`:
    out_schema = tmp_path / "out_audit_schema_guard"
    sum_schema = run_batch_cot_synthesis(
        pkt_file,
        out_schema,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _AuditOnlyStub(break_schema_on_second=True),
            embodiment_cfg=fa_cfg,
            strategy="2A",
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=3,
    )
    assert sum_schema["records_synthesized"] == 1
    assert sum_schema["quarantined_records"] == 2  # black image + broken JSON Schema!

    out_budget = tmp_path / "out_audit_budget_guard"
    sum_budget = run_batch_cot_synthesis(
        pkt_file,
        out_budget,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _AuditOnlyStub(), embodiment_cfg=fa_cfg, strategy="2A"
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=3,
        max_total_tokens=500,
    )
    assert sum_budget["budget_stopped"] is True
    assert sum_budget["records_synthesized"] == 1
    assert sum_budget["total_calls"] == 1

    # 3) Explicit `gate_mode="strict"` opt-in still hard-quarantines semantic/kinematic flags:
    out_strict = tmp_path / "out_optin_strict"
    sum_strict = run_batch_cot_synthesis(
        pkt_file,
        out_strict,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _AuditOnlyStub(),
            embodiment_cfg=fa_cfg,
            strategy="2A",
            gate_mode="strict",
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=3,
    )
    assert sum_strict["gate_mode"] == "strict"
    assert sum_strict["records_synthesized"] == 0
    assert sum_strict["quarantined_records"] == 3


def test_parallel_episode_workers_max_actions_and_pipeline_recipe_plan(
    tmp_path: Path,
) -> None:
    """Verify multi-worker episode concurrency, `max_actions_per_episode`, isolated per-packet token accounting, and formal `pipeline.py` recipe planning."""
    from PIL import Image

    from wmllm.agent.backends import InvokeResult, TokenUsage
    from wmllm.dataset.cot import pipeline as cot_pipeline
    from wmllm.dataset.cot.motion import load_config_mapping
    from wmllm.dataset.cot.synthesis import (
        CausalCotSynthesizer,
        run_batch_cot_synthesis,
    )

    cfg = load_config_mapping("configs/data/cot/motion.yaml")
    fa_cfg = cfg["sources"]["fineart"]

    valid_img = tmp_path / "rgb_parallel.jpg"
    Image.new("RGB", (24, 24), color=(110, 140, 170)).save(
        valid_img, format="JPEG", quality=92
    )
    step_imgs = {
        str(f): {
            "observation.images.cam_high": valid_img.name,
            "observation.images.cam_left_wrist": valid_img.name,
            "observation.images.cam_right_wrist": valid_img.name,
        }
        for f in (0, 5, 10, 15, 20, 25, 30, 35, 40)
    }

    pkts = []
    for ep_id in (133, 134, 142):
        for act_i in range(4):
            s_f = act_i * 10
            e_f = s_f + 10
            pkts.append(
                {
                    "source": "fineart",
                    "episode_id": ep_id,
                    "group": f"fineart:{ep_id}",
                    "task": "Pick & Place candle stick holders",
                    "action_index": act_i,
                    "start_frame": s_f,
                    "action_end_frame": e_f,
                    "confirmed_frame": e_f,
                    "process_frames": [s_f, s_f + 5, e_f],
                    "grip_start": [20.0, 20.0],
                    "grip_end": [20.0, 20.0],
                    "grip_delta": [0.0, 0.0],
                    "eef_start_mm": [[100.0, 0.0, 200.0], [100.0, 0.0, 200.0]],
                    "eef_end_mm": [[110.0, 0.0, 200.0], [100.0, 0.0, 200.0]],
                    "z_delta_mm": [0.0, 0.0],
                    "z_max_rise_mm": [1.0, 0.0],
                    "z_max_drop_mm": [1.0, 0.0],
                    "dominant_arm": "left",
                    "images_by_step": step_imgs,
                }
            )
    pkt_file = tmp_path / "multi_ep_pkts.jsonl"
    pkt_file.write_text("\n".join(json.dumps(p) for p in pkts) + "\n", encoding="utf-8")

    class _ParallelStub:
        backend = "stub"
        mode = "single_call"

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            user_txt = str(req.messages[-1]["content"])
            ep_tag = (
                "ep133"
                if '"start_frame":0' in user_txt or "MEM_ep133" in user_txt
                else "ep_any"
            )
            in_tok = 800 + len(req.frames) * 10
            out_tok = 150
            return InvokeResult(
                text="{}",
                data={
                    "state_before": {
                        "summary": "Both grippers rest above the workspace table before moving.",
                        "grippers": {
                            "left": {
                                "opening_state": "partially_open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 20.0,
                                "aperture_grade": "partly_open",
                            },
                            "right": {
                                "opening_state": "partially_open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 20.0,
                                "aperture_grade": "partly_open",
                            },
                        },
                        "objects": [
                            {
                                "id": "candle_holder",
                                "state": "standing upright on workspace_table",
                                "held_by": None,
                                "supported_by": "workspace_table",
                                "contact_note": None,
                            }
                        ],
                        "relations": ["candle_holder rests on workspace_table"],
                    },
                    "action": {
                        "name": "translate_left_gripper",
                        "phase": "goal_directed_transition",
                        "description": "The left gripper translates horizontally across the workspace table.",
                    },
                    "result": {
                        "summary": "The left gripper completes its horizontal translation above the candle holder.",
                        "outcome": "succeeded",
                        "state_changes": ["left gripper shifted horizontally"],
                        "transition_reasoning": "Fixed workspace landmarks confirm horizontal translation without object contact.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": f"Completed step ({ep_tag}) above the candle holder.",
                        },
                    },
                    "object_inventory": {
                        "objects": ["candle_holder"],
                        "supports": ["workspace_table"],
                        "ignored_background": [],
                    },
                },
                usage=TokenUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=in_tok + out_tok,
                ),
            )

    sum_seq = run_batch_cot_synthesis(
        pkt_file,
        tmp_path / "out_seq",
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _ParallelStub(), embodiment_cfg=fa_cfg, strategy="2A"
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=6,
        max_actions_per_episode=2,
        workers=1,
    )
    sum_par = run_batch_cot_synthesis(
        pkt_file,
        tmp_path / "out_par",
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _ParallelStub(), embodiment_cfg=fa_cfg, strategy="2A"
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=6,
        max_actions_per_episode=2,
        workers=3,
        synthesizer_factory=lambda: CausalCotSynthesizer(
            _ParallelStub(), embodiment_cfg=fa_cfg, strategy="2A"
        ),
    )
    assert sum_seq["records_synthesized"] == 6
    assert sum_par["records_synthesized"] == 6
    assert sum_par["total_calls"] == 6
    assert sum_par["total_tokens"] == sum_seq["total_tokens"]

    rows_seq = [
        json.loads(ln)
        for ln in (tmp_path / "out_seq/cot_actions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    rows_par = [
        json.loads(ln)
        for ln in (tmp_path / "out_par/cot_actions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert [r["record_id"] for r in rows_par] == [r["record_id"] for r in rows_seq]
    assert [len(r["state_before"]["prior_memory"]) for r in rows_par] == [
        0,
        1,
        0,
        1,
        0,
        1,
    ]
    aud_par = [
        json.loads(ln)
        for ln in (tmp_path / "out_par/causal_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert sum(a["total_tokens"] for a in aud_par) == sum_par["total_tokens"]
    assert all(a["calls"] == 1 for a in aud_par)

    recipe = {
        "steps": [
            {
                "id": "motion",
                "op": "motion",
                "sources": ["fineart"],
                "episodes": [133, 134, 142],
                "include_historical": True,
                "workers": 4,
                "media_sample_per_source": 3,
            },
            {
                "id": "cot",
                "op": "synthesize",
                "packets": "@motion/fineart/frames.jsonl",
                "source": "fineart",
                "model": "astra medium",
                "invocation_mode": "single_call",
                "strategy": "2A",
                "gate_mode": "audit_only",
                "workers": 3,
                "max_actions_per_episode": 2,
                "allow_transport_reconnects": True,
                "limit": 6,
                "max_total_tokens": 150000,
            },
        ]
    }
    planned = list(cot_pipeline._plan(recipe, tmp_path / "pipe_out", True))
    assert [p[0] for p in planned] == ["motion", "cot"]
    assert "--include-historical" in planned[0][2]
    assert "--episodes" in planned[0][2]
    assert "--allow-transport-reconnects" in planned[1][2]
    assert "--max-actions-per-episode" in planned[1][2]


def test_global_semantic_planning_causal_firewall_composite_and_2s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 0-token offline recompilation, non-URDF honesty, Hop-1 prefix invariance, over-merge split, marathon window stitching, composite packing, and `2S` shared-boundary strategy."""
    import base64

    from PIL import Image

    from wmllm.agent.backends.invoke import AutoEscalatingInvoker
    from wmllm.dataset.cot import motion as cot_motion
    from wmllm.dataset.cot import pipeline as cot_pipeline
    from wmllm.dataset.cot.motion import (
        canonical_json,
        check_span_overmerge,
        compile_episode_segments,
        extract_embodiment_kinematics,
        load_config_mapping,
        sha256_hex,
    )
    from wmllm.dataset.cot.planning import (
        project_and_validate_planned_spans,
        run_batch_global_planning,
    )
    from wmllm.dataset.cot.synthesis import decode_packet_frames_by_step

    cfg = load_config_mapping(cot_motion.DEFAULT_CONFIG)
    fa_cfg = cfg["sources"]["fineart"]
    bridge_cfg = cfg["sources"]["bridge"]
    timing_cfg = cfg["timing"]
    sampling_cfg = cfg["evidence_sampling"]

    def _make_rgb_jpeg(
        color: tuple[int, int, int], size: tuple[int, int] = (160, 90)
    ) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    # 1) Non-URDF FineART fallback honesty: NEVER emit fake `joints * 350` as cartesian XYZ mm!
    st_non_urdf = np.zeros((41, 14), dtype=np.float64)
    st_non_urdf[:, 0] = np.linspace(0.0, 0.5, 41)
    st_non_urdf[:, 6] = np.linspace(0.032, 0.010, 41)
    ts_non_urdf = np.arange(41, dtype=np.float64) / 30.0
    monkeypatch.setattr(cot_motion, "_load_fineart_urdf_chains", lambda: None)
    non_urdf_res = compile_episode_segments(
        "fineart",
        st_non_urdf,
        ts_non_urdf,
        [(0, 41, "global_semantic_plan")],  # `end == n` maps cleanly to `n - 1`
        [],
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )
    monkeypatch.undo()
    seg0_nu = non_urdf_res["segments"][0]
    assert seg0_nu["action_end_frame"] == 40
    assert seg0_nu["exact_cartesian_mm"] is False
    assert seg0_nu["position_unit"] == "joint_rad"
    assert seg0_nu["eef_start_mm"] is None and seg0_nu["z_delta_mm"] is None
    assert "djoint_rad" in seg0_nu["trajectory_knots"]["left"]["legs"][0]
    assert "dxyz_mm" not in seg0_nu["trajectory_knots"]["left"]["legs"][0]

    # 2) Arbitrary raw frame boundaries (non-matching micro-cuts) + adaptive balanced `2..6` interior frames + `c == e` on contiguous cuts
    n_arb = 181
    ts_arb = np.arange(n_arb, dtype=np.float64) / 30.0
    st_arb = np.zeros((n_arb, 7), dtype=np.float64)
    st_arb[10:70, 0] = np.linspace(0.0, 0.12, 60)
    st_arb[70:150, 0] = np.linspace(0.12, 0.02, 80)
    st_arb[70:150, 2] = np.sin(np.linspace(0.0, np.pi, 80)) * 0.09
    st_arb[150:, 0] = 0.02
    arb_res = compile_episode_segments(
        "bridge",
        st_arb,
        ts_arb,
        [(10, 67), (67, 150)],
        [
            {"start_frame": 0, "end_frame": 10, "kind": "stationary_idle"},
            {"start_frame": 150, "end_frame": 180, "kind": "stationary_idle"},
        ],
        fps=30.0,
        source_cfg=bridge_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )
    assert len(arb_res["segments"]) == 2
    assert (
        arb_res["segments"][0]["confirmed_frame"] == 67
    )  # contiguous next action at 67 -> c == e!
    assert arb_res["segments"][0]["settle_check_until_frame"] == 67
    assert (
        4 <= len(arb_res["segments"][1]["process_frames"]) <= 8
    )  # start + 2..6 middle + end
    assert len(arb_res["segments"][1]["trajectory_knots"]["arm"]["legs"]) >= 2

    # Optional 0-token real `ljx` EP133 plan boundary recompilation check if local read-only fixture exists
    ljx_ep133_plan = Path(
        "/opt/huawei/explorer-env/dataset/ag_data/ljx/cot-data/work/fineart/v1/gpt-batches/fullreview10_20261223/0/annotation/plan.json"
    )
    fa_data_root = Path("/opt/huawei/explorer-env/dataset/ag_data/data")
    if (
        ljx_ep133_plan.is_file()
        and (fa_data_root / "lerobot/FineART/meta/info.json").is_file()
    ):
        import pyarrow.parquet as pq

        ljx_obj = json.loads(ljx_ep133_plan.read_bytes())
        # The original GPT plan encodes [start, end, note] triples. Source
        # frame count and sharding come from the dataset, not planner prose.
        meta = pq.read_table(
            fa_data_root / fa_cfg["dataset"] / "meta/episodes",
            columns=["length", "data/chunk_index", "data/file_index"],
            filters=[("episode_index", "=", 133)],
        ).to_pylist()
        assert len(meta) == 1
        ep133_traj = cot_motion.load_episode_full_trajectory(
            {
                "source": "fineart",
                "episode_id": 133,
                "length": meta[0]["length"],
                "shard": {
                    "chunk_index": meta[0]["data/chunk_index"],
                    "file_index": meta[0]["data/file_index"],
                },
            },
            source_cfg=fa_cfg,
            data_dir=fa_data_root,
        )
        ljx_act_spans = [
            (int(a), int(b), "ljx_global_plan") for a, b, _ in ljx_obj["spans"]
        ]
        ljx_other = []
        cursor = 0
        for start, end, _ in [*ljx_act_spans, (meta[0]["length"] - 1, None, None)]:
            if start > cursor:
                ljx_other.append(
                    {
                        "start_frame": cursor,
                        "end_frame": start,
                        "kind": "stationary_idle",
                    }
                )
            cursor = end
        recompiled_ep133 = compile_episode_segments(
            "fineart",
            ep133_traj["states"],
            ep133_traj["timestamps"],
            ljx_act_spans,
            ljx_other,
            fps=30.0,
            source_cfg=fa_cfg,
            timing_cfg=timing_cfg,
            sampling_cfg=sampling_cfg,
            adaptive_middle_frames=True,
        )
        assert len(recompiled_ep133["segments"]) == 42

    # 3) Per-arm over-merge guard vs bimanual parallel coordination
    st_om = np.zeros((121, 7), dtype=np.float64)
    ts_om = np.arange(121, dtype=np.float64) / 30.0
    st_om[:, 6] = 0.8
    st_om[10:25, 6] = np.linspace(0.8, 0.1, 15)  # close
    st_om[25:85, 0] = np.linspace(0.0, 0.12, 60)  # 120mm transport
    st_om[25:85, 6] = 0.1
    st_om[85:105, 0] = 0.12
    st_om[85:105, 6] = np.linspace(0.1, 0.85, 20)  # open
    st_om[105:, 0] = 0.12
    st_om[105:, 6] = 0.85
    kin_om = extract_embodiment_kinematics("bridge", st_om, ts_om, fps=30.0)
    om_flags = check_span_overmerge(kin_om, 10, 105, fps=30.0, source_cfg=bridge_cfg)
    assert any(f["kind"] == "pick_transport_release_swallowed" for f in om_flags)
    proj_spans, proj_audit = project_and_validate_planned_spans(
        [
            (
                {
                    "window_index": 0,
                    "query_start": 0,
                    "query_end": 120,
                    "nominal_start": 0,
                    "nominal_end": 120,
                },
                [
                    {
                        "start_frame": 10,
                        "action_end_frame": 105,
                        "rough_phase": "physical_interaction",
                        "plan_note": "Swallowed pick and place",
                    }
                ],
            )
        ],
        n_frames=121,
        active_macro_spans=[(10, 105)],
        kin=kin_om,
        fps=30.0,
        source_cfg=bridge_cfg,
    )
    assert len(proj_spans) == 2
    assert len(proj_audit["auto_overmerge_splits"]) == 1

    # Bimanual: left arm closes and holds while right arm opens -> MUST NOT trigger same-arm pick+release over-merge!
    st_bim = np.zeros((91, 14), dtype=np.float64)
    ts_bim = np.arange(91, dtype=np.float64) / 30.0
    st_bim[:25, 6] = np.linspace(0.035, 0.008, 25)
    st_bim[25:, 6] = 0.008
    st_bim[:55, 13] = 0.008
    st_bim[55:85, 13] = np.linspace(0.008, 0.035, 30)
    st_bim[85:, 13] = 0.035
    st_bim[:, 0] = np.linspace(0.0, 0.25, 91)
    st_bim[:, 7] = np.linspace(0.0, -0.25, 91)
    kin_bim = extract_embodiment_kinematics("fineart", st_bim, ts_bim, fps=30.0)
    assert check_span_overmerge(kin_bim, 0, 90, fps=30.0, source_cfg=fa_cfg) == []

    # 4) Input-level Hop-1 (`2C` & `2S`) causal firewall counterfactual:
    # Identical prefix `[0..40]`, completely different future `[41..120]` (calm hold vs high-risk failed grasp + reopen + spoiler note)
    img_dir = tmp_path / "cf_imgs"
    img_dir.mkdir(parents=True)
    cams_fa = [
        "observation.images.cam_high",
        "observation.images.cam_low",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    ]
    cf_images_map: dict[str, dict[str, str]] = {}
    for f_no in range(121):
        v_d: dict[str, str] = {}
        for c_i, cam in enumerate(cams_fa):
            rel = f"cf_imgs/f{f_no:03d}_{c_i}.jpg"
            (tmp_path / rel).write_bytes(
                _make_rgb_jpeg((40 + (f_no % 90), 60 + c_i * 30, 110))
            )
            v_d[cam] = rel
        cf_images_map[str(f_no)] = v_d

    prefix_st = np.zeros((121, 14), dtype=np.float64)
    prefix_st[:41, 0] = np.linspace(0.0, 0.20, 41)
    prefix_st[:20, 6] = np.linspace(0.035, 0.018, 20)
    prefix_st[20:41, 6] = 0.018
    ts_cf = np.arange(121, dtype=np.float64) / 30.0

    # Future A: gentle low-risk linear translation `[40, 80]` then idle `[80, 120]`
    st_fut_a = prefix_st.copy()
    st_fut_a[41:81, 0] = np.linspace(0.20, 0.35, 40)
    st_fut_a[41:, 6] = 0.018
    st_fut_a[81:, 0] = 0.35
    comp_a = compile_episode_segments(
        "fineart",
        st_fut_a,
        ts_cf,
        [(0, 40), (40, 80)],
        [{"start_frame": 80, "end_frame": 120, "kind": "stationary_idle"}],
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )

    # Future B: high-risk bimanual close `[40, 65]` + immediate reopen `[65, 95]` (backfilling `attempt_flag` & `risk_tier="high"`!)
    st_fut_b = prefix_st.copy()
    st_fut_b[41:66, 0] = np.linspace(0.20, 0.45, 25)
    st_fut_b[41:66, 7] = np.linspace(0.0, -0.35, 25)
    st_fut_b[41:66, 6] = np.linspace(0.018, 0.002, 25)
    st_fut_b[66:96, 6] = np.linspace(0.002, 0.036, 30)
    st_fut_b[66:, 0] = 0.45
    st_fut_b[66:, 7] = -0.35
    st_fut_b[96:, 6] = 0.036
    comp_b = compile_episode_segments(
        "fineart",
        st_fut_b,
        ts_cf,
        [(0, 40), (40, 65), (65, 95)],
        [{"start_frame": 95, "end_frame": 120, "kind": "stationary_idle"}],
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )
    seg_a1 = comp_a["segments"][1]
    seg_b1 = comp_b["segments"][1]
    assert seg_a1["risk_tier"] != seg_b1["risk_tier"]
    assert seg_b1.get("attempt_flag") is None
    assert comp_b["segments"][2].get("attempt_flag") == "reversal_or_retry"
    assert seg_a1["pre_state_lookback_frames"] == seg_b1["pre_state_lookback_frames"]

    captured_hop1: list[tuple[str, list[str]]] = []

    class _FirewallCaptureStub:
        backend = "stub_fw"
        mode = "single_call"

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            if req.schema_name.startswith("cot_stage1_pre_state"):
                msg_hash = sha256_hex(canonical_json(req.messages))
                img_hashes = [sha256_hex(cf.image_base64 or "") for cf in req.frames]
                captured_hop1.append((msg_hash, img_hashes))
                ans: dict[str, Any] = {
                    "state_before": {
                        "summary": "The left gripper holds the handle steady above the workspace.",
                        "grippers": {
                            "left": {
                                "opening_state": "partially_open",
                                "holding": "bag_handle",
                                "contact_state": "stable_grasp",
                                "carriage_mm": 18.0,
                                "aperture_grade": "partly_open",
                            },
                            "right": {
                                "opening_state": "closed",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 0.0,
                                "aperture_grade": "nearly_closed",
                            },
                        },
                        "objects": [
                            {
                                "id": "bag_handle",
                                "state": "held above workspace",
                                "held_by": "left",
                                "supported_by": None,
                                "contact_note": "gripped by left jaws",
                            }
                        ],
                        "relations": ["bag_handle is above table_surface"],
                    },
                    "object_inventory": {
                        "objects": ["bag_handle"],
                        "supports": ["table_surface"],
                        "ignored_background": [],
                    },
                }
            else:
                ans = {
                    "state_before": {
                        "summary": "Placeholder overwritten by Stage 1.",
                        "grippers": {
                            "left": {
                                "opening_state": "partially_open",
                                "holding": "bag_handle",
                                "contact_state": "stable_grasp",
                                "carriage_mm": 18.0,
                                "aperture_grade": "partly_open",
                            },
                            "right": {
                                "opening_state": "closed",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 0.0,
                                "aperture_grade": "nearly_closed",
                            },
                        },
                        "objects": [],
                        "relations": [],
                    },
                    "action": {
                        "name": "Translate left arm across workspace",
                        "phase": "goal_directed_transition",
                        "description": "The left arm translates horizontally across the workspace.",
                    },
                    "result": {
                        "summary": "Translation completed cleanly within the interval.",
                        "outcome": "succeeded",
                        "state_changes": ["bag_handle shifted horizontally"],
                        "transition_reasoning": "Fixed views show smooth horizontal displacement.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": "bag_handle translated across workspace.",
                        },
                    },
                    # Post-hoc Stage 2 tries to sneak future object `future_spoiler_cup` into `object_inventory`!
                    "object_inventory": {
                        "objects": ["bag_handle", "future_spoiler_cup"],
                        "supports": ["table_surface", "future_bin"],
                        "ignored_background": [],
                    },
                }
                if req.schema_name == "action_cot_v1_3_shared_boundary":
                    ans["boundary_state_after"] = {
                        "state_after": {
                            "summary": "The left gripper holds bag_handle over the target zone.",
                            "grippers": ans["state_before"]["grippers"],
                            "objects": [
                                {
                                    "id": "bag_handle",
                                    "state": "positioned over target zone",
                                    "held_by": "left",
                                    "supported_by": None,
                                    "contact_note": "held by left jaws",
                                }
                            ],
                            "relations": ["bag_handle is above table_surface"],
                        },
                        "object_inventory_after": {
                            "objects": ["bag_handle"],
                            "supports": ["table_surface"],
                            "ignored_background": [],
                        },
                    }
            return InvokeResult(
                text=json.dumps(ans),
                data=ans,
                usage=TokenUsage(input_tokens=300, output_tokens=120, total_tokens=420),
                backend="stub_fw",
                mode="single_call",
            )

    for pack_mode in ("separate", "composite"):
        captured_hop1.clear()
        for seg_variant in (seg_a1, seg_b1):
            pkt_v = {
                "source": "fineart",
                "episode_id": 501,
                "group": "fineart:501",
                "task": "Move bag handle",
                **seg_variant,
                "images_by_step": cf_images_map,
            }
            fbs_v, ev_b, ev_a = decode_packet_frames_by_step(
                pkt_v,
                embodiment_cfg=fa_cfg,
                data_dir=tmp_path,
                base_dir=tmp_path,
            )
            syn_v = CausalCotSynthesizer(
                _FirewallCaptureStub(),
                embodiment_cfg=fa_cfg,
                strategy="2C",
                frame_packing=pack_mode,
            )
            out_v = syn_v.synthesize_window_action(
                pkt_v,
                fbs_v,
                decoded_before_locators=ev_b,
                decoded_after_locators=ev_a,
            )
            # `2C` MUST preserve Stage-1's blind `object_inventory`, blocking `future_spoiler_cup`!
            assert out_v["record"]["object_inventory"]["objects"] == ["bag_handle"]
            assert (
                len(out_v["record"]["state_before"]["evidence"]) == 4
            )  # raw per-cam locators preserved!
        assert len(captured_hop1) == 2
        assert captured_hop1[0] == captured_hop1[1], (
            f"Hop-1 request leaked future difference under frame_packing={pack_mode}"
        )
        if pack_mode == "composite":
            # 3 timestamps (`pre_state_lookback` [10, 34] + `start` 40) -> 3 composite attachments instead of 12!
            assert (
                len(captured_hop1[0][1]) == len(seg_a1["pre_state_lookback_frames"]) + 1
            )

    # 5) Missing camera view in `composite` mode + 1-camera fallback + `Auto` escalation + fixed-only passive settle
    partial_map = copy.deepcopy(cf_images_map)
    # Drop `cam_right_wrist` at frame 40 -> composite tag MUST mark `cam_right_wrist:missing` without borrowing frame 39/41!
    del partial_map["40"]["observation.images.cam_right_wrist"]
    seen_comp_prompts: list[str] = []

    class _AutoCompositeProbeStub(_FirewallCaptureStub):
        def __init__(self) -> None:
            self.probed = False

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            u_msg = next(
                str(m["content"]) for m in req.messages if m.get("role") == "user"
            )
            seen_comp_prompts.append(u_msg)
            assert u_msg.count("<image>") == len(req.frames)
            if req.schema_name.endswith("_auto_probe") and not self.probed:
                self.probed = True
                probe_ans = {
                    "probe": {
                        "needs_exploration": True,
                        "ambiguity_reason": "Check wrist contact gap near frame 40.",
                    },
                    "answer": super().invoke(req).data,
                }
                return InvokeResult(
                    text=json.dumps(probe_ans),
                    data=probe_ans,
                    usage=TokenUsage(
                        input_tokens=200, output_tokens=80, total_tokens=280
                    ),
                    backend="stub_fw",
                    mode="single_call",
                )
            return super().invoke(req)

    auto_comp_syn = CausalCotSynthesizer(
        AutoEscalatingInvoker(_AutoCompositeProbeStub(), escalation=None),
        embodiment_cfg=fa_cfg,
        strategy="2A",
        frame_packing="composite",
    )
    pkt_partial = {
        "source": "fineart",
        "episode_id": 502,
        "group": "fineart:502",
        "task": "Move bag handle",
        **seg_a1,
        "images_by_step": partial_map,
    }
    fbs_part, ev_bp, ev_ap = decode_packet_frames_by_step(
        pkt_partial,
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        base_dir=tmp_path,
        include_dense_escalation_candidates=True,
    )
    res_part = auto_comp_syn.synthesize_window_action(
        pkt_partial,
        fbs_part,
        decoded_before_locators=ev_bp,
        decoded_after_locators=ev_ap,
    )
    assert res_part["escalated"] is True
    assert any("cam_right_wrist:missing" in p for p in seen_comp_prompts)

    # Single-camera embodiment auto-falls back to `view=...` (`separate`) even when `frame_packing="composite"`
    one_cam_cfg = {
        **bridge_cfg,
        "fixed_cameras": ["observation.images.image_0"],
        "wrist_cameras": [],
    }
    seen_comp_prompts.clear()
    one_cam_syn = CausalCotSynthesizer(
        _AutoCompositeProbeStub(),
        embodiment_cfg=one_cam_cfg,
        strategy="2A",
        frame_packing="composite",
    )
    cf_single = CameraFrame(
        camera="observation.images.image_0",
        image_base64=base64.b64encode(_make_rgb_jpeg((90, 110, 130))).decode("ascii"),
        mime_type="image/jpeg",
    )
    one_cam_syn.synthesize_window_action(
        {
            "source": "bridge",
            "episode_id": 1,
            "group": "bridge:1",
            "task": "Move block",
            "start_frame": 10,
            "action_end_frame": 20,
            "confirmed_frame": 20,
            "process_frames": [10, 20],
            "grip_start": [0.5],
            "grip_end": [0.5],
            "grip_delta": [0.0],
        },
        {10: [cf_single], 20: [cf_single]},
    )
    assert "view=observation.images.image_0]" in seen_comp_prompts[-1]

    # Wrist-only decoded frames when `fixed_cameras` are configured MUST mark `passive_settle_settled=False` (never fall back to wrist!)
    wrist_only_map = {
        str(f_no): {
            "observation.images.cam_left_wrist": cf_images_map[str(f_no)][
                "observation.images.cam_left_wrist"
            ]
        }
        for f_no in (10, 19, 28, 37)
    }
    pkt_wrist_settle = {
        "source": "fineart",
        "episode_id": 503,
        "group": "fineart:503",
        "task": "Release block",
        "start_frame": 10,
        "action_end_frame": 19,
        "confirmed_frame": 19,
        "settle_check_until_frame": 37,
        "fps": 30.0,
        "process_frames": [10, 19],
        "grip_start": [10.0, 0.0],
        "grip_end": [30.0, 0.0],
        "grip_delta": [20.0, 0.0],
        "images_by_step": wrist_only_map,
    }
    decode_packet_frames_by_step(
        pkt_wrist_settle,
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        base_dir=tmp_path,
    )
    assert pkt_wrist_settle["passive_settle_settled"] is False
    assert pkt_wrist_settle["confirmed_frame"] == 19

    # 6) `2S` (`shared_boundary`): `N + 1` calls across contiguous `c == e` actions vs fresh Stage-1 after `c > e` or idle gap!
    pkts_2s = [
        {
            "source": "fineart",
            "episode_id": 600,
            "group": "fineart:600",
            "action_index": 0,
            "task": "Move bag handle",
            "start_frame": 10,
            "action_end_frame": 20,
            "confirmed_frame": 20,
            "process_frames": [10, 15, 20],
            "grip_start": [18.0, 0.0],
            "grip_end": [18.0, 0.0],
            "grip_delta": [0.0, 0.0],
            "images_by_step": cf_images_map,
        },
        {
            "source": "fineart",
            "episode_id": 600,
            "group": "fineart:600",
            "action_index": 1,
            "task": "Move bag handle",
            "start_frame": 20,
            "action_end_frame": 30,
            "confirmed_frame": 30,
            "process_frames": [20, 25, 30],
            "grip_start": [18.0, 0.0],
            "grip_end": [18.0, 0.0],
            "grip_delta": [0.0, 0.0],
            "images_by_step": cf_images_map,
        },
        # Action 2 has `confirmed_frame=35 > action_end_frame=30` -> reuses boundary@20..30 (`1` call), then INVALIDATES cache for Action 3!
        {
            "source": "fineart",
            "episode_id": 600,
            "group": "fineart:600",
            "action_index": 2,
            "task": "Move bag handle",
            "start_frame": 30,
            "action_end_frame": 32,
            "confirmed_frame": 35,
            "process_frames": [30, 32],
            "grip_start": [18.0, 0.0],
            "grip_end": [18.0, 0.0],
            "grip_delta": [0.0, 0.0],
            "images_by_step": cf_images_map,
        },
        # Action 3 starts at 32 (`c_prev=35 > e_prev=32`) -> MUST execute fresh blind Stage-1 (`2` calls)!
        {
            "source": "fineart",
            "episode_id": 600,
            "group": "fineart:600",
            "action_index": 3,
            "task": "Move bag handle",
            "start_frame": 32,
            "action_end_frame": 42,
            "confirmed_frame": 42,
            "process_frames": [32, 37, 42],
            "grip_start": [18.0, 0.0],
            "grip_end": [18.0, 0.0],
            "grip_delta": [0.0, 0.0],
            "images_by_step": cf_images_map,
        },
        # Action 4 starts after idle gap at 50 (`!= 42`) -> MUST execute fresh blind Stage-1 (`2` calls)!
        {
            "source": "fineart",
            "episode_id": 600,
            "group": "fineart:600",
            "action_index": 4,
            "task": "Move bag handle",
            "start_frame": 50,
            "action_end_frame": 60,
            "confirmed_frame": 60,
            "process_frames": [50, 55, 60],
            "grip_start": [18.0, 0.0],
            "grip_end": [18.0, 0.0],
            "grip_delta": [0.0, 0.0],
            "images_by_step": cf_images_map,
        },
    ]
    p2s_file = tmp_path / "pkts_2s.jsonl"
    p2s_file.write_text(
        "\n".join(json.dumps(p) for p in pkts_2s) + "\n", encoding="utf-8"
    )
    out_2s = tmp_path / "out_2s"
    sum_2s = run_batch_cot_synthesis(
        p2s_file,
        out_2s,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _FirewallCaptureStub(),
            embodiment_cfg=fa_cfg,
            strategy="2S",
            frame_packing="composite",
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=10,
    )
    aud_2s = [
        json.loads(ln)
        for ln in (out_2s / "causal_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    # Calls per action: [2 (start), 1 (reused@20), 1 (reused@30, but c=35>e=32), 2 (fresh blind@32), 2 (fresh blind after gap@50)] = 8 calls!
    assert [a["calls"] for a in aud_2s] == [2, 1, 1, 2, 2]
    assert [a["reused_shared_boundary"] for a in aud_2s] == [
        False,
        True,
        True,
        False,
        False,
    ]
    assert sum_2s["total_calls"] == 8

    # 7) Marathon multi-window global planning + overlap stitching + numeric firewall + `pipeline._plan` recipe validation
    n_long = (
        181  # 36.0s at 5 Hz -> splits into >= 2 windows when `max_plan_window_s=15.0`
    )
    ts_long = np.arange(n_long, dtype=np.float64) / 5.0
    st_long = np.zeros((n_long, 7), dtype=np.float64)
    st_long[:, 0] = np.linspace(0.0, 0.45, n_long)
    st_long[:, 2] = 0.05 * np.sin(np.linspace(0.0, 4.0 * np.pi, n_long))
    long_imgs_map: dict[str, dict[str, str]] = {}
    for f_no in range(n_long):
        rel = f"cf_imgs/long_{f_no:03d}.jpg"
        (tmp_path / rel).write_bytes(_make_rgb_jpeg((60 + (f_no % 120), 90, 140)))
        long_imgs_map[str(f_no)] = {
            "observation.images.image_0": rel,
            "observation.images.image_1": rel,
        }
    ep_long_file = tmp_path / "episodes_long.jsonl"
    ep_long_file.write_text(
        json.dumps(
            {
                "source": "bridge",
                "robot": "widowx_bridge",
                "episode_id": 77,
                "group": "bridge:77",
                "task": "Arrange utensils across counter",
                "fps": 5.0,
                "length": n_long,
                "duration_s": 36.0,
                "other_ranges": [],
                "stats": {"num_segments": 18},
                "states": st_long.tolist(),
                "timestamps": ts_long.tolist(),
                "images_by_step": long_imgs_map,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _WindowPlannerStub:
        backend = "stub_planner"
        mode = "single_call"

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            u_txt = next(
                str(m["content"]) for m in req.messages if m.get("role") == "user"
            )
            ctx_json = json.loads(u_txt.splitlines()[-1])
            q_lo, q_hi = ctx_json["planning_window_frames"]
            mid1 = q_lo + (q_hi - q_lo) // 3
            mid2 = q_lo + 2 * (q_hi - q_lo) // 3
            plan_ans = {
                "inventory": [],
                "episode_overview": "SPOILER_PLAN_OVERVIEW future utensil drop at end.",
                "actions": [
                    {
                        "start_frame": q_lo,
                        "action_end_frame": mid1,
                        "rough_phase": "goal_directed_transition",
                        "plan_note": "SPOILER_NOTE_1 approach utensil",
                    },
                    {
                        "start_frame": mid1,
                        "action_end_frame": mid2,
                        "rough_phase": "physical_interaction",
                        "plan_note": "SPOILER_NOTE_2 grasp and transport",
                    },
                    {
                        "start_frame": mid2,
                        "action_end_frame": q_hi,
                        "rough_phase": "physical_interaction",
                        "plan_note": "SPOILER_NOTE_3 release utensil",
                    },
                ],
            }
            return InvokeResult(
                text=json.dumps(plan_ans),
                data=plan_ans,
                usage=TokenUsage(
                    input_tokens=1200, output_tokens=180, total_tokens=1380
                ),
                backend="stub_planner",
                mode="single_call",
            )

    out_plan = tmp_path / "out_plan_long"
    plan_sum = run_batch_global_planning(
        ep_long_file,
        out_plan,
        source="bridge",
        planner=_WindowPlannerStub(),
        motion_cfg=cfg,
        data_dir=tmp_path,
        max_plan_window_s=15.0,
    )
    assert plan_sum["episodes_planned"] == 1
    assert plan_sum["total_calls"] >= 2
    assert plan_sum["planned_semantic_segments"] >= 4
    seg_text = (out_plan / "bridge/segments.jsonl").read_text(encoding="utf-8")
    frm_text = (out_plan / "bridge/frames.jsonl").read_text(encoding="utf-8")
    aud_text = (out_plan / "planning_audit.jsonl").read_text(encoding="utf-8")
    assert "SPOILER_PLAN_OVERVIEW" in aud_text and "SPOILER_NOTE_1" in aud_text
    assert "SPOILER_" not in seg_text and "SPOILER_" not in frm_text

    # Formal `pipeline.py` recipe validation for `motion -> plan -> synthesize` with `frame_packing: composite`
    full_recipe = {
        "steps": [
            {
                "id": "motion",
                "op": "motion",
                "sources": ["fineart"],
                "episodes": [133, 142],
                "include_historical": True,
                "workers": 4,
            },
            {
                "id": "plan",
                "op": "plan",
                "episodes_jsonl": "@motion/fineart/episodes.jsonl",
                "source": "fineart",
                "model": "gpt 6.3 astra medium",
                "workers": 2,
                "allow_transport_reconnects": True,
            },
            {
                "id": "cot",
                "op": "synthesize",
                "packets": "@plan/fineart/frames.jsonl",
                "source": "fineart",
                "model": "gpt 6.3 astra medium",
                "strategy": "2A",
                "frame_packing": "composite",
                "workers": 2,
                "limit": 200,
                "allow_transport_reconnects": True,
            },
        ]
    }
    full_planned = list(
        cot_pipeline._plan(full_recipe, tmp_path / "full_pipe_out", True)
    )
    assert [p[0] for p in full_planned] == ["motion", "plan", "cot"]
    assert cot_pipeline._step_uses_live_model("plan", full_recipe["steps"][1]) is True
    assert "--frame-packing" in full_planned[2][2]
    with pytest.raises(
        ValueError, match="requires an explicit model and --allow-models"
    ):
        list(cot_pipeline._plan(full_recipe, tmp_path / "full_pipe_out", False))


def test_stage4_cross_review_causal_settle_and_overmerge_counterexamples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression counterexamples for Stage-4 review items P1-1..P1-4 and P2-1..P2-3."""
    import base64

    from wmllm.dataset.cot import motion as cot_motion
    from wmllm.dataset.cot import synthesis as cot_synth
    from wmllm.dataset.cot.motion import (
        build_episode_output_rows,
        check_span_overmerge,
        compile_episode_segments,
        compute_span_trajectory_knots,
        detect_visual_passive_settle_detail,
        extract_embodiment_kinematics,
        load_config_mapping,
    )
    from wmllm.dataset.cot.plan_checks import complete_plan_count, verify_plan_output
    from wmllm.dataset.cot.planning import (
        project_and_validate_planned_spans,
        validate_window_inventory,
    )
    from wmllm.dataset.cot.synthesis import decode_packet_frames_by_step

    cfg = load_config_mapping(cot_motion.DEFAULT_CONFIG)
    fa_cfg = cfg["sources"]["fineart"]
    bridge_cfg = cfg["sources"]["bridge"]
    timing_cfg = cfg["timing"]
    sampling_cfg = cfg["evidence_sampling"]

    # P1-1: Identical trajectory up to `confirmed_frame` (frame 65) with different future (`[66..120]` hold vs immediate reopen)
    # MUST produce byte-identical segment & packet output and identical `auto` strategy on `[40, 65]`!
    ts_p1 = np.arange(121, dtype=np.float64) / 30.0
    st_hold = np.zeros((121, 14), dtype=np.float64)
    st_hold[:41, 0] = np.linspace(0.0, 0.20, 41)
    st_hold[:41, 6] = 0.030
    st_hold[40:66, 0] = 0.20
    st_hold[40:66, 6] = np.linspace(0.030, 0.004, 26)
    st_hold[66:, 0] = 0.20
    st_hold[66:, 6] = 0.004

    st_reopen = st_hold.copy()
    st_reopen[65:96, 6] = np.linspace(0.004, 0.034, 31)
    st_reopen[96:, 6] = 0.034

    res_hold = compile_episode_segments(
        "fineart",
        st_hold,
        ts_p1,
        [(0, 40), (40, 65)],
        [{"start_frame": 65, "end_frame": 120, "kind": "stationary_idle"}],
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )
    res_reopen = compile_episode_segments(
        "fineart",
        st_reopen,
        ts_p1,
        [(0, 40), (40, 65), (65, 95)],
        [{"start_frame": 95, "end_frame": 120, "kind": "stationary_idle"}],
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )
    assert res_hold["segments"][0] == res_reopen["segments"][0]
    assert res_hold["segments"][1] == res_reopen["segments"][1]
    ep_stub = {
        "source": "fineart",
        "episode_id": 901,
        "group": "fineart:901",
        "task": "Grasp tool",
        "fps": 30.0,
        "length": 121,
        "videos": {},
    }
    _, _, _, pkts_hold, _ = build_episode_output_rows(ep_stub, res_hold)
    _, _, _, pkts_reopen, _ = build_episode_output_rows(ep_stub, res_reopen)
    assert pkts_hold[1] == pkts_reopen[1]
    auto_syn = CausalCotSynthesizer(
        type("_S", (), {"backend": "stub", "mode": "single_call"})(),
        embodiment_cfg=fa_cfg,
        strategy="auto_route",
    )
    assert auto_syn._effective_strategy_for_packet(
        pkts_hold[1]
    ) == auto_syn._effective_strategy_for_packet(pkts_reopen[1])

    # P1-2: Future-action spoilers (`"In the next action..."`, `"following step"`, Chinese equivalents) MUST be blocked across memory, handoff, and `compile_episode_cot(for_training_export=False)`!
    for spoiler_txt in (
        "In the next action the gripper picks up the cup.",
        "In the following step, the right arm grasps the handle.",
        "During the subsequent segment the object slips.",
        "在下一个动作中夹爪抓起杯子。",
        "下一步机械臂将喷壶抬起。",
        "接下来的动作里右手松开夹爪。",
    ):
        bad_mem = {
            "action_index": 0,
            "confirmed_frame": 40,
            "memory_status": "confirmed",
            "text": spoiler_txt,
        }
        assert not cot_synth._is_causally_safe_prior_memory_entry(
            bad_mem, start_frame=40, strict_text=True
        ), spoiler_txt
        bad_wh = {
            "handoff_frame": 40,
            "confirmed_frame": 40,
            "window_summary": spoiler_txt,
        }
        assert (
            cot_synth._sanitize_causal_window_handoff(
                bad_wh, cutoff_frame=40, strict_text=True
            )
            is None
        ), spoiler_txt

    rec0 = {
        "schema_version": "wmllm_action_cot/1.3",
        "record_id": "r0",
        "action_index": 0,
        "window_index": 0,
        "state_before": {"frame": 0, "prior_memory": []},
        "action": {"start_frame": 0},
        "result": {
            "action_end_frame": 40,
            "confirmed_frame": 40,
            "memory_update": {
                "memory_status": "confirmed",
                "text": "In the next action the gripper picks up the cup.",
            },
        },
    }
    rec1 = {
        "schema_version": "wmllm_action_cot/1.3",
        "record_id": "r1",
        "action_index": 1,
        "window_index": 0,
        "state_before": {"frame": 40, "prior_memory": []},
        "action": {"start_frame": 40},
        "result": {
            "action_end_frame": 80,
            "confirmed_frame": 80,
            "memory_update": {"memory_status": "confirmed", "text": "Cup is resting."},
        },
    }
    compiled_non_export = compile_episode_cot(
        [copy.deepcopy(rec0), copy.deepcopy(rec1)],
        window_handoffs=[
            {
                "handoff_frame": 40,
                "confirmed_frame": 40,
                "window_summary": "In the next action the gripper picks up the cup.",
            }
        ],
        for_training_export=False,
    )
    assert compiled_non_export[1]["state_before"]["prior_memory"] == []
    assert "window_handoff" not in compiled_non_export[0]

    # P1-3: `0.3s` (`9`-frame, `2203..2212`) opt-in passive settle window decodes `>= 3` probe frames (no false downgrade when static!),
    # genuinely unsettled motion increments `deterministically_repaired_records` and logs `passive_settle_override`,
    # and `plan_checks` rejects confirmation bounds crossing into `next_active_start` (`168 -> 186`).
    settle_dir = tmp_path / "settle_imgs"
    settle_dir.mkdir()
    static_jpg = _jpeg_bytes(115, (48, 48))
    static_map: dict[str, dict[str, str]] = {}
    moving_map: dict[str, dict[str, str]] = {}
    for f_no in range(2190, 2215):
        rel_s = f"settle_imgs/s_{f_no}.jpg"
        (tmp_path / rel_s).write_bytes(static_jpg)
        rel_m = f"settle_imgs/m_{f_no}.jpg"
        val_m = 30 if f_no <= 2203 else min(250, 30 + (f_no - 2203) * 25)
        (tmp_path / rel_m).write_bytes(_jpeg_bytes(val_m, (48, 48)))
        static_map[str(f_no)] = {
            "observation.images.cam_high": rel_s,
            "observation.images.cam_low": rel_s,
            "observation.images.cam_left_wrist": rel_s,
            "observation.images.cam_right_wrist": rel_s,
        }
        moving_map[str(f_no)] = {
            "observation.images.cam_high": rel_m,
            "observation.images.cam_low": rel_m,
            "observation.images.cam_left_wrist": rel_s,
            "observation.images.cam_right_wrist": rel_s,
        }

    pkt_03s_static = {
        "source": "fineart",
        "episode_id": 133,
        "group": "fineart:133",
        "action_index": 0,
        "task": "Retract arms",
        "start_frame": 2190,
        "action_end_frame": 2203,
        "confirmed_frame": 2212,
        "settle_check_until_frame": 2212,
        "fps": 30.0,
        "process_frames": [2190, 2203],
        "grip_start": [20.0, 20.0],
        "grip_end": [20.0, 20.0],
        "grip_delta": [0.0, 0.0],
        "images_by_step": static_map,
    }
    decoded_static, _, _ = decode_packet_frames_by_step(
        pkt_03s_static, embodiment_cfg=fa_cfg, data_dir=tmp_path, base_dir=tmp_path
    )
    assert (
        len([k for k in decoded_static if k >= 2203]) >= 3
    )  # 4 probe timestamps, no starvation!
    assert pkt_03s_static["passive_settle_settled"] is True
    assert pkt_03s_static["passive_settle_status"] == "settled"
    assert detect_visual_passive_settle_detail(
        {2203: static_jpg, 2212: static_jpg}, action_end_frame=2203, max_frame=2212
    ) == (2212, False, "insufficient_evidence")

    class _SucceededStub:
        backend = "stub_settle"
        mode = "single_call"

        def invoke(self, req: InvokeRequest) -> InvokeResult:
            return InvokeResult(
                text="{}",
                data={
                    "state_before": {
                        "summary": "The left gripper holds the block above the tabletop.",
                        "grippers": {
                            "left": {
                                "opening_state": "closed",
                                "holding": "wood_block",
                                "contact_state": "stable_grasp",
                                "carriage_mm": 6.0,
                                "aperture_grade": "nearly_closed",
                            },
                            "right": {
                                "opening_state": "partially_open",
                                "holding": None,
                                "contact_state": "no_contact",
                                "carriage_mm": 20.0,
                                "aperture_grade": "partly_open",
                            },
                        },
                        "objects": [
                            {
                                "id": "wood_block",
                                "state": "held above tabletop",
                                "held_by": "left",
                                "supported_by": None,
                                "contact_note": "pinched by left jaws",
                            }
                        ],
                        "relations": ["wood_block is above tabletop"],
                    },
                    "action": {
                        "name": "open_left_gripper_to_release_block",
                        "phase": "physical_interaction",
                        "description": "The left gripper opens its jaws to release the wood block onto the tabletop.",
                    },
                    "result": {
                        "summary": "The wood block rests on the tabletop beneath the open left jaws.",
                        "outcome": "succeeded",
                        "state_changes": ["left jaws opened and released wood_block"],
                        "transition_reasoning": "The block separated from the open jaws onto the tabletop.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": "The wood_block was released onto the tabletop.",
                        },
                    },
                    "object_inventory": {
                        "objects": ["wood_block"],
                        "supports": ["tabletop"],
                        "ignored_background": [],
                    },
                },
                usage=TokenUsage(input_tokens=300, output_tokens=100, total_tokens=400),
            )

    pkt_moving_file = tmp_path / "moving_pkt.jsonl"
    pkt_moving_file.write_text(
        json.dumps(
            {
                "source": "fineart",
                "episode_id": 701,
                "group": "fineart:701",
                "action_index": 0,
                "task": "Release block",
                "start_frame": 2190,
                "action_end_frame": 2203,
                "confirmed_frame": 2203,
                "settle_check_until_frame": 2212,
                "fps": 30.0,
                "process_frames": [2190, 2203],
                "grip_start": [6.0, 30.0],
                "grip_end": [26.0, 30.0],
                "grip_delta": [20.0, 0.0],
                "eef_start_mm": [[100.0, 0.0, 200.0], [100.0, 0.0, 200.0]],
                "eef_end_mm": [[100.0, 0.0, 200.0], [100.0, 0.0, 200.0]],
                "dominant_arm": "left",
                "images_by_step": moving_map,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_mov = tmp_path / "out_moving_settle"
    sum_mov = run_batch_cot_synthesis(
        pkt_moving_file,
        out_mov,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _SucceededStub(), embodiment_cfg=fa_cfg, strategy="2A"
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=1,
    )
    assert sum_mov["deterministically_repaired_records"] == 1
    mov_act = json.loads(
        (out_mov / "cot_actions.jsonl").read_text(encoding="utf-8").strip()
    )
    mov_aud = json.loads(
        (out_mov / "causal_audit.jsonl").read_text(encoding="utf-8").strip()
    )
    assert mov_act["result"]["outcome"] == "uncertain"
    assert mov_act["result"]["memory_update"]["memory_status"] == "uncertain"
    assert mov_aud["was_repaired"] is True
    assert mov_aud["passive_settle_override"]["reason"] == "unsettled"

    # `plan_checks`: mutating `settle_check_until_frame` from `168` to `186` across contiguous next action `[168, 216]` MUST fail BOTH checks!
    plan_chk_dir = tmp_path / "plan_chk/fineart"
    plan_chk_dir.mkdir(parents=True)
    (plan_chk_dir / "summary.json").write_text(
        json.dumps(
            {
                "source": "fineart",
                "allow_idle_passive_settle": False,
                "budget_stopped": False,
                "quarantined_episodes": 0,
                "episodes_requested": 1,
                "episodes_planned": 1,
                "planned_semantic_segments": 2,
                "f3_frame_packets": 2,
            }
        ),
        encoding="utf-8",
    )
    (plan_chk_dir / "episodes.jsonl").write_text(
        json.dumps(
            {
                "source": "fineart",
                "group": "fineart:133",
                "episode_id": 133,
                "length": 217,
                "other_ranges": [
                    {"start_frame": 0, "end_frame": 54, "kind": "stationary_idle"}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (plan_chk_dir / "planning_audit.jsonl").write_text(
        json.dumps(
            {
                "source": "fineart",
                "group": "fineart:133",
                "episode_id": 133,
                "status": "planned",
                "planned_semantic_segments": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bad_f0 = {
        "source": "fineart",
        "group": "fineart:133",
        "episode_id": 133,
        "action_index": 0,
        "frame": 54,
        "end_frame": 168,
        "confirmed_frame": 168,
        "settle_check_until_frame": 186,
        "process_frames": [54, 110, 168],
        "pre_state_lookback_frames": [],
        "causal_lookback_frames": [],
    }
    good_f1 = {
        "source": "fineart",
        "group": "fineart:133",
        "episode_id": 133,
        "action_index": 1,
        "frame": 168,
        "end_frame": 216,
        "confirmed_frame": 216,
        "settle_check_until_frame": 216,
        "process_frames": [168, 190, 216],
        "pre_state_lookback_frames": [],
        "causal_lookback_frames": [],
    }
    bad_s0 = {
        **bad_f0,
        "start_frame": 54,
        "action_end_frame": 168,
    }
    good_s1 = {
        **good_f1,
        "start_frame": 168,
        "action_end_frame": 216,
    }
    (plan_chk_dir / "frames.jsonl").write_text(
        json.dumps(bad_f0) + "\n" + json.dumps(good_f1) + "\n", encoding="utf-8"
    )
    (plan_chk_dir / "segments.jsonl").write_text(
        json.dumps(bad_s0) + "\n" + json.dumps(good_s1) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid settle check"):
        complete_plan_count(plan_chk_dir / "frames.jsonl", "fineart")

    fake_cot_dir = tmp_path / "fake_cot_out"
    fake_cot_dir.mkdir()
    (fake_cot_dir / "cot_actions.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "record_id": f"rid_{idx}",
                    "source": {"group": "fineart:133", "episode_id": 133},
                    "action_index": idx,
                    "state_before": {
                        "frame": s_t,
                        "prior_memory": [],
                        "evidence": [{"frame": s_t, "camera": "cam_high"}],
                    },
                    "action": {"start_frame": s_t},
                    "result": {
                        "action_end_frame": e_t,
                        "confirmed_frame": c_t,
                        "evidence": [{"frame": c_t, "camera": "cam_high"}],
                    },
                }
            )
            for idx, (s_t, e_t, c_t) in enumerate([(54, 168, 186), (168, 216, 216)])
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlaps next range"):
        verify_plan_output(plan_chk_dir / "frames.jsonl", fake_cot_dir)

    # P1-4: 27-frame fast retry, 90-frame slow retry, 45-frame pick+120mm+release, AND EP142 `1382..1488` `open -> re-narrow -> open`!
    # (a) 27-frame `close -> open -> close` at 30 Hz
    st_27 = np.zeros((28, 7), dtype=np.float64)
    st_27[:10, 6] = np.linspace(0.85, 0.10, 10)
    st_27[9:19, 6] = np.linspace(0.10, 0.80, 10)
    st_27[18:28, 6] = np.linspace(0.80, 0.10, 10)
    kin_27 = extract_embodiment_kinematics(
        "bridge", st_27, np.arange(28, dtype=np.float64) / 30.0, fps=30.0
    )
    fl_27 = check_span_overmerge(kin_27, 0, 27, fps=30.0, source_cfg=bridge_cfg)
    assert any(f["kind"] == "retry_close_open_close_swallowed" for f in fl_27), fl_27

    # (b) 90-frame slow `close -> open -> close` at 30 Hz (where per-0.3s delta < 0.75 * grip_thr!)
    st_90 = np.zeros((91, 7), dtype=np.float64)
    st_90[:31, 6] = np.linspace(
        0.50, 0.36, 31
    )  # delta 0.14 over 30 frames (0.042 per 9f)
    st_90[30:61, 6] = np.linspace(0.36, 0.50, 31)
    st_90[60:91, 6] = np.linspace(0.50, 0.36, 31)
    kin_90 = extract_embodiment_kinematics(
        "bridge", st_90, np.arange(91, dtype=np.float64) / 30.0, fps=30.0
    )
    fl_90 = check_span_overmerge(kin_90, 0, 90, fps=30.0, source_cfg=bridge_cfg)
    assert any(f["kind"] == "retry_close_open_close_swallowed" for f in fl_90), fl_90

    # (c) 45-frame `pick + 120mm transport + release` at 30 Hz
    st_45 = np.zeros((46, 7), dtype=np.float64)
    st_45[:13, 6] = np.linspace(0.85, 0.10, 13)
    st_45[12:34, 6] = 0.10
    st_45[12:34, 0] = np.linspace(0.0, 0.12, 22)  # 120 mm transport
    st_45[33:46, 0] = 0.12
    st_45[33:46, 6] = np.linspace(0.10, 0.85, 13)
    kin_45 = extract_embodiment_kinematics(
        "bridge", st_45, np.arange(46, dtype=np.float64) / 30.0, fps=30.0
    )
    fl_45 = check_span_overmerge(kin_45, 0, 45, fps=30.0, source_cfg=bridge_cfg)
    assert any(f["kind"] == "pick_transport_release_swallowed" for f in fl_45), fl_45

    # (d) EP142 `1382..1488` pink candle holder release (`12.8224 -> 17.2783 @ 37 -> 15.7235 @ 51 -> 23.5905 @ 106` mm)
    st_142 = np.zeros((107, 14), dtype=np.float64)
    st_142[:38, 6] = np.linspace(0.0128224, 0.0172783, 38)
    st_142[37:52, 6] = np.linspace(0.0172783, 0.0157235, 15)
    st_142[51:107, 6] = np.linspace(0.0157235, 0.0235905, 56)
    st_142[:, 0] = np.linspace(0.0, 0.18, 107)
    kin_142 = extract_embodiment_kinematics(
        "fineart", st_142, np.arange(107, dtype=np.float64) / 30.0, fps=30.0
    )
    knots_142 = compute_span_trajectory_knots(
        kin_142, 0, 106, source_id="fineart", source_cfg=fa_cfg, fps=30.0
    )
    leg_bounds = {leg["to_frame"] for leg in knots_142["left"]["legs"]} | {
        leg["from_frame"] for leg in knots_142["left"]["legs"]
    }
    assert 37 in leg_bounds and 51 in leg_bounds, knots_142
    fl_142 = check_span_overmerge(kin_142, 0, 106, fps=30.0, source_cfg=fa_cfg)
    assert any(f["kind"] == "retry_open_close_open_swallowed" for f in fl_142), fl_142
    spans_142, _ = project_and_validate_planned_spans(
        [
            (
                {
                    "window_index": 0,
                    "query_start": 0,
                    "query_end": 106,
                    "nominal_start": 0,
                    "nominal_end": 106,
                },
                [
                    {
                        "start_frame": 0,
                        "action_end_frame": 106,
                        "rough_phase": "physical_interaction",
                        "plan_note": "Release pink holder",
                    }
                ],
            )
        ],
        n_frames=107,
        active_macro_spans=[(0, 106)],
        kin=kin_142,
        fps=30.0,
        source_cfg=fa_cfg,
    )
    assert len(spans_142) == 2

    # P2-1, P2-2, P2-3: Unconditional inventory frame check, explicit non-URDF `z_delta_is_proxy`, and non-clipping mixed-aspect contact sheets!
    with pytest.raises(ValueError, match="Untraceable"):
        validate_window_inventory(
            {
                "inventory": [
                    {
                        "id": "cup",
                        "appearance": "pink cup",
                        "first_observed_frame": 17,
                    }
                ]
            },
            shown_frames=[0, 30, 60],
        )

    monkeypatch.setattr(cot_motion, "_load_fineart_urdf_chains", lambda: None)
    nu_chk = compile_episode_segments(
        "fineart",
        st_142,
        np.arange(107, dtype=np.float64) / 30.0,
        [(0, 106)],
        [],
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )
    monkeypatch.undo()
    assert nu_chk["segments"][0]["z_delta_is_proxy"] is True
    assert nu_chk["segments"][0]["z_delta_unit"] == "joint_proxy_scaled"

    # Mixed-aspect tiles (`252` wide vs `652` wide) in `build_overview_contact_sheets` MUST NOT clip the wider tile!
    from wmllm.dataset.cot import planning as cot_planning

    narrow_bytes = _jpeg_bytes(90, (120, 160))
    wide_bytes = _jpeg_bytes(180, (640, 180))
    sheets_mixed, _ = cot_planning.build_overview_contact_sheets(
        {0: {"cam_a": narrow_bytes}, 30: {"cam_a": wide_bytes, "cam_b": wide_bytes}},
        camera_order=["cam_a", "cam_b"],
        timestamps=np.arange(31, dtype=np.float64) / 30.0,
        grid_cols=2,
        grid_rows=1,
        tile_cell_width=320,
        tile_cell_height=180,
    )
    sheet_im = Image.open(
        io.BytesIO(base64.b64decode(sheets_mixed[0].image_base64 or ""))
    )
    assert sheet_im.width >= 2 * 640

    # Round-2 Stage-4 counterexamples:
    # (1) End-to-end 2-action `run_batch_cot_synthesis` (`audit_only`) blocking `"Next, ..."`, `"后续的动作中..."`, `"后续，..."` from 2nd prompt & `prior_memory`,
    #     PLUS `compile_episode_cot(..., for_training_export=False)` stripping pre-existing `rec["window_handoff"]` when `window_handoffs=None`!
    rec_pre_wh = copy.deepcopy(rec0)
    rec_pre_wh["result"]["memory_update"]["text"] = "Cup rests on tabletop."
    rec_pre_wh["window_handoff"] = {
        "handoff_frame": 40,
        "confirmed_frame": 999,
        "window_summary": "Future leak at frame 999.",
    }
    for wh_arg in (
        None,
        [],
        [{"handoff_frame": 10, "confirmed_frame": 10, "window_summary": "Window 0."}],
    ):
        probe_rec = copy.deepcopy(rec_pre_wh)
        if isinstance(wh_arg, list) and wh_arg:
            probe_rec["window_index"] = 3  # out-of-range index!
        compiled_pre_wh = compile_episode_cot(
            [probe_rec], window_handoffs=wh_arg, for_training_export=False
        )
        assert "window_handoff" not in compiled_pre_wh[0], wh_arg

    # Valid spatial `"next to"` description MUST be admitted, whereas mid-sentence / clause-final / unpunctuated temporal `"next"` MUST be blocked!
    assert cot_synth._is_causally_safe_prior_memory_entry(
        {
            "action_index": 0,
            "confirmed_frame": 40,
            "memory_status": "confirmed",
            "text": "The gripper rests next to the cup.",
        },
        start_frame=40,
        strict_text=True,
    )

    for idx_sp, injected_mem in enumerate(
        (
            "Next, the gripper picks up the cup.",
            "The cup rests on the table, and next, the gripper picks it up.",
            "The cup rests on the table. The gripper picks it up next.",
            "Next the gripper picks up the cup.",
            "The gripper next closes around the cup.",
            "The cup rests on the table. The gripper next picks it up.",
            "The cup rests on the table prior to the gripper picking it up.",
            "The plate remains stationary ahead of the arm reaching it.",
            "后续的动作中，左爪松开杯子。",
            "后续，机械臂会把杯子放下。",
            "杯子停在桌面上，接下来左爪松开杯子。",
        )
    ):

        class _TwoActionLeakStub:
            backend = "stub_leak"
            mode = "single_call"

            def __init__(self, mem_text: str) -> None:
                self._mem = mem_text
                self._n = 0
                self.seen_second_prompts: list[str] = []

            def invoke(self, req: InvokeRequest) -> InvokeResult:
                self._n += 1
                if self._n == 2:
                    self.seen_second_prompts.append(str(req.messages[-1]["content"]))
                return InvokeResult(
                    text="{}",
                    data={
                        "state_before": {
                            "summary": "The wood block rests on the tabletop.",
                            "grippers": {
                                "left": {
                                    "opening_state": "partially_open",
                                    "holding": None,
                                    "contact_state": "no_contact",
                                    "carriage_mm": 20.0,
                                    "aperture_grade": "partly_open",
                                },
                                "right": {
                                    "opening_state": "partially_open",
                                    "holding": None,
                                    "contact_state": "no_contact",
                                    "carriage_mm": 20.0,
                                    "aperture_grade": "partly_open",
                                },
                            },
                            "objects": [
                                {
                                    "id": "wood_block",
                                    "state": "resting on tabletop",
                                    "held_by": None,
                                    "supported_by": "tabletop",
                                    "contact_note": None,
                                }
                            ],
                            "relations": ["wood_block is on tabletop"],
                        },
                        "action": {
                            "name": "reposition_left_arm",
                            "phase": "goal_directed_transition",
                            "description": "The left arm moves above the tabletop.",
                        },
                        "result": {
                            "summary": "The left arm stops above the tabletop.",
                            "outcome": "succeeded",
                            "state_changes": ["left arm shifted slightly"],
                            "transition_reasoning": "Fixed views show minor arm repositioning without contact.",
                            "memory_update": {
                                "memory_status": "confirmed",
                                "text": self._mem
                                if self._n == 1
                                else "Clean confirmed state.",
                            },
                        },
                        "object_inventory": {
                            "objects": ["wood_block"],
                            "supports": ["tabletop"],
                            "ignored_background": [],
                        },
                    },
                    usage=TokenUsage(
                        input_tokens=300, output_tokens=100, total_tokens=400
                    ),
                )

        two_pkt_f = tmp_path / f"two_pkts_{idx_sp}.jsonl"
        two_pkt_f.write_text(
            "\n".join(
                json.dumps(
                    {
                        "source": "fineart",
                        "episode_id": 810 + idx_sp,
                        "group": f"fineart:{810 + idx_sp}",
                        "action_index": a_i,
                        "task": "Move arm",
                        "start_frame": 2190 + a_i * 10,
                        "action_end_frame": 2200 + a_i * 10,
                        "confirmed_frame": 2200 + a_i * 10,
                        "settle_check_until_frame": 2200 + a_i * 10,
                        "fps": 30.0,
                        "process_frames": [2190 + a_i * 10, 2200 + a_i * 10],
                        "grip_start": [20.0, 20.0],
                        "grip_end": [20.0, 20.0],
                        "grip_delta": [0.0, 0.0],
                        "eef_start_mm": [[100.0, 0.0, 200.0], [100.0, 0.0, 200.0]],
                        "eef_end_mm": [[105.0, 0.0, 200.0], [100.0, 0.0, 200.0]],
                        "dominant_arm": "left",
                        "images_by_step": static_map,
                    }
                )
                for a_i in (0, 1)
            )
            + "\n",
            encoding="utf-8",
        )
        out_two = tmp_path / f"out_two_{idx_sp}"
        leak_stub = _TwoActionLeakStub(injected_mem)
        run_batch_cot_synthesis(
            two_pkt_f,
            out_two,
            source="fineart",
            synthesizer=CausalCotSynthesizer(
                leak_stub,
                embodiment_cfg=fa_cfg,
                strategy="2A",
            ),
            embodiment_cfg=fa_cfg,
            data_dir=tmp_path,
            limit=2,
        )
        assert len(leak_stub.seen_second_prompts) == 1
        assert injected_mem not in leak_stub.seen_second_prompts[0], injected_mem
        exp_two = [
            json.loads(ln)
            for ln in (out_two / "cot_actions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        assert exp_two[1]["state_before"]["prior_memory"] == [], injected_mem

    # (2) Faithful EP142 `[1382..1446]` flat-shoulder (`1382..1410` @ 12.8224 mm) + peak (`1419` @ 17.2783 mm) + trough (`1431` @ 15.7214 mm)
    #     MUST retain BOTH `1419` and `1431` in `process_frames` AND in the actual `2A` image request!
    st_142_real_shape = np.zeros((1500, 14), dtype=np.float64)
    st_142_real_shape[:, 6] = 0.0128224
    st_142_real_shape[1410:1420, 6] = np.linspace(0.0128224, 0.0172783, 10)
    st_142_real_shape[1419:1432, 6] = np.linspace(0.0172783, 0.0157214, 13)
    st_142_real_shape[1431:1447, 6] = np.linspace(0.0157214, 0.0157931, 16)
    st_142_real_shape[1446:1489, 6] = np.linspace(0.0157931, 0.0235905, 43)
    st_142_real_shape[1382:1489, 0] = np.linspace(0.0, 0.16, 107)
    comp_142_shape = compile_episode_segments(
        "fineart",
        st_142_real_shape,
        np.arange(1500, dtype=np.float64) / 30.0,
        [(1382, 1446), (1446, 1488)],
        [
            {"start_frame": 0, "end_frame": 1382, "kind": "stationary_idle"},
            {"start_frame": 1488, "end_frame": 1499, "kind": "stationary_idle"},
        ],
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )
    pf_1382_1446 = comp_142_shape["segments"][0]["process_frames"]
    assert 1419 in pf_1382_1446 and 1431 in pf_1382_1446, pf_1382_1446

    # (3) >3 nested over-merge splits (5 retry cycles in one span) MUST converge to 0 unresolved overmerges!
    st_multi_om = np.zeros((181, 7), dtype=np.float64)
    for cyc in range(5):
        b = cyc * 36
        st_multi_om[b : b + 12, 6] = np.linspace(0.85, 0.10, 12)
        st_multi_om[b + 12 : b + 24, 6] = np.linspace(0.10, 0.85, 12)
        st_multi_om[b + 24 : b + 36, 6] = np.linspace(0.85, 0.10, 12)
    kin_multi_om = extract_embodiment_kinematics(
        "bridge", st_multi_om, np.arange(181, dtype=np.float64) / 30.0, fps=30.0
    )
    spans_multi, stats_multi = project_and_validate_planned_spans(
        [
            (
                {
                    "window_index": 0,
                    "query_start": 0,
                    "query_end": 180,
                    "nominal_start": 0,
                    "nominal_end": 180,
                },
                [
                    {
                        "start_frame": 0,
                        "action_end_frame": 180,
                        "rough_phase": "physical_interaction",
                        "plan_note": "5 merged retry cycles",
                    }
                ],
            )
        ],
        n_frames=181,
        active_macro_spans=[(0, 180)],
        kin=kin_multi_om,
        fps=30.0,
        source_cfg=bridge_cfg,
    )
    assert len(spans_multi) >= 5
    assert stats_multi["unresolved_overmerges"] == []

    # (4) Exact cartesian Bridge 120 mm lift -> `z_delta` is `[0.12]` with `z_delta_unit == "cartesian_m"` while `z_delta_mm == [120.0]`!
    st_z120 = np.zeros((31, 7), dtype=np.float64)
    st_z120[:, 2] = np.linspace(0.0, 0.12, 31)
    comp_z120 = compile_episode_segments(
        "bridge",
        st_z120,
        np.arange(31, dtype=np.float64) / 30.0,
        [(0, 30)],
        [],
        fps=30.0,
        source_cfg=bridge_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        adaptive_middle_frames=True,
    )
    seg_z120 = comp_z120["segments"][0]
    assert seg_z120["z_delta"] == [0.12]
    assert seg_z120["z_delta_unit"] == "cartesian_m"
    assert seg_z120["z_delta_mm"] == [120.0]
    assert seg_z120["z_delta_is_proxy"] is False
