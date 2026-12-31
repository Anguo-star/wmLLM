"""Regression and adversarial counterexample tests for CoT Waves 0–3 (Quality & Quota Closure)."""

from __future__ import annotations

import base64
import copy
import io
import itertools
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from tools.data import annotate_fineart_world_states as annotation
from tools.data.compile_slow_sft_jsonl import compile_world_state_records
from tools.data.freeze_paired_benchmark import freeze_paired_benchmark
from wmllm.agent.backends import InvokeRequest, InvokeResult, TokenUsage
from wmllm.api import FineARTEeDeltaProtocol, ThinkMode, parse_causal_response
from wmllm.api.types import CameraFrame
from wmllm.dataset.cot import kinematic_self_check as ksc
from wmllm.dataset.cot import motion, planning, review
from wmllm.dataset.cot.plan_checkpoint import (
    PlanCheckpoint,
    _response_digest,
    compute_weighted_credits,
)
from wmllm.dataset.cot.synthesis import (
    BudgetExceededError,
    CausalCotSynthesizer,
    TokenBudgetTracker,
    _BudgetedInvokerProxy,
    _compress_prior_memory_window,
    collect_cot_issues,
    run_batch_cot_synthesis,
)


def _jpeg_bytes(color: tuple[int, int, int] = (90, 120, 150)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _base_fineart_cfg() -> dict[str, Any]:
    cfg = motion.load_config_mapping(motion.DEFAULT_CONFIG)
    return copy.deepcopy(cfg["sources"]["fineart"])


def _sample_valid_record(
    *,
    action_desc: str = "Raise the left arm while carrying the pink holder toward the platform, then lower and align it beside the other holder.",
    transition_txt: str = "The holder moves with the left gripper throughout transport. No placement or release occurs within this interval.",
    left_holding: str | None = "pink_holder",
    right_holding: str | None = None,
    obj_held_by: str | None = "left",
    obj_support: str | None = "left_gripper",
    right_opening: str = "open",
    right_carriage_mm: float = 38.5,
    right_aperture_grade: str = "nearly_fully_open",
) -> dict[str, Any]:
    return {
        "schema_version": "wmllm_action_cot/1.3",
        "record_id": "rec_test_0001",
        "source": {"dataset_id": "FineART", "episode_id": 142, "group": "fineart:142"},
        "task": "Pick & Place candle stick holders",
        "action_index": 2,
        "state_before": {
            "frame": 100,
            "summary": "The left gripper holds the pink holder above the wooden tabletop.",
            "grippers": {
                "left": {
                    "opening_state": "partially_open",
                    "holding": left_holding,
                    "contact_state": "stable_grasp" if left_holding else "no_contact",
                    "carriage_mm": 12.8,
                    "aperture_grade": "partly_open",
                    "position_mm": [210.0, 120.0, 180.0],
                },
                "right": {
                    "opening_state": right_opening,
                    "holding": right_holding,
                    "contact_state": "stable_grasp" if right_holding else "no_contact",
                    "carriage_mm": right_carriage_mm,
                    "aperture_grade": right_aperture_grade,
                    "position_mm": [200.0, -180.0, 220.0],
                },
            },
            "objects": [
                {
                    "id": "pink_holder",
                    "state": "retained upright between the left jaws",
                    "held_by": obj_held_by,
                    "supported_by": obj_support,
                    "contact_note": "jaws around upper stem",
                }
            ],
            "relations": ["pink_holder is above the wooden tabletop"],
            "prior_memory": [],
            "evidence": [
                {
                    "frame": 100,
                    "camera": "observation.images.cam_high",
                    "image": "frames/f100.jpg",
                }
            ],
        },
        "action": {
            "name": "Transport pink holder toward platform",
            "phase": "physical_interaction",
            "description": action_desc,
            "start_frame": 100,
            "effectors": [
                {
                    "id": "left",
                    "parameters": {
                        "grip_start": 12.8,
                        "grip_end": 12.8,
                        "grip_delta": 0.0,
                    },
                },
                {
                    "id": "right",
                    "parameters": {
                        "grip_start": 38.5,
                        "grip_end": 38.5,
                        "grip_delta": 0.0,
                    },
                },
            ],
        },
        "result": {
            "summary": "The pink holder is aligned above the platform in the left gripper.",
            "outcome": "succeeded",
            "state_changes": ["pink_holder moved above the platform"],
            "transition_reasoning": transition_txt,
            "memory_update": {
                "memory_status": "confirmed",
                "text": "The left gripper retains pink_holder above the black perforated platform.",
            },
            "action_end_frame": 160,
            "confirmed_frame": 160,
            "evidence": [
                {
                    "frame": 160,
                    "camera": "observation.images.cam_high",
                    "image": "frames/f160.jpg",
                }
            ],
        },
        "object_inventory": {
            "objects": ["pink_holder"],
            "supports": ["wooden_tabletop", "black_perforated_platform"],
            "ignored_background": ["cables"],
        },
    }


def test_wave2_four_validator_fixes_and_adversarial_counterexamples() -> None:
    fa_cfg = _base_fineart_cfg()

    # 1. Gripper-as-support (`left_gripper`), tabletop synonym (`wooden_table` vs `tabletop`),
    #    multi-phase Z (`Raise ... then lower ...`), and `No placement or release occurs` negation -> ZERO false positives!
    rec_clean = _sample_valid_record()
    issues_clean = collect_cot_issues(
        rec_clean,
        embodiment_cfg=fa_cfg,
        locked_supports={"tabletop"},
        measured_kinematics={
            "grip_start": [12.8, 38.5],
            "grip_end": [12.8, 38.5],
            "grip_delta": [0.0, 0.0],
            "grip_range": [0.2, 0.1],
            "gripper_event_delta": 2.0,
            "z_delta_mm": [77.1, -1.2],
            "z_max_rise_mm": [111.0, 0.5],
            "z_max_drop_mm": [33.9, 1.7],
            "dominant_arm": "left",
        },
    )
    assert issues_clean == []

    # Counterexample 1a: Cross-tier support confusion (`black_perforated_platform` when locked is ONLY `tabletop`) MUST still flag!
    rec_cross_tier = _sample_valid_record(
        left_holding=None,
        obj_held_by="none",
        obj_support="black_perforated_platform",
    )
    issues_tier = collect_cot_issues(
        rec_cross_tier,
        embodiment_cfg=fa_cfg,
        locked_supports={"wooden_table"},
    )
    assert any(i.code == "support_alias_drift" for i in issues_tier)

    # 2. Bimanual co-holding (`left_and_right` / `left and right`) passes when BOTH grippers hold the bag,
    #    and FAILS when left gripper is empty while claiming `left_and_right`!
    rec_bimanual_ok = _sample_valid_record(
        left_holding="pink_holder",
        right_holding="pink_holder",
        obj_held_by="left and right",
        obj_support="both grippers",
    )
    assert (
        collect_cot_issues(
            rec_bimanual_ok, embodiment_cfg=fa_cfg, locked_supports={"tabletop"}
        )
        == []
    )
    rec_bimanual_fake = _sample_valid_record(
        left_holding=None,
        right_holding="pink_holder",
        obj_held_by="left_and_right",
        obj_support="both_grippers",
    )
    issues_fake_hold = collect_cot_issues(rec_bimanual_fake, embodiment_cfg=fa_cfg)
    assert any(
        i.code == "gripper_object_holding_conflict" and i.severity == "error"
        for i in issues_fake_hold
    )

    # 3. Jaw open-then-narrow with genuine excursion (`grip_range=14.88 > |+11.65|`) + `No closing motion...` +
    #    `already released holder` + `holder's narrow neck` -> ZERO false positives!
    rec_jaw_ok = _sample_valid_record(
        action_desc=(
            "The right arm lowers the retained tool around the holder's narrow neck, "
            "opens its jaws around the handle, then rises while slightly narrowing the jaws."
        ),
        transition_txt=(
            "The right fingertips withdraw from the already released holder. "
            "No closing motion establishing retention occurs after release."
        ),
        right_opening="closed",
        right_carriage_mm=1.55,
        right_aperture_grade="nearly_closed",
    )
    issues_jaw_ok = collect_cot_issues(
        rec_jaw_ok,
        embodiment_cfg=fa_cfg,
        measured_kinematics={
            "grip_start": [12.8, 1.55],
            "grip_end": [12.8, 13.20],
            "grip_delta": [0.0, 11.65],
            "grip_range": [0.1, 14.88],
            "gripper_event_delta": 2.0,
            "z_delta_mm": [0.0, -54.0],
            "z_max_rise_mm": [0.2, 28.0],
            "z_max_drop_mm": [0.2, 82.0],
            "dominant_arm": "right",
        },
    )
    assert issues_jaw_ok == []

    # Counterexample 3a: Monotonic opening (`grip_delta=+11.65, grip_range=11.65`, zero reversal!) claiming closing MUST error!
    rec_jaw_bad = _sample_valid_record(
        action_desc="The right arm lowers and closes its jaws tightly around the handle.",
        transition_txt="The right jaws close around the handle.",
        right_opening="closed",
        right_carriage_mm=1.55,
        right_aperture_grade="nearly_closed",
    )
    issues_jaw_bad = collect_cot_issues(
        rec_jaw_bad,
        embodiment_cfg=fa_cfg,
        measured_kinematics={
            "grip_start": [12.8, 1.55],
            "grip_end": [12.8, 13.20],
            "grip_delta": [0.0, 11.65],
            "grip_range": [0.1, 11.65],
            "gripper_event_delta": 2.0,
            "dominant_arm": "right",
        },
    )
    assert any(
        i.code == "jaw_direction_conflict" and i.severity == "error"
        for i in issues_jaw_bad
    )

    # Counterexample 3b: Monotonic rise (`z_rise=110, z_drop=0.3`) claiming pure downward motion MUST flag!
    rec_z_bad = _sample_valid_record(
        action_desc="The left arm lowers straight downward toward the table.",
    )
    issues_z_bad = collect_cot_issues(
        rec_z_bad,
        embodiment_cfg=fa_cfg,
        measured_kinematics={
            "grip_start": [12.8, 38.5],
            "grip_end": [12.8, 38.5],
            "grip_delta": [0.0, 0.0],
            "gripper_event_delta": 2.0,
            "z_delta_mm": [109.7, 0.0],
            "z_max_rise_mm": [110.0, 0.2],
            "z_max_drop_mm": [0.3, 0.2],
            "dominant_arm": "left",
        },
    )
    assert any(i.code == "z_direction_conflict" for i in issues_z_bad)


def _fineart_pair(tmp_path: Path):
    jpg = _jpeg_bytes()
    for f in (10, 15, 20, 25, 30):
        for cam in (
            "observation.images.cam_high",
            "observation.images.cam_low",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        ):
            p = tmp_path / f"f{f}_{cam}.jpg"
            p.write_bytes(jpg)

    def _img_map(frames: list[int]) -> dict[str, dict[str, str]]:
        return {
            str(f): {
                cam: str(tmp_path / f"f{f}_{cam}.jpg")
                for cam in (
                    "observation.images.cam_high",
                    "observation.images.cam_low",
                    "observation.images.cam_left_wrist",
                    "observation.images.cam_right_wrist",
                )
            }
            for f in frames
        }

    # Real EEF packets (`eef_start_mm` & `eef_end_mm` populated!) previously broke 100% of 2S reuses
    pkts = [
        {
            "source": "fineart",
            "episode_id": 701,
            "group": "fineart:701",
            "action_index": 0,
            "task": "Pick pink holder",
            "start_frame": 10,
            "action_end_frame": 20,
            "confirmed_frame": 20,
            "process_frames": [10, 15, 20],
            "grip_start": [30.0, 38.0],
            "grip_end": [12.0, 38.0],
            "grip_delta": [-18.0, 0.0],
            "grip_range": [18.0, 0.1],
            "eef_start_mm": [[200.0, 150.0, 220.0], [200.0, -150.0, 220.0]],
            "eef_end_mm": [[210.0, 140.0, 140.0], [200.0, -150.0, 220.0]],
            "images_by_step": _img_map([10, 15, 20]),
        },
        {
            "source": "fineart",
            "episode_id": 701,
            "group": "fineart:701",
            "action_index": 1,
            "task": "Pick pink holder",
            "start_frame": 20,
            "action_end_frame": 30,
            "confirmed_frame": 30,
            "process_frames": [20, 25, 30],
            "grip_start": [12.0, 38.0],
            "grip_end": [12.0, 38.0],
            "grip_delta": [0.0, 0.0],
            "grip_range": [0.2, 0.1],
            "eef_start_mm": [[210.0, 140.0, 140.0], [200.0, -150.0, 220.0]],
            "eef_end_mm": [[220.0, 100.0, 240.0], [200.0, -150.0, 220.0]],
            "images_by_step": _img_map([20, 25, 30]),
        },
    ]
    pkt_path = tmp_path / "pkts_2s_eef.jsonl"
    pkt_path.write_text("\n".join(json.dumps(p) for p in pkts) + "\n", encoding="utf-8")

    class _Compact2SStub:
        mode = "single_call"
        backend = "stub"

        def invoke(self, request: InvokeRequest) -> InvokeResult:
            sb_payload = {
                "summary": "The left gripper is positioned near the pink holder on the wooden tabletop.",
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
                        "carriage_mm": 38.0,
                        "aperture_grade": "nearly_fully_open",
                    },
                },
                "objects": [
                    {
                        "id": "pink_holder",
                        "state": "upright on the wooden tabletop",
                        "held_by": "none",
                        "supported_by": "wooden_tabletop",
                        "contact_note": None,
                    }
                ],
                "relations": ["pink_holder rests on the wooden tabletop"],
            }
            inv_payload = {
                "objects": ["pink_holder"],
                "supports": ["wooden_tabletop"],
                "ignored_background": ["cables"],
            }
            if request.schema_name == "cot_stage1_pre_state":
                data = {"state_before": sb_payload, "object_inventory": inv_payload}
            else:
                # Compact Stage-2 schema: does NOT emit `state_before` or `object_inventory`!
                assert "state_before" not in (request.schema or {}).get(
                    "properties", {}
                )
                data = {
                    "action": {
                        "name": "Grasp pink holder with left gripper",
                        "phase": "physical_interaction",
                        "description": "The left arm lowers and closes its jaws around the pink holder.",
                    },
                    "result": {
                        "summary": "The left gripper holds the pink holder.",
                        "outcome": "succeeded",
                        "state_changes": ["left jaws closed on pink_holder"],
                        "transition_reasoning": "The left jaws closed around the stem and retained the holder.",
                        "memory_update": {
                            "memory_status": "confirmed",
                            "text": "The left gripper holds pink_holder on the wooden tabletop.",
                        },
                    },
                    "boundary_state_after": {
                        "state_after": sb_payload,
                        "object_inventory_after": inv_payload,
                    },
                }
            return InvokeResult(
                text=json.dumps(data),
                data=data,
                usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
            )

    class _AutoStub:
        mode = "single_call"
        backend = "stub"

        def invoke(self, request):
            stub = _Compact2SStub()
            if request.schema_name == "cot_stage1_pre_state":
                return stub.invoke(request)
            data = stub.invoke(replace(request, schema={})).data
            data.pop("boundary_state_after")
            if "state_before" in request.schema["properties"]:
                data.update(
                    stub.invoke(
                        replace(request, schema_name="cot_stage1_pre_state")
                    ).data
                )
            return InvokeResult(
                text=json.dumps(data),
                data=data,
                request_id="gen:turn",
                usage=TokenUsage(input_tokens=100, output_tokens=20),
            )

    return pkts, pkt_path, _Compact2SStub, _AutoStub


def test_wave1_2s_real_eef_reuse_compact_schema_and_struct_error_preservation(
    tmp_path: Path,
) -> None:
    fa_cfg = _base_fineart_cfg()
    pkts, pkt_path, _Compact2SStub, _AutoStub = _fineart_pair(tmp_path)
    synth_2s = CausalCotSynthesizer(
        _Compact2SStub(),
        embodiment_cfg=fa_cfg,
        strategy="2S",
        frame_packing="hybrid",
        memory_window_policy="sliding_k_plus_active",
        compact_stage2_schema=True,
    )
    out_dir = tmp_path / "out_2s_eef"
    summary = run_batch_cot_synthesis(
        pkt_path,
        out_dir,
        source="fineart",
        synthesizer=synth_2s,
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=2,
    )
    assert summary["records_synthesized"] == 2
    assert (
        summary["total_calls"] == 3
    )  # 2 calls on Action 0 + 1 call on Action 1 (reused!)
    audits = [
        json.loads(x)
        for x in (out_dir / "causal_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [a["reused_shared_boundary"] for a in audits] == [False, True]
    exported = [
        json.loads(x)
        for x in (out_dir / "cot_actions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(r["provenance"]["forward_safe_pre_state"] is True for r in exported)
    assert [r["provenance"]["stage1_called"] for r in exported] == [True, False]
    assert all(r["provenance"]["pre_state_mode"] == "blind_pre_state" for r in exported)
    assert summary["live_usage"]["weighted_credits"] == 600
    assert summary["replayed_usage"]["calls"] == summary["unmetered_calls"] == 0
    assert all(
        a["raw_model_outcome"] == a["final_outcome"] == "succeeded"
        and a["passive_settle_status"]
        for a in audits
    )
    assert exported[1]["state_before"]["grippers"]["left"]["position_mm"] == [
        210.0,
        140.0,
        140.0,
    ]

    frames = {
        i: [
            CameraFrame(camera=cam, path=path)
            for cam, path in pkts[0]["images_by_step"][str(i)].items()
        ]
        for i in (10, 15, 20)
    }
    probe = synth_2s.synthesize_window_action(pkts[0], frames)
    foreign = {
        **probe["next_shared_boundary_state"],
        "frame": 10,
        "episode_key": "foreign",
    }
    fallback = synth_2s.synthesize_window_action(
        pkts[0], frames, shared_boundary_state=foreign
    )
    assert fallback["calls"] == 2 and fallback["record"]["provenance"]["stage1_called"]
    assert not fallback["reused_shared_boundary"]
    injected = copy.deepcopy(probe["next_shared_boundary_state"])
    injected["frame"] = 10
    injected["state_before"]["grippers"]["left"]["position_mm"] = [900, 800, 700]
    assert (
        synth_2s.synthesize_window_action(
            pkts[0], frames, shared_boundary_state=injected
        )["calls"]
        == 2
    )
    with pytest.raises(ValueError, match="frozen history"):
        synth_2s.synthesize_window_action(
            {**pkts[0], "frozen_prior_memory": [{"confirmed_frame": 19}]}, frames
        )

    for risk, expected in (("high", "2C"), ("low", "2A")):
        synth = CausalCotSynthesizer(
            _AutoStub(),
            embodiment_cfg=fa_cfg,
            strategy="auto_route",
            compact_stage2_schema=True,
        )
        probe = synth.synthesize_window_action(
            {
                **pkts[0],
                "risk_tier": risk,
                "passive_settle_settled": False,
                "passive_settle_status": "insufficient_evidence",
            },
            frames,
        )
        prov = probe["record"]["provenance"]
        assert (
            prov["requested_strategy"] == "auto_route" and prov["strategy"] == expected
        )
        assert (
            prov["forward_safe_pre_state"]
            is prov["stage1_called"]
            is (expected == "2C")
        )
        assert prov["pre_state_mode"] == (
            "blind_pre_state" if expected == "2C" else "posthoc_2A"
        )
        assert (
            probe["raw_model_outcome"] == "succeeded"
            and probe["final_outcome"] == "uncertain"
        )
        assert probe["passive_settle_status"] == "insufficient_evidence"
        assert "gen:turn" in probe["generator_session_ids"]

    # P0-2 Counterexample: Malformed payload (`missing required action.phase`) + semantic error (`jaw_direction_conflict`)
    # MUST NOT drop `malformed_model_payload` in `audit_only`!
    class _BrokenPlusSemanticErrorStub:
        mode = "single_call"
        backend = "stub"

        def invoke(self, request: InvokeRequest) -> InvokeResult:
            bad = {
                "state_before": {
                    "summary": "The left gripper is open above the holder.",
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
                            "carriage_mm": 38.0,
                            "aperture_grade": "nearly_fully_open",
                        },
                    },
                    "objects": [],
                    "relations": [],
                },
                "action": {
                    "name": "Bad payload missing phase",
                    # MISSING required `"phase"` -> structural schema error!
                    "description": "The left arm opens its jaws wide.",  # conflicts with grip_delta = -18.0!
                },
                "result": {
                    "summary": "Closed on holder.",
                    "outcome": "succeeded",
                    "state_changes": [],
                    "transition_reasoning": "The left jaws open wide.",
                    "memory_update": {
                        "memory_status": "confirmed",
                        "text": "Closed jaws on holder.",
                    },
                },
                "object_inventory": {
                    "objects": [],
                    "supports": [],
                    "ignored_background": [],
                },
            }
            return InvokeResult(
                text=json.dumps(bad),
                data=bad,
                usage=TokenUsage(input_tokens=50, output_tokens=10, total_tokens=60),
            )

    out_bad = tmp_path / "out_struct_plus_sem"
    sum_bad = run_batch_cot_synthesis(
        pkt_path,
        out_bad,
        source="fineart",
        synthesizer=CausalCotSynthesizer(
            _BrokenPlusSemanticErrorStub(),
            embodiment_cfg=fa_cfg,
            strategy="2A",
            gate_mode="audit_only",
        ),
        embodiment_cfg=fa_cfg,
        data_dir=tmp_path,
        limit=1,
    )
    assert sum_bad["quarantined_records"] == 1
    assert sum_bad["records_synthesized"] == 0
    audit = json.loads((out_bad / "causal_audit.jsonl").read_text())
    assert {"malformed_model_payload", "jaw_direction_conflict"} <= {
        i["code"] for i in audit["issues"]
    }


@pytest.mark.parametrize("cap", [4999, 5000, 5001])
def test_codex_app_server_first_packet_then_weighted_gate(tmp_path, cap):
    cfg = _base_fineart_cfg()
    _, path, _, auto_stub = _fineart_pair(tmp_path)

    class Server(auto_stub):
        backend = "codex_app_server"
        calls = 0

        def invoke(self, request):
            self.calls += 1
            assert TokenBudgetTracker.estimate_min_request_tokens(request) < cap
            return replace(super().invoke(request), usage=TokenUsage(input_tokens=4500, output_tokens=100))

    class Bounded(Server):
        def usage_upper_bound(self, request):
            return 4500, 100

    for server, mode in (
        (Server(), "in_flight_reserved_floor_plus_inter_call_gate"),
        (Bounded(), "hard_weighted_upper_bound"),
    ):
        out = tmp_path / mode
        checkpoint = PlanCheckpoint(server, out, None, ("offline",), None, server_max_calls=6)
        run_batch_cot_synthesis(
            path, out, source="fineart", limit=2, data_dir=tmp_path, embodiment_cfg=cfg,
            synthesizer=CausalCotSynthesizer(checkpoint, embodiment_cfg=cfg, strategy="2A", gate_mode="audit_only"),
            max_weighted_credits=cap,
        )
        summary = json.loads((out / "summary.json").read_text())
        expected = 0 if isinstance(server, Bounded) and cap < 5000 else 1
        assert summary["budget_stopped"] and summary["budget_mode"] == mode
        assert summary["records_synthesized"] == summary["live_usage"]["calls"] == server.calls == expected
        assert summary["live_usage"]["weighted_credits"] == 5000 * expected
        assert summary["budget_overrun_weighted_credits"] == max(0, 5000 * expected - cap)
        reason = "consumed_weighted_credits" if expected and cap <= 5000 else "remaining_weighted_credits"
        assert reason in summary["budget_stop_reason"]


def test_shared_estimated_image_reservations_prevent_concurrent_overspend():
    parent = TokenBudgetTracker(None, max_weighted_credits=20000)
    workers = [TokenBudgetTracker(None, parent=parent) for _ in range(2)]
    frame = CameraFrame(camera="front", image_base64=base64.b64encode(_jpeg_bytes()).decode())
    request = InvokeRequest(messages=[{"role": "user", "content": "inspect"}], frames=(frame,) * 4)
    entered, release = threading.Event(), threading.Event()

    class Server:
        backend = "codex_app_server"
        calls = 0

        def invoke(self, request):
            self.calls += 1
            entered.set()
            assert release.wait(5)
            return InvokeResult(text="done", usage=TokenUsage(input_tokens=3000, output_tokens=1000))

    server = Server()
    first, second = [_BudgetedInvokerProxy(server, w) for w in workers]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(first.invoke, request)
        try:
            assert entered.wait(5)
            assert 4 * 512 + 5 * 2048 <= parent.in_flight_weighted_credits < 20000
            assert workers[0].in_flight_weighted_credits == parent.in_flight_weighted_credits
            with pytest.raises(BudgetExceededError, match="remaining_weighted"):
                second.invoke(request)
        finally:
            release.set()
        pending.result()
    assert server.calls == 1 and parent.live_weighted_credits == 8000
    assert all(t.in_flight_weighted_credits == t.in_flight_tokens == 0 for t in (parent, *workers))


def test_wave1_checkpoint_replay_zero_live_budget_and_forward_sft_isolation(
    tmp_path: Path,
) -> None:
    # 1. PlanCheckpoint rejects corrupted/schema-invalid checkpoint & replayed usage costs 0 live weighted credits
    class _Inner:
        mode = "single_call"
        backend = "offline"
        calls = 0

        def invoke(self, request: InvokeRequest) -> InvokeResult:
            self.calls += 1
            return InvokeResult(
                text='{"ok":"yes"}',
                data={"ok": "yes"},
                usage=TokenUsage(
                    input_tokens=1000,
                    cached_input_tokens=200,
                    output_tokens=100,
                    total_tokens=1100,
                ),
            )

    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["ok"],
        "properties": {"ok": {"type": "string"}},
    }
    req = InvokeRequest(
        messages=[{"role": "user", "content": "ping"}],
        frames=(
            CameraFrame(
                camera="cam", image_base64=base64.b64encode(_jpeg_bytes()).decode()
            ),
        ),
        schema=schema,
    )
    inner = _Inner()
    cp1 = PlanCheckpoint(inner, tmp_path / "run1", None, ("m1",), 120)
    res1 = cp1.invoke(req)
    assert compute_weighted_credits(res1.usage) == 800 + 10 + 500  # 1310.0

    cp2 = PlanCheckpoint(inner, tmp_path / "run2", tmp_path / "run1", ("m1",), 120)
    tracker = TokenBudgetTracker(
        None, max_weighted_credits=500.0
    )  # smaller than 1310, but replay is FREE!
    res2 = cp2.invoke(req)
    assert cp2.last_call_was_replay is True
    tracker.record_after_call(res2, is_replay=cp2.last_call_was_replay)
    assert not tracker.stopped
    assert tracker.live_weighted_credits == 0.0
    assert tracker.replayed_weighted_credits == 1310.0

    proxy = _BudgetedInvokerProxy(cp2, tracker)
    assert proxy.invoke(req).data == res1.data
    assert inner.calls == 1 and tracker.replayed_calls == 2 and tracker.live_calls == 0
    saved = next((tmp_path / "run1/responses").glob("*.json"))
    original = saved.read_text()
    v2 = json.loads(original)
    assert v2["format_version"] == 2 and v2["response_digest"] == _response_digest(v2)
    v1 = {key: v2[key] for key in ("request_digest", "replayed", "usage", "data")}
    saved.write_text(json.dumps(v1))
    legacy = proxy.invoke(req)
    assert legacy.attempts == 1 and legacy.data == res1.data and legacy.usage == res1.usage
    assert tracker.live_calls == 0 and tracker.replayed_calls == 3 and inner.calls == 1
    upgraded = json.loads((cp2.out / saved.name).read_text())
    assert upgraded["format_version"] == 2 and upgraded["attempts"] == 1
    assert upgraded["request_id"] is None and upgraded["replayed"] is True
    assert upgraded["response_digest"] == _response_digest(upgraded)
    for patch in (
        {"request_digest": "wrong"},
        {"replayed": 1},
        {"attempts": True},
        {"response_digest": None},
        {"response_digest": _response_digest(v1)},
        {"usage": {**v1["usage"], "invalid": 0}},
        {"usage": {**v1["usage"], "invalid": True}},
        {"usage": {"total_tokens": 0}},
        {"data": {"ok": 1}},
        *({"format_version": version} for version in (None, False, 0, 1, 2, 99, 2.0, "2")),
    ):
        saved.write_text(json.dumps({**v1, **patch}))
        with pytest.raises(ValueError):
            proxy.invoke(req)
        assert not cp2.last_call_was_replay and inner.calls == 1
    saved.write_text(json.dumps(v1).replace('"ok": "yes"', '"ok": "no", "ok": "yes"'))
    with pytest.raises(ValueError, match="Duplicate"):
        proxy.invoke(req)
    for patch in ({"attempts": True}, {"attempts": 0}, {"format_version": 2.0}):
        forged = {**v2, **patch}
        forged["response_digest"] = _response_digest(forged)
        saved.write_text(json.dumps(forged))
        with pytest.raises(ValueError):
            proxy.invoke(req)
    for patch in (
        {"usage": {"input_tokens": True, "output_tokens": 1}},
        {"usage": {"input_tokens": 10, "cached_input_tokens": 20, "output_tokens": 1}},
        {"attempts": 0},
        {"request_id": []},
        {"format_version": 1},
        {"response_digest": "wrong"},
        {"data": {"ok": "schema valid but tampered"}},
    ):
        saved.write_text(json.dumps({**json.loads(original), **patch}))
        with pytest.raises(ValueError):
            proxy.invoke(req)
        assert not cp2.last_call_was_replay and inner.calls == 1
    for malformed in ('{"data":', '{"a":0,"a":1}'):
        saved.write_text(malformed)
        with pytest.raises(ValueError):
            proxy.invoke(req)
    saved.write_text(original)

    # Tamper with saved checkpoint data so it violates `schema` -> MUST raise ValueError on replay!
    saved_f = next((tmp_path / "run1/responses").glob("*.json"))
    bad_body = json.loads(saved_f.read_text())
    bad_body["data"] = {"ok": 12345}
    saved_f.write_text(json.dumps(bad_body))
    cp3 = PlanCheckpoint(inner, tmp_path / "run3", tmp_path / "run1", ("m1",), 120)
    with pytest.raises(ValueError, match="failed request schema"):
        cp3.invoke(req)


def test_blind_kinematics_and_posthoc_vlm_provenance(tmp_path, monkeypatch):
    row = {"sample_id": "blind", "task": "pick the cup", "subtask": "lift cup"}
    before = {
        side: {"carriage_mm": 30, "position_mm": [x, 20, 30]}
        for side, x in (("left", 200), ("right", 340))
    }
    step = {
        "before": {"robot_state": before, "images": ["before.jpg"]},
        "after": {"robot_state": copy.deepcopy(before), "images": ["after.jpg"]},
        "action": {"left": ["grip -10"], "right": ["wait"]},
    }
    other = copy.deepcopy(step)
    other["action"] = {"left": ["wait"], "right": ["move x +2"]}
    other["after"]["robot_state"]["right"]["position_mm"] = [360, 20, 30]
    ann = annotation._kinematic_annotate_step(row, step)
    changed = annotation._kinematic_annotate_step(row, other)
    assert ann["before_state"] == changed["before_state"]
    assert ann["after_state"] != changed["after_state"]
    assert ann["before_state"]["objects"][0]["pos_cm"] is None
    evidence = tmp_path / "evidence.jsonl"
    evidence.write_text(json.dumps({**row, "steps": [step]}) + "\n")
    monkeypatch.setattr(annotation, "_vlm_annotate_step", lambda *args, **kwargs: ann)
    for name in ("kinematics", "vlm", "openai"):
        dest = tmp_path / name
        annotation.annotate_evidence_files([evidence], dest, annotator=name, base_url="offline")
        sample = json.loads((dest / "world_state_records.jsonl").read_text())
        blind = name == "kinematics"
        assert sample["provenance"] == {
            "pre_state_mode": "blind_pre_state" if blind else "posthoc_2A",
            "forward_safe_pre_state": blind,
            "annotator": "kinematics" if blind else "vlm",
        }


def test_wave1_forward_sft_isolation_and_sim_probes(tmp_path: Path) -> None:
    ws_rec = {
        "sample_id": "s_leak_test",
        "scene_id": "ep_999",
        "task": "place block",
        "images_before": ["b0.jpg"],
        "images_after": ["a0.jpg"],
        "before_state": {
            "subtask": "place",
            "objects": [],
            "relations": [],
            "held_by": {"left": None, "right": None},
        },
        "after_state": {
            "subtask": "done",
            "objects": [],
            "relations": [],
            "held_by": {"left": None, "right": None},
        },
        "action_payload": {
            "steps": [{"left": ["move x +1.0"], "right": ["wait"]}],
            "progress": "POSTHOC_SECRET_SPOILER_TEXT",
            "primitive_summary": "POSTHOC_PRIMITIVE_SPOILER",
        },
        "transition": {
            "outcome_category": "progressed",
            "phase_transition": {"is_meaningful_decision_point": True},
        },
        "provenance": {"pre_state_mode": "posthoc_2A", "forward_safe_pre_state": False},
    }
    ws_file = tmp_path / "ws_posthoc.jsonl"
    ws_file.write_text(json.dumps(ws_rec) + "\n", encoding="utf-8")

    # Forward DESCRIBE must refuse `posthoc_2A`!
    with pytest.raises(ValueError, match="posthoc_2A"):
        compile_world_state_records(
            [ws_file], tmp_path / "blocked_desc", tasks=("describe",), val_ratio=0.0
        )

    # Posthoc/action-conditioned PREDICT + COMPARE allowed, and `progress` / `primitive_summary` MUST be stripped even in `legacy`!
    compile_world_state_records(
        [ws_file],
        tmp_path / "clean_pred",
        tasks=("predict", "compare"),
        label_profile="legacy",
        val_ratio=0.0,
    )
    pred_txt = (tmp_path / "clean_pred/train_sft.jsonl").read_text(encoding="utf-8")
    assert "POSTHOC_SECRET_SPOILER_TEXT" not in pred_txt
    assert "POSTHOC_PRIMITIVE_SPOILER" not in pred_txt

    ws_rec["provenance"] = {
        "pre_state_mode": "blind_pre_state",
        "forward_safe_pre_state": True,
        "strategy": "2S",
    }

    def compile_forward(name, *, style="both", siblings=()):
        ws_file.write_text("".join(json.dumps(row) + "\n" for row in (ws_rec, *siblings)))
        dest = tmp_path / name
        compile_world_state_records(
            [ws_file], dest, tasks=("describe", "slow_act"), cot_style=style, val_ratio=0
        )
        return (dest / "train_sft.jsonl").read_bytes()

    with pytest.raises(ValueError, match="measured"):
        compile_forward("missing")
    ws_rec["arms_before"] = {
        side: {"carriage_mm": 12.8, "position_mm": [120, 21, 43]}
        for side in ("left", "right")
    }
    ws_rec["candidate_skills"] = [
        {"kind": "place", "arm": "left", "pos_cm": [13, 2.1, 4.3], "outcome": "HIDDEN"},
        {"kind": "grasp", "arm": "right", "pos_cm": [1, 2, 3], "target": "HIDDEN"},
    ]
    first = compile_forward("blind")
    desc, free, sim = first.splitlines(keepends=True)
    assert b"POSTHOC" not in first and b"HIDDEN" not in first
    assert json.loads(desc)["task_type"] == "describe"
    assert json.loads(free)["cot_style"] == "free" and json.loads(sim)["cot_style"] == "sim"
    assert compile_forward("only_free", style="free") == desc + free
    assert compile_forward("only_sim", style="sim") == desc + sim
    proto = FineARTEeDeltaProtocol(position_unit="cm")

    def probes(row):
        system, _, answer = json.loads(row)["messages"]
        assert system["content"] == proto.render_system(think_mode=ThinkMode.SLOW)
        return parse_causal_response(answer["content"], protocol=proto, require_reasoning=True).sim_probes

    commit, = probes(sim)
    assert (commit.skill.kind, commit.verdict, commit.pred_outcome, commit.pred_failure) == (
        "place", "commit", "progressed", None,
    )
    ws_rec["after_state"]["subtask"] = "HIDDEN"
    ws_rec["primitive_summary"] = "HIDDEN"
    ws_rec["transition"] = {
        "outcome_category": "misaligned", "failure_code": "HIDDEN",
        "phase_transition": {"is_meaningful_decision_point": False, "next_focus": "HIDDEN"},
        "physical_facts": "must not be parsed by forward tasks",
    }
    assert compile_forward("different_future") == first
    ws_rec.pop("candidate_skills")
    projected = compile_forward("commands")
    command_probe, = probes(projected.splitlines()[-1])
    assert command_probe.skill.delta_cm == (1.0, 0.0, 0.0)
    assert command_probe.pred_failure is None and command_probe.pred_outcome == "progressed"
    ws_rec["action_payload"]["steps"][0]["left"] = ["wait"]
    assert compile_forward("stationary") == desc
    ws_rec["action_payload"]["steps"][0]["left"] = ["move x +1.0"]
    ws_rec.pop("after_state")
    ws_rec.pop("transition")
    assert compile_forward("no_outcome") == projected
    ws_rec["provenance"]["strategy"] = "2A"
    with pytest.raises(ValueError, match="posthoc"):
        compile_forward("contradictory")
    ws_rec.pop("provenance")
    with pytest.raises(ValueError, match="unverified"):
        compile_forward("unverified_real")
    ws_rec.update(visual_domain="sim", fork_group_id="fork")
    assert len(compile_forward("sim_truth").splitlines()) == 3
    sibling = {
        **ws_rec, "sample_id": "s_alt", "branch_type": "counterfactual",
        "candidate_skills": [{"kind": "grasp", "arm": "right", "pos_cm": [1, 2, 3]}],
        "transition": {"outcome_category": "misaligned", "failure_code": "SLIPPED"},
    }
    unrelated = (
        {**sibling, "sample_id": "other", "fork_group_id": "other"},
        {**sibling, "sample_id": "cross_scene", "scene_id": "other"},
        {**sibling, "sample_id": "real", "visual_domain": "real",
         "provenance": {"pre_state_mode": "blind_pre_state", "forward_safe_pre_state": True}},
    )
    assert compile_forward("unrelated", siblings=unrelated) == compile_forward("no_sibling")
    paired = compile_forward("same_fork", siblings=(sibling,))
    reject, paired_commit = probes(paired.splitlines()[-1])
    assert reject.verdict == "reject" and reject.pred_failure == "SLIPPED"
    assert paired_commit == command_probe
    ws_rec["transition"] = {"failure_code": "NOMINAL_SECRET", "outcome_category": "wrong_target"}
    ws_rec["after_state"] = {"subtask": "NOMINAL_SECRET"}
    assert compile_forward("changed_sim_future", siblings=(sibling,)) == paired
    for provenance in ({"strategy": "2A"}, {"pre_state_mode": "posthoc_2A"}, {"forward_safe_pre_state": False}):
        ws_rec["provenance"] = provenance
        with pytest.raises(ValueError, match="posthoc"):
            compile_forward("blocked_sim")
    ws_rec.pop("provenance")
    ws_rec["pre_state_provenance"] = "posthoc_2A"
    with pytest.raises(ValueError, match="posthoc"):
        compile_forward("blocked_marker")
    ws_rec["images_after"] = ws_rec["images_before"]
    with pytest.raises(ValueError, match="alias"):
        compile_forward("same_images")


def test_wave2_kinematic_self_check_and_wave3_cross_embodiment_review(
    tmp_path: Path,
) -> None:
    # 1. L1 0-image compact kinematic self-check + invalid citation escalation + bounded slot repair
    fa_cfg = _base_fineart_cfg()
    rec = _sample_valid_record(
        action_desc="Raise the left arm slightly and shift inward, then lower slightly above the platform.",
        transition_txt="The arm repositions cleanly.",
    )
    rec["action"]["start_frame"] = 0
    rec["result"]["action_end_frame"] = 20
    rec["result"]["confirmed_frame"] = 20
    fake_kin = {
        "pos_mm_is_exact_fk": True,
        "pos_mm": np.stack(
            [
                np.column_stack(
                    [
                        np.linspace(200.0, 220.0, 21),
                        np.linspace(100.0, 120.0, 21),
                        200.0
                        + np.concatenate(
                            [np.linspace(0, 30, 11), np.linspace(28, 15, 10)]
                        ),
                    ]
                ),
                np.tile([200.0, -150.0, 220.0], (21, 1)),
            ],
            axis=1,
        ),
        "excursion_pos": np.zeros((21, 2, 3), dtype=np.float64),
        "grip": np.tile([12.8, 38.5], (21, 1)),
    }
    ev_items = ksc.build_compact_kinematic_evidence(
        rec,
        [
            {
                "code": "z_direction_conflict",
                "detail": "[left] prose omits primary upward motion",
            }
        ],
        kin=fake_kin,
        embodiment_cfg=fa_cfg,
        fps=30.0,
    )
    assert ev_items is not None and len(ev_items) == 1
    valid_sample_frames = [row[0] for row in ev_items[0]["samples"]]
    assert (
        0 in valid_sample_frames
        and 10 in valid_sample_frames
        and 20 in valid_sample_frames
    )

    # Valid citation -> `keep` (`escalate_to_multimodal == False`)
    assert (
        ksc.validate_compact_self_check_reply(
            ev_items,
            {
                "checks": [
                    {
                        "action_index": 2,
                        "arm": "left",
                        "decision": "keep",
                        "frames": [0, 20],
                        "evidence": "Z rises +30 mm to frame 10 before lowering to +15 mm at frame 20.",
                    }
                ]
            },
        )
        == "keep"
    )
    # Hallucinated uncited frame `999` -> `'invalid'` -> escalates!
    assert (
        ksc.validate_compact_self_check_reply(
            ev_items,
            {
                "checks": [
                    {
                        "action_index": 2,
                        "arm": "left",
                        "decision": "keep",
                        "frames": [0, 999],
                        "evidence": "Invalid frame citation.",
                    }
                ]
            },
        )
        == "invalid"
    )
    patched = ksc.apply_bounded_prose_edits(
        rec,
        [
            {
                "slot_index": 1,
                "replacement": "The left arm rises 30 mm and lowers 15 mm.",
            }
        ],
    )
    assert (
        patched["action"]["description"] == "The left arm rises 30 mm and lowers 15 mm."
    )
    assert patched["record_id"] == rec["record_id"]

    # 2. Wave 3 Cross-embodiment `review.real_packet` across single-arm RoboCasa mobile base & DROID anti-spoiler
    img_p = tmp_path / "rc.jpg"
    img_p.write_bytes(_jpeg_bytes())
    rc_row = {
        "schema_version": "wmllm_action_cot/1.3",
        "record_id": "rc_01",
        "source": {
            "dataset_id": "robocasa_composite",
            "episode_id": 124,
            "group": "robocasa_composite:124",
        },
        "task": "Navigate to counter and pick mug",
        "action_index": 0,
        "state_before": {
            "frame": 0,
            "grippers": {
                "arm": {
                    "opening_state": "open",
                    "holding": None,
                    "contact_state": "no_contact",
                }
            },
            "prior_memory": [],
            "evidence": [
                {
                    "frame": 0,
                    "camera": "observation.images.robot0_agentview_left",
                    "image": img_p.name,
                }
            ],
        },
        "action": {
            "name": "Drive mobile base toward counter",
            "phase": "goal_directed_transition",
            "description": "The mobile base advances toward the counter while the arm holds ready posture.",
            "start_frame": 0,
            "effectors": [
                {
                    "id": "arm",
                    "parameters": {
                        "grip_start": 0.04,
                        "grip_end": 0.04,
                        "grip_delta": 0.0,
                    },
                }
            ],
            "mobile_base": {
                "base_path_m": 0.82,
                "observed_base_delta_xy_yaw": [0.75, 0.21, -0.12],
            },
        },
        "result": {
            "summary": "Robot base positioned at counter.",
            "outcome": "succeeded",
            "state_changes": [],
            "transition_reasoning": "Base translated 0.82 m cleanly.",
            "memory_update": {
                "memory_status": "confirmed",
                "text": "Base positioned in front of counter.",
            },
            "action_end_frame": 40,
            "confirmed_frame": 40,
            "evidence": [
                {
                    "frame": 40,
                    "camera": "observation.images.robot0_agentview_left",
                    "image": img_p.name,
                }
            ],
        },
    }
    rc_jsonl = tmp_path / "rc_cot.jsonl"
    rc_jsonl.write_text(json.dumps(rc_row) + "\n", encoding="utf-8")
    out_rev = tmp_path / "rev_rc"
    out_rev.mkdir()
    (out_rev / "images").mkdir()
    rec_meta: dict[str, Any] = {}
    qs = review.real_packet(
        rc_row,
        lambda paths: review.image_set(out_rev, rc_jsonl, paths),
        rec_meta,
    )
    assert "describe" in qs and "posthoc" in qs
    assert "mobile_base" not in qs["describe"]["messages"][1]["content"]
    assert "mobile_base" in qs["posthoc"]["messages"][1]["content"]

    # DROID spoiler leak in task MUST be rejected!
    droid_leak_row = copy.deepcopy(rc_row)
    droid_leak_row["source"] = {
        "dataset_id": "droid_failure",
        "episode_id": 2231,
        "group": "droid:abc",
    }
    droid_leak_row["task"] = "nvidia/Cosmos3-DROID/failure/pick_cup"
    with pytest.raises(ValueError, match="DROID outcome path label leaked"):
        review.real_packet(
            droid_leak_row,
            lambda paths: review.image_set(out_rev, rc_jsonl, paths),
            {},
        )

    # 3. Dual-Channel Blind Reviewer: rejects reused generator thread_id & future frame in state_channel!
    cf_0 = CameraFrame(
        camera="cam", image_base64=base64.b64encode(_jpeg_bytes()).decode()
    )
    act_k = ("fineart:133", 133, 0)
    cand_a = {act_k: _sample_valid_record()}
    cand_b = {act_k: _sample_valid_record()}
    ev_map = {
        act_k: {
            "task": "Pick holder",
            "start_frame": 100,
            "action_end_frame": 160,
            "confirmed_frame": 160,
            "stratum": "unflagged_control",
            "pre_frames": [cf_0],
            "pre_tags": ["[frame=100] <image>"],
            "pre_frame_indices": [100],
            "action_frames": [cf_0, cf_0],
            "action_tags": ["[frame=100] <image>", "[frame=160] <image>"],
            "action_frame_indices": [100, 160],
        }
    }

    class _BlindStub:
        n = 0

        def invoke(self, request: InvokeRequest) -> InvokeResult:
            self.n += 1
            is_state = request.schema_name == "blind_review_state_channel_v1"
            fld = "none"
            data = {
                "A": {
                    "grade": "OK",
                    "field": fld,
                    "evidence": "Supported by frame evidence.",
                },
                "B": {
                    "grade": "P1" if not is_state else "OK",
                    "field": "action" if not is_state else "none",
                    "evidence": "Checked.",
                },
            }
            return InvokeResult(
                text=json.dumps(data),
                data=data,
                request_id=f"blind_thread_{self.n}",
                usage=TokenUsage(input_tokens=80, output_tokens=20, total_tokens=100),
            )

    blind_rep = review.run_dual_channel_blind_review(
        {"separate": cand_a, "composite": cand_b},
        ev_map,
        _BlindStub(),
        used_generator_session_ids={"gen_thread_1"},
    )
    assert blind_rep["n_actions"] == 1
    assert blind_rep["total_calls"] == 2

    # Session reuse MUST fail!
    with pytest.raises(ValueError, match="Blind reviewer session reused"):
        review.run_dual_channel_blind_review(
            {"separate": cand_a, "composite": cand_b},
            ev_map,
            _BlindStub(),
            used_generator_session_ids={"blind_thread_1"},
        )

    def blind(stub, sessions, **override):
        return review.run_dual_channel_blind_review(
            {"a": cand_a, "b": cand_b},
            {act_k: {**ev_map[act_k], **override}},
            stub,
            used_generator_session_ids=sessions,
            server_max_calls=1,
        )

    with pytest.raises(ValueError, match="Missing generator"):
        blind(_BlindStub(), set())
    with pytest.raises(ValueError, match="reused"):
        blind(_BlindStub(), {"blind_thread_1:other_turn"})
    for change in (
        {"pre_frame_indices": [101]},
        {"pre_tags": ["frame=160"]},
        {"pre_tags": []},
        {"action_frame_indices": [100, 161]},
        {"pre_kinematics": {"grip_end": [0, 1]}},
        {
            "span_kinematics": {
                "trajectory_knots": {
                    "left": {
                        "active": True,
                        "legs": [
                            {"from_frame": 100, "to_frame": 161, "grip_trend": "open"}
                        ],
                    }
                }
            }
        },
    ):
        stub = _BlindStub()
        with pytest.raises(ValueError):
            blind(stub, {"gen"}, **change)
        assert stub.n == 0

    class _Server(_BlindStub):
        mode = "single_call"
        backend = "codex_app_server"
        closed = 0

        def close(self):
            self.closed += 1

        def invoke(self, request):
            return replace(super().invoke(request), request_id=f"shared:{self.n}")

    server = _Server()
    with pytest.raises(ValueError, match="reused"):
        blind(server, {"gen"})
    assert server.closed == 1
    for cand in (cand_a, cand_b):
        cand[act_k]["source"]["dataset_id"] = "droid_failure"
    cand_b[act_k]["state_before"]["objects"][0]["state"] = "DROID/failure/cup"
    with pytest.raises(ValueError, match="DROID"):
        blind(_BlindStub(), {"gen"})


def test_wave0_freeze_benchmark_edge_stationary_trim_and_inflight_budget(
    tmp_path: Path,
) -> None:
    fa_cfg = _base_fineart_cfg()
    timing_cfg = motion.load_config_mapping(motion.DEFAULT_CONFIG)["timing"]

    # 1. Edge stationary trim (`[1, 150)` dead-still opening peeled off `[1, 240)` -> `[150, 240)`) + internal cut snap!
    n = 241
    ts = np.arange(n, dtype=np.float64) / 30.0
    pos = np.zeros((n, 2, 3), dtype=np.float64)
    pos[150:, 1, 0] = np.linspace(0.0, 180.0, n - 150)
    grip = np.tile([38.0, 38.0], (n, 1))
    # Sharp gripper close onset right at frame 195 (LLM cut coarsely at 191)
    grip[195:215, 1] = np.linspace(38.0, 10.0, 20)
    grip[215:, 1] = 10.0
    fake_kin = {
        "excursion_pos": pos,
        "grip": grip,
        "base_pos": np.zeros((n, 3), dtype=np.float64),
        "arm_speed": np.linalg.norm(np.diff(pos, axis=0), axis=-1) * 30.0 / 1000.0,
    }
    snapped = planning.snap_planned_internal_cuts(
        [191],
        lo=1,
        hi=240,
        kin=fake_kin,
        fps=30.0,
        source_cfg=fa_cfg,
        min_steps=9,
    )
    assert abs(snapped[0] - 195) <= 2

    trimmed_spans, merged_other, notes = planning.trim_edge_stationary_from_spans(
        [
            (1, snapped[0], "global_semantic_plan"),
            (snapped[0], 240, "global_semantic_plan"),
        ],
        [
            {
                "start_frame": 0,
                "end_frame": 1,
                "duration_s": 0.0333,
                "kind": "unobservable_opening",
            }
        ],
        kin=fake_kin,
        timestamps=ts,
        fps=30.0,
        source_cfg=fa_cfg,
        timing_cfg=timing_cfg,
    )
    assert notes and notes[0]["trimmed_start"] == 1 and notes[0]["trimmed_end"] >= 149
    assert trimmed_spans[0][0] == notes[0]["trimmed_end"]
    # Verify 100% gap-free [0, 240] coverage
    all_iv = sorted(
        [(s, e) for s, e, _ in trimmed_spans]
        + [(r["start_frame"], r["end_frame"]) for r in merged_other]
    )
    assert all_iv[0][0] == 0 and all_iv[-1][1] == 240
    for (_, a_e), (b_s, _) in itertools.pairwise(all_iv):
        assert a_e == b_s

    # 2. Concurrent in-flight reservation blocks second concurrent call before overshooting `max_weighted_credits`!
    tracker = TokenBudgetTracker(None, max_weighted_credits=150.0)
    req = InvokeRequest(
        messages=[{"role": "user", "content": "x" * 1600}],  # floor = 100
        frames=(),
    )
    r1 = tracker.reserve_before_call(req)
    with pytest.raises(BudgetExceededError, match="remaining_weighted_credits"):
        tracker.reserve_before_call(req)
    tracker.release_in_flight(*r1)

    # 3. `freeze_paired_benchmark` round-trip check
    plan_src = tmp_path / "plan_src"
    cot_src = tmp_path / "cot_src"
    plan_src.mkdir()
    cot_src.mkdir()
    ep_row = {
        "source": "fineart",
        "episode_id": 133,
        "group": "fineart:133",
        "length": 201,
        "other_ranges": [],
    }
    seg_row = {
        "source": "fineart",
        "episode_id": 133,
        "group": "fineart:133",
        "action_index": 0,
        "start_frame": 0,
        "action_end_frame": 200,
        "confirmed_frame": 200,
        "settle_check_until_frame": 200,
        "phase": "physical_interaction",
        "risk_tier": "high",
    }
    frm_row = {
        "source": "fineart",
        "episode_id": 133,
        "group": "fineart:133",
        "action_index": 0,
        "frame": 0,
        "end_frame": 200,
        "confirmed_frame": 200,
        "settle_check_until_frame": 200,
    }
    act_row = _sample_valid_record()
    act_row["source"] = {
        "dataset_id": "FineART",
        "episode_id": 133,
        "group": "fineart:133",
    }
    act_row["action_index"] = 0
    act_row["state_before"]["frame"] = 0
    act_row["state_before"]["evidence"][0]["frame"] = 0
    act_row["action"]["start_frame"] = 0
    act_row["result"]["action_end_frame"] = 200
    act_row["result"]["confirmed_frame"] = 200
    act_row["result"]["evidence"][0]["frame"] = 200
    (plan_src / "episodes.jsonl").write_text(json.dumps(ep_row) + "\n")
    (plan_src / "segments.jsonl").write_text(json.dumps(seg_row) + "\n")
    (plan_src / "frames.jsonl").write_text(json.dumps(frm_row) + "\n")
    (cot_src / "cot_actions.jsonl").write_text(json.dumps(act_row) + "\n")
    manifest = freeze_paired_benchmark(plan_src, cot_src, tmp_path / "frozen_out")
    assert manifest["full_action_count"] == 1


def test_concurrent_weighted_budget_shared_by_workers_and_unmetered_stop():
    request = InvokeRequest(messages=[{"role": "user", "content": "bounded"}])
    entered, release = threading.Event(), threading.Event()

    class Bounded:
        calls = 0

        def usage_upper_bound(self, request):
            return 100, 20

        def invoke(self, request):
            self.calls += 1
            entered.set()
            assert release.wait(5)
            return InvokeResult(
                text="done",
                usage=TokenUsage(
                    input_tokens=100, cached_input_tokens=40, output_tokens=20
                ),
            )

    backend = Bounded()
    parent = TokenBudgetTracker(None, max_weighted_credits=250)
    children = [TokenBudgetTracker(None, parent=parent) for _ in range(2)]
    worker_a, worker_b = [_BudgetedInvokerProxy(backend, child) for child in children]
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(worker_a.invoke, request)
        try:
            assert entered.wait(5)
            assert parent.in_flight_weighted_credits == 200
            with pytest.raises(BudgetExceededError, match="remaining_weighted"):
                worker_b.invoke(request)
        finally:
            release.set()
        result.result()
    assert backend.calls == 1
    assert parent.in_flight_weighted_credits == parent.in_flight_tokens == 0
    assert parent.live_weighted_credits == children[0].live_weighted_credits == 162
    assert compute_weighted_credits(TokenUsage(total_tokens=300)) == 1500
    assert parent.budget_mode == "hard_weighted_upper_bound"
    missing = TokenBudgetTracker(None, max_weighted_credits=1000, require_exact_usage_bound=True)
    with pytest.raises(BudgetExceededError, match="missing_enforceable"):
        _BudgetedInvokerProxy(object(), TokenBudgetTracker(None, parent=missing)).invoke(request)
    assert missing.stopped and missing.calls == 0

    class Unmetered(Bounded):
        def invoke(self, request):
            return InvokeResult(text="no usage")

    unmetered = TokenBudgetTracker(None, max_weighted_credits=1000)
    with pytest.raises(BudgetExceededError):
        _BudgetedInvokerProxy(Unmetered(), unmetered).invoke(request)
    assert unmetered.stopped and unmetered.unmetered_calls == 1
    assert unmetered.in_flight_weighted_credits == 0

    class OverBound(Bounded):
        def invoke(self, request):
            # Even after a deep cache discount, 120 - 99 = 21 output tokens exceed 20.
            return InvokeResult(text="over", usage=TokenUsage(input_tokens=99, cached_input_tokens=99, total_tokens=120))

    violation = TokenBudgetTracker(None, max_weighted_credits=1000)
    with pytest.raises(BudgetExceededError, match="bound_violation"):
        _BudgetedInvokerProxy(OverBound(), violation).invoke(request)
    assert violation.stopped and violation.live_weighted_credits == 109.95
    assert violation.in_flight_weighted_credits == 0


def test_history_pins_distinct_holds_and_unresolved_objects_until_release():
    history = [
        {"object_id": "cup", "held_by": "left", "text": "Carried above table"},
        {"text": "right gripper holds blue_ball"},
        {"object_id": "jar", "unresolved": True, "text": "crooked lid"},
        {"text": "pink_holder slipped"},
        {"text": "approach"},
        {"text": "pause"},
        {"text": "align"},
        {"text": "rise"},
    ]

    def window():
        return _compress_prior_memory_window(
            history, policy="sliding_k_plus_active", window_k=3
        )

    assert window() == history[:4] + history[-3:]
    history.append({"object_id": "cup", "text": "released on the table"})
    assert window() == history[1:4] + history[-3:]
    assert _compress_prior_memory_window(history) == history
    with pytest.raises(ValueError):
        _compress_prior_memory_window(
            history, policy="sliding_k_plus_active", window_k=0
        )


def test_l1_zero_images_rotation_and_repair_revalidation():
    assert ksc.extract_1d_zigzag_pivots([0, 5, 10, 8, 1], 4) == [0, 2, 4]
    with pytest.raises(ValueError):
        ksc.extract_1d_zigzag_pivots([0, np.nan, 1], 1)
    item = {"action_index": 2, "arm": "left", "samples": [[100, 1], [160, 2]]}
    check = {
        "action_index": 2,
        "arm": "left",
        "decision": "keep",
        "frames": [100, 160],
        "evidence": "No reversal.",
    }

    class Server:
        backend = "codex_app_server"
        mode = "single_call"
        closed = 0

        def __init__(self):
            self.reply = {"checks": [check]}

        def close(self):
            self.closed += 1

        def invoke(self, request):
            assert bool(request.frames) == ("edits" in self.reply)
            return InvokeResult(
                text=json.dumps(self.reply),
                data=self.reply,
                usage=TokenUsage(input_tokens=50, output_tokens=10),
            )

    server = Server()
    for _ in range(3):
        assert (
            ksc.run_compact_kinematic_self_check([item], server, server_max_calls=2)[
                "disposition"
            ]
            == "keep"
        )
    assert server.closed == 1
    for patch in (
        {"action_index": 3},
        {"frames": [160, 160]},
        {"evidence": "confirmed at frame 161"},
    ):
        assert (
            ksc.validate_compact_self_check_reply(
                [item], {"checks": [{**check, **patch}]}
            )
            == "invalid"
        )
    record = _sample_valid_record(action_desc="Lower the left gripper.")
    cf = CameraFrame(
        camera="cam", image_base64=base64.b64encode(_jpeg_bytes()).decode()
    )
    measured = {
        "grip_start": [12.8, 38.5],
        "z_delta_mm": [30, 0],
        "z_max_drop_mm": [0, 0],
        "z_max_rise_mm": [30, 0],
        "dominant_arm": "left",
    }

    def repair(text, frame=160, index=1):
        server.reply = {"edits": [{"slot_index": index, "replacement": text}]}
        return ksc.run_bounded_multimodal_slot_repair(
            record,
            [{"code": "z_direction_conflict"}],
            [cf],
            [f"[frame={frame}] <image>"],
            server,
            server_max_calls=2,
            measured_kinematics=measured,
            embodiment_cfg=_base_fineart_cfg(),
        )

    corrected = repair("Raise the left gripper.")["patched_record"]
    assert corrected["action"]["description"] == "Raise the left gripper."
    assert record["action"]["description"] == "Lower the left gripper."
    assert record["action"]["effectors"] == corrected["action"]["effectors"]
    with pytest.raises(ValueError, match="deterministic"):
        repair("Lower the left arm steadily.")
    with pytest.raises(ValueError, match="measured"):
        repair("Raise the left gripper by 99 mm.")
    with pytest.raises(ValueError, match="identifiers"):
        repair("blue_holder moved above the platform", index=4)
    with pytest.raises(ValueError, match="future"):
        repair("Raise the left gripper.", frame=161)


@pytest.mark.parametrize("source", ["robocasa_atomic", "robocasa_composite"])
def test_mobile_base_quaternion_wrap_and_pure_turn_is_motion(source):
    angles = np.deg2rad(np.linspace(175, 185, 31))
    states = np.zeros((31, 16))
    states[:, 5], states[:, 6] = np.sin(angles / 2), np.cos(angles / 2)
    states[16:, 3:7] *= -1
    states[:, 13] = 1.0
    times = np.arange(31) / 30.0
    kin = motion.extract_embodiment_kinematics(source, states, times, fps=30.0)
    assert kin["base_yaw_rad"][-1] - kin["base_yaw_rad"][0] == pytest.approx(
        np.deg2rad(10)
    )
    assert not motion.span_is_stationary(
        kin,
        0,
        30,
        stat_arm_exc=0.005,
        stat_base_exc=0.008,
        stat_rot_exc=0.15,
        stat_grip_exc=0.02,
    )
    states[7, 3:7] = 0
    with pytest.raises(ValueError, match="quaternion"):
        motion.extract_embodiment_kinematics(source, states, times, fps=30.0)


@pytest.mark.parametrize(
    "label",
    ["DROID_failure/abc", "/success/ep1", "failure/ep2231", r"DROID\success\test"],
)
def test_droid_spoiler_denied_in_nested_measurements(label):
    with pytest.raises(ValueError, match="DROID outcome"):
        motion.guard_droid_prompt("droid_failure", {"measurements": [label]})
    motion.guard_droid_prompt("droid_success", "Check whether a placement succeeded.")


def test_real_grip_extrema_distinguish_reversal_from_monotonic_open():
    rec = _sample_valid_record(
        action_desc="The left gripper opens its jaws then slightly closes them."
    )
    kin = {
        "grip_delta": [11.0, 0.0],
        "grip_min": [12.8, 38.5],
        "grip_max": [26.5, 38.5],
        "grip_start": [12.8, 38.5],
        "grip_end": [23.8, 38.5],
        "gripper_event_delta": 2.0,
    }

    def conflicts():
        return [
            i
            for i in collect_cot_issues(
                rec, embodiment_cfg=_base_fineart_cfg(), measured_kinematics=kin
            )
            if i.code == "jaw_direction_conflict"
        ]

    assert not conflicts()
    kin["grip_max"][0] = 23.8
    assert conflicts()


def test_untrusted_history_and_conflicting_provenance_fail_closed():
    from wmllm.dataset.cot.synthesis import compile_episode_cot

    rec = _sample_valid_record()
    rec["provenance"] = {
        "strategy": "2A",
        "forward_safe_pre_state": True,
        "pre_state_mode": "blind_pre_state",
    }
    exported = compile_episode_cot([rec])[0]
    assert exported["provenance"]["forward_safe_pre_state"] is False
    assert exported["provenance"]["pre_state_mode"] == "posthoc_2A"
    rec["_has_frozen_prior"] = True
    rec["state_before"]["prior_memory"] = [
        {"text": "later", "confirmed_frame": 101, "memory_status": "confirmed"}
    ]
    with pytest.raises(ValueError, match="Unsafe frozen history"):
        compile_episode_cot([rec])


def test_unverified_video_pts_cannot_self_certify_future_frame(monkeypatch, tmp_path):
    import wmllm.real2sim
    from wmllm.dataset.cot import bridge

    monkeypatch.setattr(wmllm.real2sim, "dataset_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(
        bridge,
        "episode_videos",
        lambda root, ep: (
            30.0,
            {"cam": {"length": 60, "video": "cam.mp4", "from_timestamp": 2.0}},
        ),
    )
    (tmp_path / "cam.mp4").touch()
    monkeypatch.setattr(bridge, "_decode_pts_jpeg", lambda *args: b"frame")
    item = {
        "_dataset_id": "fineart",
        "_episode_id": 133,
        "frame": 30,
        "camera": "cam",
        "video": "cam.mp4",
        "pts_s": 3.0,
        "target_pts_s": 3.0,
    }
    assert review._decode_video_locator_jpeg(item) == b"frame"
    for patch in (
        {"pts_s": 3.5, "target_pts_s": 3.5},
        {"frame": 60},
        {"video": "future.mp4"},
        {"camera": "wrong"},
    ):
        with pytest.raises(ValueError):
            review._decode_video_locator_jpeg({**item, **patch})


def test_z_reversal_below_five_requires_specific_fine_adjustment_evidence():
    cfg = _base_fineart_cfg()
    kin = {
        "dominant_arm": "left",
        "z_delta_mm": [97, 0],
        "z_max_rise_mm": [100, 0],
        "z_max_drop_mm": [3, 0],
        "trajectory_knots": {
            "left": {"legs": [{"dxyz_mm": [0, 0, -3]}, {"dxyz_mm": [0, 0, 100]}]}
        },
    }

    def flags(text):
        rec = _sample_valid_record(action_desc=text)
        return [
            i
            for i in collect_cot_issues(
                rec, embodiment_cfg=cfg, measured_kinematics=kin
            )
            if i.code == "z_direction_conflict"
        ]

    assert flags("The left arm lowers then rises.")
    assert not flags("The left arm adjusts slightly downward, then rises.")
    kin.pop("trajectory_knots")
    assert flags("The left arm adjusts slightly downward, then rises.")


def test_lance_preflight_without_yaml_or_live_transport(monkeypatch, tmp_path):
    from wmllm.dataset.cot import pipeline

    recipe = {"steps": [{"id": "index", "op": "motion", "sources": ["hy_umi"]}]}
    original = pipeline.importlib.import_module

    def unavailable(name, *args, **kwargs):
        if name == "lance":
            raise ModuleNotFoundError("lance")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(pipeline.importlib, "import_module", unavailable)
    with pytest.raises(RuntimeError, match="sample-inspect-py311"):
        list(pipeline._plan(recipe, tmp_path, False, preflight=True))
    assert not list(tmp_path.iterdir())
