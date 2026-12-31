"""Uncertain wording is visible in the scan but does not require a model edit."""

import json
from dataclasses import replace

import pytest
from test_cot_episode_m1_m2 import draft, packet, plan, response, views
from test_cot_episode_m3_m4 import Model, with_z

from wmllm.dataset.cot.annotate.repair import revise_episode
from wmllm.dataset.cot.annotate.units import plan_units
from wmllm.dataset.cot.core.contracts import thaw
from wmllm.dataset.cot.episode import EpisodeBatch
from wmllm.dataset.cot.validation.episode_rules import (
    collect_episode_issues,
    scan_episode,
    scan_idle_ranges,
)


def _validate(p, g, d, changes=()):
    units, _ = plan_units(p, g)
    model = Model()
    result, scan = revise_episode(
        p,
        g,
        units,
        d,
        lambda t: views(p, t),
        model,
        "model",
        events=(),
        visual_changes=changes,
        tiered=True,
        compact=False,
        model_self_check=False,
    )
    assert thaw(result) == thaw(d)
    assert not model.requests and not scan["errors"]
    assert scan["validation_version"] == 2
    assert all(item["severity"] == "warning" for item in scan["findings"])
    return {item["rule"]: item for item in scan["findings"]}


@pytest.mark.parametrize(
    "motion",
    [
        "Rises slightly before descending.",
        "Moves down with a small initial rise.",
    ],
)
def test_small_initial_rise(motion):
    p, g, d = with_z()
    rows = thaw(p.trajectory)
    for row, z in zip(rows, (22, 23.936, 17, 8, 3), strict=True):
        row["state"]["arm"]["position_mm"][2] = z
    p = replace(p, trajectory=rows)
    d["actions"][0]["motion"]["arm"] = motion
    note = _validate(p, g, d)["kinematic_z_direction"]
    assert note["reverse_mm"] == pytest.approx(1.936)


def test_sink_noun_and_actual_descents():
    p, g, d = with_z(reverse=0)
    motion = d["actions"][0]["motion"]
    motion["arm"] = "Move left and upward toward the sink."
    assert not _validate(p, g, d)
    assert collect_episode_issues(p, g, d, validation_version=1)["errors"]
    for text in (
        "The hand sinks.",
        "The fingers begin to sink.",
        "Descends toward the sink.",
        "Rises slightly then descends sharply.",
        "Lowers the object into the kitchen sink.",
    ):
        motion["arm"] = text
        with pytest.raises(ValueError, match="kinematic_z_direction"):
            scan_episode(p, g, d)
    motion["arm"] = "Moves upward without descending."
    assert "kinematic_z_direction" in _validate(p, g, d)


def test_near_threshold_reversal_and_separate_strong_claim():
    p, g, d = with_z(27.921, 4.943)
    motion = d["actions"][0]["motion"]
    motion["arm"] = (
        "Lift vertically, then shift right, slightly back and down before settling."
    )
    assert _validate(p, g, d)["kinematic_z_direction"]["reverse_mm"] == pytest.approx(
        4.943
    )
    motion["arm"] += " Then descend sharply."
    with pytest.raises(ValueError, match="kinematic_z_direction"):
        scan_episode(p, g, d)


def test_object_wording_keeps_state_ownership_and_no_repair():
    p = packet()
    g = plan((0, 4), (6, 10), idles=[(4, 6)])
    d = thaw(draft(p, g))
    d["states"]["4"]["objects"]["red_block"] = "Upright and stationary on white_table."
    d["states"]["6"]["objects"]["red_block"] = "Upright and resting on white_table."
    note = _validate(p, g, d)["idle_gap"]
    assert note["path"] == 'states["6"].objects.red_block' and note["frame"] == 6
    with pytest.raises(ValueError, match="idle gap"):
        scan_episode(p, g, d, validation_version=1)
    d["states"]["6"]["objects"]["red_block"] = "Now lying on the table."
    with pytest.raises(ValueError, match="idle gap"):
        scan_episode(p, g, d)


def test_table_alias_does_not_imply_a_transfer():
    p = packet()
    g = plan((0, 10))
    g["inventory"].append(
        {
            "id": "wood_table",
            "role": "support",
            "appearance": "Wooden table",
            "first_visible_frame": 0,
        }
    )
    d = thaw(draft(p, g))
    d["states"]["0"]["objects"]["red_block"] = "Standing on the wood_table."
    d["states"]["9"]["objects"]["red_block"] = "Upright on the left of the tabletop."
    assert _validate(p, g, d)["support_regression"]["frame"] == 9
    with pytest.raises(ValueError, match="regression"):
        scan_episode(p, g, d, validation_version=1)


def test_weak_change_and_unconfirmed_roll():
    p = packet()
    g = plan((0, 4), (6, 10), idles=[(4, 6)])
    d = draft(p, g)
    changes = [{"start": 4, "end": 5, "changed": True}]
    assert "unconfirmed_idle_change" in _validate(p, g, d, changes)
    with pytest.raises(ValueError, match="passive"):
        scan_episode(p, g, d, visual_changes=changes, validation_version=1)
    g["other_ranges"][0]["reason"] = "The block might have shifted slightly."
    assert "unconfirmed_idle_change" in _validate(p, g, d)
    g["other_ranges"][0]["reason"] = "The block rolls away."
    with pytest.raises(ValueError, match="passive"):
        scan_idle_ranges(p, g)
    g["spans"][0]["confirm"] = 5
    assert not scan_idle_ranges(p, g)


def test_transient_idle_excursion_vs_sustained_motion():
    p = packet()
    g = plan((3, 10), idles=[(0, 3)])
    rows = thaw(p.trajectory)
    arm = [row["state"]["arm"] for row in rows]
    arm[1]["position_mm"][0] = 14
    arm[2]["position_mm"][0] = 0
    transient = replace(p, trajectory=rows)
    assert "minor_idle_motion" in _validate(transient, g, draft(transient, g))
    for peak, end in [(14, 14), (45, 0)]:
        arm[1]["position_mm"][0], arm[2]["position_mm"][0] = peak, end
        with pytest.raises(ValueError, match="Active arm"):
            scan_idle_ranges(replace(p, trajectory=rows), g)
    arm[1]["position_mm"][0] = 0
    arm[2]["relative_opening"] += 0.061
    with pytest.raises(ValueError, match="Active arm"):
        scan_idle_ranges(replace(p, trajectory=rows), g)


def test_warning_only_seal_replays_without_an_editor(tmp_path):
    p, g, _ = with_z()

    def unit(q):
        data = response(q["effectors"], q["required_states"], len(q["spans"]))
        data["actions"][0]["motion"]["arm"] = "Rises with a slight dip."
        return data

    model = Model(episode_unit=unit)
    src = tmp_path / "src"
    batch = EpisodeBatch(src, model, "model", tiered_repair=True)
    bundle = batch.run(p, lambda t: views(p, t), plan=g)
    scan = json.loads((bundle.directory / "scan.json").read_bytes())
    assert scan["validation_version"] == 2 and scan["findings"]
    assert [r.schema_name for r in model.requests] == ["episode_unit"]
    replay = EpisodeBatch(
        tmp_path / "replay",
        Model(),
        "model",
        tiered_repair=True,
        resume_from=src,
        replay_only=True,
    )
    assert replay.run(p, lambda t: views(p, t), plan=g).digest == bundle.digest
    assert replay.tracker.live_calls == 0
    with pytest.raises(ValueError, match="Unknown episode validation version"):
        scan_episode(p, g, draft(p, g), validation_version=3)
