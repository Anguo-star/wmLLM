"""Offline pilot regression tests. No dataset, models or account required."""

import errno
import json
from pathlib import Path

import pytest
from test_cot_episode_m1_m2 import packet, plan, views
from test_cot_episode_m3_m4 import Model

from wmllm.dataset.cot.annotate import repair
from wmllm.dataset.cot.episode import EpisodeBatch, verify_seal
from wmllm.dataset.cot.ingest.readers import load_episode_source


@pytest.mark.parametrize("setting", [None, False, True])
def test_self_check_is_opt_in(setting, tmp_path, monkeypatch):
    scan = repair.collect_episode_issues

    def with_finding(*args, **kwargs):
        report = scan(*args, **kwargs)
        report["findings"].append(
            {"action_index": 0, "rule": "test", "path": "actions[0]"}
        )
        return report

    monkeypatch.setattr(repair, "collect_episode_issues", with_finding)
    p, model = packet(), Model()
    opts = {} if setting is None else {"model_self_check": setting}
    batch = EpisodeBatch(tmp_path, model, "model", **opts)
    bundle = batch.run(p, lambda f: views(p, f), plan=plan((0, p.n)))
    assert json.loads((tmp_path / "batch.json").read_bytes())[
        "model_self_check"
    ] is bool(setting)
    assert json.loads((bundle.directory / "scan.json").read_bytes())["findings"]
    assert len(model.calls("episode_self_check")) == int(bool(setting))
    assert not model.calls("episode_compact_self_check")


def test_failed_plan_feedback_is_pinned_for_offline_replay(tmp_path):
    p = packet()
    model = Model(
        episode_plan=lambda q: dict(
            plan((0, q["hi"])), seam={"frame": 0, "aliases": [], "continuation": False}
        )
    )
    src = tmp_path / "replan"
    batch = EpisodeBatch(src, model, "model", planning_feedback="Invalid confirmation")
    bundle = batch.run(p, lambda f: views(p, f))
    assert (
        model.calls("episode_plan")[0]["previous_plan_validation_error"]
        == "Invalid confirmation"
    )
    offline = Model()
    replay = EpisodeBatch(
        tmp_path / "check", offline, "model", resume_from=src, replay_only=True
    )
    assert replay.run(p, lambda f: views(p, f)).digest == bundle.digest
    assert not offline.requests


def test_directory_rename_denied(tmp_path, monkeypatch):
    original = Path.rename
    placed = []

    def files_only(src, dest):
        if src.is_dir():
            raise PermissionError(errno.EPERM, "directory rename unavailable")
        if "sealed" in dest.parts:
            placed.append(dest.name)
        return original(src, dest)

    monkeypatch.setattr(Path, "rename", files_only)
    p = packet()
    batch = EpisodeBatch(tmp_path, Model(), "model")
    bundle = batch.run(p, lambda f: views(p, f), plan=plan((0, p.n)))
    assert placed[-1] == "COMPLETE"
    assert verify_seal(bundle.directory) == bundle


def test_umi_prefix_respects_native_time_and_only_skips_invalid_samples():
    good = [0, 0, 0, 0, 0, 0, 1, 50] * 2
    bad = [0] * 16
    row = {
        "episode_id": 19,
        "source": "hy_umi",
        "fps": 10,
        "length": 3,
        "states": [bad, good, good],
        "timestamps": [0, 0.1, 0.2],
        "action": [[1], [2], [3]],
        "events": [{"frame": 0, "kind": "skip"}, {"frame": 1, "kind": "keep"}],
    }
    with pytest.raises(ValueError, match="invalid_hy"):
        load_episode_source(row)
    row["other_ranges"] = [
        {"kind": "invalid_or_unknown_trimmed", "start_frame": 0, "end_frame": 1}
    ]
    p = load_episode_source(row)
    assert p.n == 2 and p.locator["native_frame_offset"] == 1
    assert p.trajectory[0]["timestamp"] == 0.1
    assert tuple(p.trajectory[0]["action"]) == (2,)
    assert (
        len(p.events) == 1
        and p.events[0]["kind"] == "keep"
        and p.events[0]["frame"] == 0
    )
    assert load_episode_source(dict(row, states=[good] * 3)).n == 3
    with pytest.raises(ValueError, match="invalid_hy"):
        load_episode_source(dict(row, states=[bad, bad, good]))
