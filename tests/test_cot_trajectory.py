"""Action-only windows feed the existing retrospective review flow, offline."""

import json
from hashlib import sha256

import pytest
from PIL import Image

from wmllm.dataset.cot import collect, pipeline, posthoc, trajectory


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "recording"
    frames = folder / "frames"
    frames.mkdir(parents=True)
    for i, name in enumerate(("a.jpg", "b.png", "c.jpeg", "d.png")):
        Image.new("RGB", (5, 4), (i * 50, 0, 0)).save(frames / name)
    return folder / "trajectory.jsonl"


def window(**fields):
    row = {
        "environment": "real",
        "task": "抬起杯子",
        "action": [0.2, 0, -0.1],
        "before": {
            "step": 4,
            "images": {"wrist": "frames/b.png", "front": "frames/a.jpg"},
        },
        "after": {
            "step": 7,
            "images": {"front": "frames/c.jpeg", "wrist": "frames/d.png"},
        },
    }
    return dict(row, **fields)


def prepare(source, out, *records, **fields):
    source.write_text("".join(json.dumps(row) + "\n" for row in records))
    pipeline.run(
        {
            "steps": [
                dict(id="pack", op="prepare", trajectory=[source], **fields),
                {
                    "id": "check",
                    "op": "preview",
                    "questions": "@pack/posthoc.jsonl",
                    "selection": "flagged",
                },
            ]
        },
        out,
    )
    return out / "pack"


def rows(pack, name):
    return [
        json.loads(line) for line in (pack / f"{name}.jsonl").read_text().splitlines()
    ]


def test_stream_writer_publishes_only_complete_recordings(source, tmp_path):
    folder = tmp_path / "input" / "run"
    final = folder / "trajectory.jsonl"
    jpeg = (source.parent / "frames/a.jpg").read_bytes()
    png = (source.parent / "frames/b.png").read_bytes()
    start = {"step": 0, "images": {"front": jpeg}}
    mid = {"step": 3, "images": {"front": png}}
    first = window(before=start, after=mid)

    def capture():
        yield first
        assert not final.exists() and len(list((folder / "images").iterdir())) == 2
        yield window(before=mid, after=dict(start, step=6), action="release")
        assert not final.exists()

    assert trajectory.write_trajectory(folder, capture()) == final
    assert first["before"]["images"]["front"] == jpeg
    assert {p.name for p in (folder / "images").iterdir()} == {
        sha256(jpeg).hexdigest() + ".jpg",
        sha256(png).hexdigest() + ".png",
    }
    a, b = rows(folder, "trajectory")
    assert a["after"] == b["before"]
    assert "executed" not in a and "feedback" not in a and "decision" not in a
    pipeline.run(
        {"steps": [{"id": "pack", "op": "prepare", "trajectory": final}]},
        tmp_path / "out",
    )
    assert len(rows(tmp_path / "out/pack", "posthoc")) == 2
    with pytest.raises(FileExistsError):
        trajectory.write_trajectory(folder, [first])
    assert rows(folder, "trajectory") == [a, b]


def test_incomplete_writer_cannot_publish_or_read_image_paths(source, tmp_path):
    jpeg = (source.parent / "frames/a.jpg").read_bytes()
    start = {"step": 0, "images": {"front": jpeg}}
    first = window(before=start, after=dict(start, step=3))

    def interrupted():
        yield first
        raise RuntimeError("camera disconnected")

    with pytest.raises(RuntimeError, match="disconnected"):
        trajectory.write_trajectory(tmp_path / "aborted", interrupted())
    assert not (tmp_path / "aborted/trajectory.jsonl").exists()
    bad = [
        dict(first, environment="unknown"),
        dict(first, executed=False),
        dict(first, task="<think>secret"),
        dict(first, action=[]),
    ]
    for data in (str(source.parent / "frames/a.jpg"), b"not an image"):
        bad.append(dict(first, before=dict(start, images={"front": data})))
    for index, row in enumerate(bad):
        folder = tmp_path / f"bad{index}"
        with pytest.raises(ValueError, match="第 2 行"):
            trajectory.write_trajectory(folder, [first, row])
        assert not (folder / "trajectory.jsonl").exists()
    with pytest.raises(ValueError):
        trajectory.write_trajectory(tmp_path / "empty", [])
    assert not (tmp_path / "empty/trajectory.jsonl").exists()


def test_offline_windows_need_no_model_or_robot(source, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("import must not invoke a model or execute an action")

    monkeypatch.setattr(collect, "provider", forbidden)
    monkeypatch.setattr(collect, "execute_actions", forbidden)
    sim = window(
        environment="sim",
        episode_id="episode",
        layout_id="layout",
        turn=1,
        action='[{"left":[1,null,null,null,null,null,10]}]',
        executed=True,
        feedback={"ticks": 3, "error": None, "diagnosis": "REVIEW_ONLY"},
    )
    sim["before"].update(grip={"left": 10}, actual={"note": "REVIEW_ONLY"}, time=0.4)
    sim["after"].update(time=0.7)
    pack = prepare(source, tmp_path / "run", window(), sim)
    real_question, sim_question = rows(pack, "posthoc")
    real, simulated = rows(pack, "review")
    assert [real["environment"], simulated["environment"]] == ["real", "sim"]
    assert simulated["actual_before"] == sim["before"]["actual"]
    assert simulated["feedback"] == sim["feedback"]
    assert all(
        r["mode"] == "action_only" and not r["proposals"] for r in (real, simulated)
    )
    assert all(
        not rows(pack, task)
        for task in (
            "decide",
            "describe",
            "predict",
            "episodes",
            "sft_chat",
            "sft_posthoc",
        )
    )
    state = json.loads(real_question["messages"][1]["content"].splitlines()[-1])
    assert state == {
        "task": "抬起杯子",
        "environment": "real",
        "recorded_action": [0.2, 0, -0.1],
        "start_step": 4,
        "end_step": 7,
        "before_count": 2,
        "views": ["front", "wrist"],
    }
    assert "REVIEW_ONLY" not in str(sim_question)
    assert [p.read_bytes() for p in map(pack.joinpath, real_question["images"])] == [
        (source.parent / "frames" / name).read_bytes()
        for name in ("a.jpg", "b.png", "c.jpeg", "d.png")
    ]
    messages = str(collect.question_messages(real_question, pack))
    assert (
        messages.count("image/jpeg;base64") == messages.count("image/png;base64") == 2
    )
    evidence = rows(pack, "evidence")
    assert all(
        e["source"] == "trajectory"
        and e["status"] == "review"
        and e["reasons"] == ["language_gap"]
        for e in evidence
    )
    assert (
        "executed" not in evidence[0]["facts"] and "ticks" not in evidence[0]["facts"]
    )
    assert (
        evidence[1]["facts"]["ticks"] == 3 and evidence[1]["facts"]["executed"] is True
    )
    assert {q["input_id"] for q in (real_question, sim_question)} == {
        r["input_id"] for r in rows(pack.parent / "check", "candidates")
    }


def test_only_gaps_and_errors_are_flagged(source, tmp_path):
    known = window(
        retrospective="REVIEW_ONLY", action={"joint_delta": [0, -1], "unit": "deg"}
    )
    duplicate = dict(known, retrospective="<think>PRIVATE</think>")
    failed = dict(known, feedback={"ticks": 3, "error": "blocked"})
    rejected = dict(
        known,
        after=known["before"],
        executed=False,
        feedback={"ticks": 0, "error": "rejected"},
    )
    pack = prepare(source, tmp_path / "run", known, duplicate, failed, rejected)
    existing, missing, error, idle = rows(pack, "evidence")
    assert (
        existing["status"] == "covered"
        and existing["source_annotation"]["has_retrospective"]
    )
    assert existing["input_id"] == missing["input_id"] and missing["reasons"] == [
        "language_gap"
    ]
    assert error["reasons"] == ["execution_error"] and idle["status"] == "nonmotion"
    assert posthoc.choose(pack / "posthoc.jsonl", selection="flagged")[0] == {
        missing["input_id"],
        error["input_id"],
    }
    assert rows(pack, "review")[0]["retrospective"] == "REVIEW_ONLY"
    assert "PRIVATE" not in str(rows(pack, "review"))
    assert "REVIEW_ONLY" not in str(rows(pack, "posthoc") + rows(pack, "evidence"))


def test_same_relative_filenames_do_not_merge_different_recordings(source, tmp_path):
    from shutil import copytree

    source.write_text(json.dumps(window()))
    other = copytree(source.parent, tmp_path / "other")
    Image.new("RGB", (5, 4), "blue").save(other / "frames/d.png")
    pipeline.run(
        {
            "steps": [
                {
                    "id": "pack",
                    "op": "prepare",
                    "trajectory": [source, source, other / source.name],
                },
            ]
        },
        tmp_path / "run",
    )
    pack = tmp_path / "run/pack"
    assert len(rows(pack, "posthoc")) == len(rows(pack, "review")) == 2
    summary = json.loads((pack / "summary.json").read_text())
    assert (
        summary["selected"]["trajectory"] == 2
        and summary["duplicate_rows"]["trajectory"] == 1
    )


def test_only_independently_approved_posthoc_can_train(source, tmp_path):
    row = window(episode_id="A", layout_id="layout")
    splits = tmp_path / "split.json"
    splits.write_text(json.dumps({"train": ["trajectory:real:A"]}))
    preview = prepare(source, tmp_path / "first", row, splits=splits)
    answer = tmp_path / "draft.jsonl"
    answer.write_text(
        json.dumps(
            {
                "input_id": rows(preview, "posthoc")[0]["input_id"],
                "author": "writer",
                "answer": "杯子已离开桌面",
            }
        )
    )
    draft = prepare(source, tmp_path / "second", row, splits=splits, posthoc=answer)
    assert not rows(draft, "sft_posthoc")
    (proposal,) = rows(draft, "review")[0]["proposals"]
    review = tmp_path / "review.jsonl"
    review.write_text(
        json.dumps(
            {
                "proposal_id": proposal["proposal_id"],
                "reviewer": "checker",
                "verdict": "approved",
                "evidence": "visible",
            }
        )
    )
    accepted = prepare(
        source, tmp_path / "third", row, splits=splits, posthoc=answer, reviews=review
    )
    assert not rows(accepted, "sft_chat") and len(rows(accepted, "sft_posthoc")) == 1
    held = tmp_path / "held.jsonl"
    held.write_text(json.dumps(dict(row, episode_id="B")))
    reserved = prepare(source, tmp_path / "fourth", row, splits=splits, holdout=held)
    assert not rows(reserved, "posthoc") and not rows(reserved, "evidence")


@pytest.mark.parametrize(
    "fields",
    [
        {"environment": "unknown"},
        {"task": ""},
        {"action": []},
        {"action": None},
        {"action": {"op": "hold", "retrospective": "hidden"}},
        {"action": ["<think>private"]},
        {"before": {"step": 1}},
        {"after": {"step": 8, "images": {"front": "frames/a.jpg"}}},
        {"expected_views": ["front"]},
        {"turn": True},
        {"feedback": {"ticks": 1}},
        {"feedback": {"ticks": 3.0}},
        {"executed": 1},
        {"executed": False},
        {"action": "check []"},
        {"after": dict(window()["after"], step=4)},
        {"before": dict(window()["before"], step=True)},
        {"before": dict(window()["before"], step=8)},
        {
            "before": dict(window()["before"], time=2),
            "after": dict(window()["after"], time=1),
        },
    ],
)
def test_incomplete_or_inconsistent_import_stops_batch(source, tmp_path, fields):
    out = tmp_path / "run"
    with pytest.raises(ValueError):
        prepare(source, out, window(**fields))
    assert not (out / "pack/summary.json").exists() and not (out / "check").exists()


@pytest.mark.parametrize(
    "path",
    [
        "absolute",
        "../outside.jpg",
        "link.jpg",
        "linked/outside.jpg",
        "missing.jpg",
        "invalid.jpg",
        "wrong.png",
        r"..\outside.jpg",
    ],
)
def test_image_paths_must_stay_in_recording(source, tmp_path, path):
    outside = tmp_path / "outside.jpg"
    outside.write_bytes((source.parent / "frames/a.jpg").read_bytes())
    (source.parent / "link.jpg").symlink_to(outside)
    (source.parent / "linked").symlink_to(tmp_path, target_is_directory=True)
    (source.parent / "wrong.png").write_bytes(outside.read_bytes())
    (source.parent / "invalid.jpg").write_bytes(b"corrupt")
    row = window()
    row["before"]["images"]["front"] = str(outside) if path == "absolute" else path
    with pytest.raises(ValueError, match="第 1 行"):
        prepare(source, tmp_path / "run", row)
    assert not list((tmp_path / "run/pack/images").iterdir())
