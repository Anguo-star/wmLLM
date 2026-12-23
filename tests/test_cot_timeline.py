import json
import subprocess
import sys

import pytest
from PIL import Image

from wmllm.dataset.cot import timeline
from wmllm.dataset.cot.review import digest


def write(folder, name, *rows):
    path = folder / (name + ".jsonl")
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def pack(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for name in ("before", "after", "changed"):
        Image.new("RGB", (8, 6)).save(root / f"{name}.png")
    prediction = {
        "scene_id": "parent",
        "fork_group_id": "fork",
        "branch_id": "F",
        "task": "move",
        "candidate_skills": [{"kind": "lift", "failure_code": "privileged"}],
        "images_before": ["before.png"],
        "images_after": ["after.png"],
        "transition": {"failure_code": "drop"},
        "after_state": {"held": False},
        "physical_facts": {"stage_goal_met": False},
        "endpoint": "https://model.example",
    }
    write(root, "world_state_records", prediction)
    segments = []
    for name, role, parent in (
        ("A", "nominal", None),
        ("F", "failure", None),
        ("B", "continue", "F"),
        ("R", "recovery", "F"),
        ("C", "recovered_continue", "R"),
    ):
        segment = {
            "parent_episode_id": "parent",
            "comparison_id": "group",
            "branch_id": name,
            "branch_role": role,
            "parent_branch_id": parent,
            "verification_level": "physical",
            "start_state_hash": "1" * 64,
            "end_state_hash": "1" * 64,
        }
        if name == "R":
            segment.update(recovery_from_hash="1" * 64, recovery_budget=3, budget_used=2)
        if name in "ABC":
            segment["continuation_success"] = name != "B"
        segments.append(segment)
    write(root, "fork_segments", *segments)
    q = {"images": ["before.png"], "messages": [{"role": "user", "content": "move"}]}
    record = {
        "aliases": ["scene:parent"],
        "path": "/private/data",
        "row_sha256": digest(prediction),
        "inputs": {"predict": digest(q), "posthoc": "post"},
        "proposals": [
            {
                "verdict": "approved",
                "kind": "predict",
                "answer": a,
                "evidence": "private note",
                "reviewer": "Joe",
            }
            for a in ("one", "two")
        ],
    }
    write(root, "review", record)
    write(root, "sft_chat", dict(q, messages=[*q["messages"], {"role": "assistant", "content": "two"}]))
    write(
        root,
        "evidence",
        {"row_sha256": digest(prediction), "input_id": "post", "status": "flagged", "reasons": ["failure"]},
    )
    before = {"images": {"main": "before.png"}, "step": 0, "grip": {"left": 5}}
    after = {"images": {"main": "after.png"}, "step": 1}
    row = {
        "episode_id": "traj",
        "task": "trial",
        "parent_episode_id": "parent",
        "turn": 1,
        "before": before,
        "after": after,
        "action": "grip -2",
    }
    write(root, "trajectory", row)
    online = dict(
        row,
        episode_id="online",
        decision={"action": "try"},
        executed=True,
        feedback={"error": "prior error", "task_success": True, "api_key": "sensitive"},
    )
    write(
        root,
        "online",
        online,
        dict(
            online,
            turn=2,
            before=after,
            after=before,
            model_input={"images": ["before.png", "after.png"]},
            feedback={"error": "new"},
        ),
    )
    write(root, "episodes", {"episode_id": "online", "parent_episode_id": "parent", "category": "teacher"})
    (root / "blind_gate.json").write_text(json.dumps({"status": "warn", "token": "sensitive"}))
    return root


def test_combined_graph_and_rotation(pack):
    data = timeline.list_episodes(pack)
    assert data["blind_gate"] == {"status": "warn"}
    assert len(data["episodes"]) == 1
    page = timeline.get_timeline(pack, "parent", limit=1)
    assert page["next_cursor"] == "1"
    assert page["verification_level"] == "physical"
    branches = {b["branch_id"]: b for b in page["branches"]}
    assert branches["R"]["parent_branch_id"] == branches["B"]["parent_branch_id"] == "F"
    assert branches["C"]["parent_branch_id"] == "R"
    recovery = timeline.get_turn(pack, "parent", "R", 1)
    assert recovery["audit_evidence"]["budget_used"] == 2
    assert recovery["audit_evidence"]["recovery_from_hash"] == "1" * 64
    f = timeline.get_turn(pack, "parent", "F", 1)
    assert f["audit_evidence"]["evidence"]["status"] == "flagged"
    assert f["audit_evidence"]["physical_facts"]["stage_goal_met"] is False
    targets = f["supervision_target"]["proposals"]
    assert [p["approved"] for p in targets] == [True, True]
    assert [p["exported"] for p in targets] == [False, True]
    assert [p["status"] for p in targets] == ["approved", "exported"]
    assert "private note" not in str(targets)
    combined = json.dumps(timeline.get_timeline(pack, "parent"))
    for text in ("https://", "/private", "sensitive", "base64"):
        assert text not in combined


def test_visible_firewall_and_future_invariance(pack):
    f = timeline.get_turn(pack, "parent", "F", 1)
    for text in ("privileged", "failure_code", "after.png", "drop", "private note", "after_state"):
        assert text not in str(f["model_visible"])
    prediction = json.loads((pack / "world_state_records.jsonl").read_text())
    prediction.update(
        images_after=["changed.png"], transition={"failure_code": "changed"}, after_state={"held": True}
    )
    write(pack, "world_state_records", prediction)
    review = json.loads((pack / "review.jsonl").read_text())
    review["proposals"][0]["evidence"] = "changed"
    review["row_sha256"] = digest(prediction)
    write(pack, "review", review)
    new = timeline.get_turn(pack, "parent", "F", 1)
    assert new["audit_evidence"] != f["audit_evidence"]
    assert new["model_visible"] == f["model_visible"] and new["input_id"] == f["input_id"]
    posthoc = timeline.get_turn(pack, "parent", "traj", 1)
    assert posthoc["model_visible"]["images_after"] == ["after.png"]
    online = timeline.get_turn(pack, "parent", "online", 2)
    assert online["model_visible"]["previous"] == {"error": "prior error", "action": "try"}
    assert online["model_visible"]["history_images"] == ["before.png"]
    assert "new" not in str(online["model_visible"])
    assert online["audit_evidence"]["episode"]["category"] == "teacher"


def test_native_replayed_prefix_and_recovery_are_shown_once(pack):
    row = json.loads((pack / "trajectory.jsonl").read_text())
    rows = [
        dict(row, parent_episode_id="A", episode_id=ep, turn=i, change={"turn": 2})
        for ep, count in (("A", 3), ("trial", 3), ("repair", 4))
        for i in range(1, count + 1)
    ]
    write(pack, "trajectory", *rows)
    write(
        pack,
        "fork_segments",
        *[
            {"branch_id": name, "branch_role": role, "parent_episode_id": "A", "budget_used": 1}
            for name, role in (
                ("A", "nominal"),
                ("trial:F", "failure"),
                ("trial:B", "continue"),
                ("repair:R", "recovery"),
                ("repair:C", "recovered_continue"),
            )
        ],
    )
    lanes = [t["lane"] for t in timeline.get_timeline(pack, "A")["turns"]]
    assert lanes == ["prefix", "A", "A", "F", "B", "R", "C"]


def test_frame_security_and_no_eager_decode(pack):
    outside = pack.parent / "secret.png"
    outside.write_bytes((pack / "before.png").read_bytes())
    (pack / "link.png").symlink_to(outside)
    for value in ("../secret.png", str(outside), "link.png", "review.jsonl", "foo\\bar.png", "C:/secret.png"):
        with pytest.raises(ValueError):
            timeline.get_frame(pack, value)
    (pack / "before.png").write_bytes(b"bad image")
    assert timeline.get_timeline(pack, "parent")["turns"]
    with pytest.raises(OSError):
        timeline.get_frame(pack, "before.png")


def test_cli_exports_one_offline_page(pack):
    output = pack.parent / "audit.html"
    tool = [sys.executable, "tools/data/inspect_episode.py", "--source", str(pack)]
    listing = json.loads(subprocess.check_output([*tool, "--list", "--json"]))
    assert listing == timeline.list_episodes(pack)
    args = [*tool, "--parent", "parent"]
    turn = json.loads(subprocess.check_output([*args, "--branch", "F", "--turn", "1", "--json"]))
    assert turn == timeline.get_turn(pack, "parent", "F", 1)
    subprocess.run([*args, "--html", str(output)], check=True)
    page = output.read_text()
    assert "data:image/png;base64," in page and "仅供审核的未来证据" in page
    assert "<script" not in page and "https://" not in page and str(pack) not in page


def test_repeated_branch_names_are_scoped_to_comparison(pack):
    segments = [json.loads(line) for line in (pack / "fork_segments.jsonl").read_text().splitlines()]
    write(pack, "fork_segments", *segments, *[dict(s, comparison_id="next") for s in segments])
    r = timeline.get_turn(pack, "parent", "next:R", 1)
    assert r["parent_branch_id"] == "next:F"
    assert r["audit_evidence"]["continuations"] == {"A": True, "B": False, "C": True}
