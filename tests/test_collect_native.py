"""Online decisions, post-action evidence and private model text must stay separate."""

import base64
import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from wmllm.dataset.cot import collect


def frame(step):
    return {
        "step": step,
        "time": step / 1000,
        "images": {"wrist": base64.b64encode(f"image-{step}".encode()).decode()},
        "views": {"wrist": "腕部"},
        "grip": {"left": 25},
    }


def session():
    return {
        "selection": {
            "model": "codex:example",
            "scene": "rig/seed",
            "instruction": "手上移",
        },
        "events": [],
    }


def test_decision_uses_original_frame_and_preserves_rejection(tmp_path):
    data = session()
    recorder = collect.Recorder(SimpleNamespace(generate=lambda _: iter(["done"])))
    emit = recorder.emit
    first = frame(0)
    emit(
        "frame",
        **first,
        actual={"left": [0]},
        opening_mm=35,
        gripper_measurement="single_finger",
    )
    for turn, step in enumerate([0, 12], 1):
        emit("turn", number=turn)
        url = "data:image/jpeg;base64," + first["images"]["wrist"]
        request = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "当时的输入"},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ]
        assert list(recorder.generate(request)) == ["done"]
        emit(
            "text",
            text=("复核 上次被拒\n" if step else "")
            + "观察 初始\n依据 有空隙\n预期 上移",
        )
        emit("action", name="[{...}]")
        if step:
            emit("frame", **frame(5))
        emit("frame", **frame(step))
        emit(
            "feedback",
            ticks=step,
            step=step,
            actual={"left": [step]},
            error=None if step else "拒绝",
        )
        if not step:
            emit("hint", text="换一条路径")
    emit("frame", **frame(13))
    emit("review")
    data["events"] = recorder.events
    a, b = collect.turns(data, tmp_path)
    assert not a["executed"] and a["mode"] == "autonomous" and not a["guidance"]
    assert b["executed"] and b["mode"] == "hinted"
    assert a["decision"]["basis"] == "有空隙"
    assert "previous_check" not in a["decision"]
    assert b["decision"]["previous_check"] == "上次被拒"
    assert b["before"] == a["after"]
    assert b["model_input"]["images"] == list(b["before"]["images"].values())
    assert b["model_input"]["step"] == 0
    assert b["after"]["step"] == 12 and b["terminal"]["step"] == 13
    assert b["opening_mm"] == 35 and b["expected_views"] == ["wrist"]


@pytest.mark.parametrize(
    "schedule, error, ticks, action, switch",
    [
        (True, None, 1, "[]", True),
        (False, "rejected", 0, "[]", True),
        (False, "interrupted", 1, "[]", True),
        (False, None, 1, "[]", False),
        (False, "unreachable", 0, "check []", False),
    ],
)
def test_handoff_retains_two_actual_requests(
    tmp_path, monkeypatch, schedule, error, ticks, action, switch
):
    import sys

    from wmllm.workflow.native import episode

    task = SimpleNamespace(instruction="move", env_name="test", metadata=None)
    monkeypatch.setattr(episode, "scenes", lambda _: {"scene": task})
    seen = []

    def provider(args):
        assert switch or args.model == "local:Qwen4"

        def generate(messages):
            seen.append((args.model, messages[0]["content"][0]["text"]))
            return iter(["ok"])

        return SimpleNamespace(generate=generate, effort=args.effort)

    def run(task, goal, model, emit, checkpoint, **kwargs):
        emit("frame", **frame(0), actual={})
        for turn in [1, 2]:
            emit("turn", number=turn)
            img = frame(turn - 1)["images"]["wrist"]
            blocks = [
                {"type": "text", "text": f"请求 {turn}"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + img},
                },
            ]
            list(model.generate([{"role": "user", "content": blocks}]))
            emit("text", text="观察 当前\n预期 抬升")
            emit("action", name=action if turn == 1 else "[]")
            emit("frame", **frame(turn))
            emit(
                "feedback",
                ticks=ticks if turn == 1 else 1,
                step=turn,
                actual={},
                error=error if turn == 1 else "last turn",
                warning="possible contact",
            )
        emit("review")
        list(
            model.generate(
                [{"role": "user", "content": [{"type": "text", "text": "评判"}]}]
            )
        )
        emit("result", source="仿真检查", label="成功", reason="裁判的说明")

    monkeypatch.setattr(collect, "provider", provider)
    monkeypatch.setattr(episode, "run", run)
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_native",
            "--scene",
            "scene",
            "--model",
            "local:Qwen4",
            "--actor",
            "student",
            "--teacher",
            "codex:gpt",
            "--teacher-effort",
            "medium",
            *(["--handoff-after", "1"] if schedule else ["--handoff-on-error"]),
            "--rounds",
            "2",
            "--out",
            str(out),
        ],
    )
    collect.main()
    a, b = map(json.loads, (out / "online.jsonl").read_text().splitlines())
    if not switch:
        assert all(name == "local:Qwen4" for name, _ in seen)
        assert b["actor"] == "student" and b["mode"] == "autonomous"
        return
    assert seen == [
        ("local:Qwen4", "请求 1"),
        ("codex:gpt", "请求 2"),
        ("codex:gpt", "评判"),
    ]
    assert a["episode_id"] == b["episode_id"] and a["after"] == b["before"]
    assert a["actor"] == "student" and a["mode"] == "autonomous"
    assert (
        b["actor"] == "teacher" and b["mode"] == "takeover" and b["effort"] == "medium"
    )
    for r, (name, prompt) in zip([a, b], seen[:2]):
        assert r["model"] == name and r.get("handoff_after") == (
            1 if schedule else None
        )
        assert r["model_input"]["messages"][0]["content"] == prompt + "\n<image>"
        assert r["model_input"]["images"] == list(r["before"]["images"].values())
        assert r["result"] == {"source": "仿真检查", "label": "成功"}
        assert "评判" not in str(r) and "裁判的说明" not in str(r)


def test_actor_defaults_and_private_text(tmp_path):
    assert collect.actor_for("local:Qwen4", "teacher") == "teacher"
    for model in ("old:Qwen4", "local:custom", "api:custom", "codex:gpt", "agy:gemini"):
        assert collect.actor_for(model) == "operator"
    data = session()
    data["events"] = [
        dict(kind="frame", **frame(0)),
        {"kind": "turn"},
        {"kind": "text", "text": "<analysis>\n观察 不公开\n预期 不能保留\n</analysis>"},
        {"kind": "action", "name": "stop"},
        {"kind": "feedback", "step": 0, "ticks": 0, "actual": {}},
    ]
    with pytest.raises(ValueError, match="non-public"):
        collect.turns(data, tmp_path)


@pytest.mark.parametrize(
    "selection", [{"programming": True}, {"model": "script"}, {"execution": "duplex"}]
)
def test_no_imitation_from_other_protocols(tmp_path, selection):
    data = session()
    data["selection"].update(selection)
    with pytest.raises(ValueError):
        collect.turns(data, tmp_path)


def test_read_replay_without_executing_scripts(tmp_path):
    path = tmp_path / "replay.html"
    path.write_text(
        '<script id="record" type="application/json">{"data":{"events":[]}}</script>'
        "<script>throw Error()</script>"
    )
    assert collect.replay(path) == {"events": []}


def test_only_bound_questions_reach_model(tmp_path, monkeypatch):
    import io

    from PIL import Image

    from wmllm.dataset.cot.review import digest

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, "JPEG")
    raw = buffer.getvalue()
    (tmp_path / "images").mkdir()
    img = tmp_path / "images" / f"{sha256(raw).hexdigest()}.jpg"
    img.write_bytes(raw)
    body = {
        "images": ["images/" + img.name],
        "messages": [
            {"role": "system", "content": "仅看当前"},
            {"role": "user", "content": "<image>动作"},
        ],
    }
    q = dict(input_id=digest(body), **body)
    request = collect.question_messages(q, tmp_path)
    assert sum(x["type"] == "image_url" for x in request[0]["content"]) == 1
    path = tmp_path / "posthoc.jsonl"
    path.write_text(json.dumps(q) + "\n")
    model = SimpleNamespace(generate=lambda _: iter(["<think>private</think>公开回答"]))
    monkeypatch.setattr(collect, "provider", lambda _: model)
    collect.annotate(
        SimpleNamespace(model="local:id", questions=path, out=tmp_path, limit=1)
    )
    answer = json.loads((tmp_path / "posthoc_drafts.jsonl").read_text())
    assert answer["answer"] == "公开回答" and not (tmp_path / "answers.jsonl").exists()
    with pytest.raises(ValueError):
        collect.question_messages(dict(q, input_id="wrong"), tmp_path)
    img.write_bytes(b"future")
    with pytest.raises(ValueError):
        collect.question_messages(q, tmp_path)


@pytest.mark.parametrize("mismatch", ["before", "after", "receipt", None])
def test_correcting_a_saved_failure_checks_evidence_before_new_requests(mismatch):
    from wmllm.dataset.cot.correction import Continuation

    calls = []

    def generate(messages):
        calls.append(messages)
        yield "new decision"

    model = collect.Recorder(SimpleNamespace(generate=generate))
    original = {
        "before": 0,
        "after": 1,
        "opening_mm": 44,
        "gripper_measurement": "total_opening",
        "decision": {"observation": "start", "expectation": "move", "action": "[]"},
        "feedback": {"ticks": 1, "error": "blocked"},
        "executed": True,
    }

    def capture(frame, actual):
        return frame["state"]

    replay = Continuation([original], "execution_error", model, capture)

    def attempt():
        replay.emit(
            "frame",
            actual={},
            state=10 if mismatch == "before" else 0,
            opening_mm=44,
            gripper_measurement="total_opening",
        )
        replay.emit("turn", number=1)
        assert "动作 []" in next(replay.generate([]))
        replay.emit("action", name="[]")
        replay.emit("frame", step=1, state=7 if mismatch == "after" else 1)
        replay.emit(
            "feedback",
            actual={},
            ticks=1,
            error=None if mismatch == "receipt" else "blocked",
        )

    if mismatch:
        with pytest.raises(RuntimeError, match="停止纠偏"):
            attempt()
        assert not calls and not replay.ready
        return
    original["before"] = {"images": {"front": "x"}}
    replay.capture = lambda frame, actual: (
        original["before"] if frame["state"] == 0 else 1
    )
    attempt()
    assert not calls and not model.events
    notes = replay.emit("turn", number=2)
    assert replay.ready and notes[0]["kind"] == "correction"
    assert list(
        replay.generate(
            [{"role": "user", "content": [{"type": "text", "text": "now"}]}]
        )
    ) == ["new decision"]
    assert len(calls) == 1 and replay.prior == ["x"]
