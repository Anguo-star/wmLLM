"""Online decisions, post-action evidence and private model text must stay separate."""

import base64
import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from tools.data import collect_native as collect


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
        emit("text", text="观察 初始\n预期 上移")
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
    assert b["before"] == a["after"]
    assert b["model_input"]["images"] == list(b["before"]["images"].values())
    assert b["model_input"]["step"] == 0
    assert b["after"]["step"] == 12 and b["terminal"]["step"] == 13
    assert b["opening_mm"] == 35 and b["expected_views"] == ["wrist"]


def test_scheduled_handoff_retains_two_actual_requests(tmp_path, monkeypatch):
    import sys

    from examples.real2sim.console import episode

    task = SimpleNamespace(instruction="move", env_name="test", metadata=None)
    monkeypatch.setattr(episode, "scenes", lambda _: {"scene": task})
    seen = []

    def provider(args):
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
            emit("action", name="[]")
            emit("frame", **frame(turn))
            emit("feedback", ticks=1, step=turn, actual={}, error=None)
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
            "--handoff-after",
            "1",
            "--rounds",
            "2",
            "--out",
            str(out),
        ],
    )
    collect.main()
    a, b = map(json.loads, (out / "online.jsonl").read_text().splitlines())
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
        assert r["model"] == name and r["handoff_after"] == 1
        assert r["model_input"]["messages"][0]["content"] == prompt + "\n<image>"
        assert r["model_input"]["images"] == list(r["before"]["images"].values())
        assert r["result"] == {"source": "仿真检查", "label": "成功"}
        assert "评判" not in str(r) and "裁判的说明" not in str(r)


def test_actor_defaults_and_private_text(tmp_path):
    assert collect.actor_for("local:Qwen4", "teacher") == "teacher"
    for model in ("old:Qwen4", "local:custom", "api:custom"):
        assert collect.actor_for(model) == "student"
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

    from tools.data.prepare_native_review import digest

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
