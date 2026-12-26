"""V5 wire format, raw supervision boundaries and real multi-turn Qwen rendering."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import pytest

from wmllm.dataset.spar_v5 import SparV5Source, encoded_v5_dialogue, read_record, v5_sample
from wmllm.eval.benchmarks.fast_delta_policy import FAST_DELTA_CHAT_KWARGS, FastDeltaPolicy
from wmllm.protocols.eef_delta.fast import (
    CONTROL_ACTION_REPLY, CONTROL_SUBTASK_REPLY, FUTURE_ACTION_REPLY, IDM_REPLY, parse_fast_delta_reply,
    subtask_update,
)
from wmllm.protocols.robot_profile import robot_profiles

PREFIX = "<think>\n\n</think>\n\n"
ORIGINAL = "End your response with one json block containing the next action."
FUTURE = "Plan the next 4 actions."
IDM = "Output the exact incremental action JSON that moved the robot from BEFORE to AFTER."
GROUNDING = "Output JSON with keys current_point_2d, target_point_2d, and action."
OBSERVE = "\n\nThe current camera frames follow. "
CAMERAS = {"ext1": "left", "ext2": "right", "wrist": "gripper"}


def _dense(z):
    return {"arm": {"x": 0, "y": 0, "z": z, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}


def _dialogue(kind="subtask_multiturn", thoughts=None):
    header = "Robot with +z pointing upward. 0 closed, 8 open\nCameras:\n"
    header += "\n".join(f"- {key}: {value}" for key, value in CAMERAS.items())
    if kind != "idm":
        header += "\n\n## TASK\nLift."
    messages = [{"role": "system", "content": header}]
    images = []
    for i in range(3 if kind.endswith("multiturn") else 1):
        names = list(CAMERAS)
        action = _dense(2 - i)
        if kind.endswith("multiturn"):
            instruction = OBSERVE + ORIGINAL
        elif kind == "idm":
            instruction = IDM
            names = [phase + ":" + name for phase in ("before", "after") for name in names]
        elif kind == "grounding_2d3d":
            instruction = GROUNDING
            names = ["ext1"]
            action = {"current_point_2d": [0, 1], "target_point_2d": [2, 0], "action": action}
        else:
            instruction = FUTURE
            action = [action, _dense(0), _dense(-1), _dense(0)]
        user = json.dumps(_dense(i)) + instruction + "".join(f"[{name}]<image>" for name in names)
        thought = thoughts[i] if thoughts else "Action plan: hold position."
        text = f"<think>\n{thought}\n</think>\n\n```json\n{json.dumps(action)}\n```"
        messages.extend([{"role": "user", "content": user},
                         {"role": "assistant", "content": text, "supervised_from": 8, "supervise_end": True}])
        images.extend(names)
    return {"source": "droid", "embodiment": "oxe_droid", "task_type": kind,
            "messages": messages, "images": images}


@pytest.mark.parametrize("kind", ["subtask_multiturn", "rot_multiturn", "idm", "multistep_waypoints", "grounding_2d3d"])
def test_v5_wire(kind):
    doc = _dialogue(kind)
    original = deepcopy(doc)
    messages, images = v5_sample(doc)
    assert doc == original and images == doc["images"]
    assert "Reply with compact JSON only, with no thinking block or markdown fences." in messages[0]["content"]
    expected = ['{"action":{"arm":{"z":2}}}']
    if kind.endswith("multiturn"):
        expected += ['{"action":{"arm":{"z":1}}}', '{"action":{}}']
        for message in messages[1::2]:
            assert ORIGINAL not in message["content"]
            assert OBSERVE + CONTROL_ACTION_REPLY in message["content"]
    elif kind == "multistep_waypoints":
        assert messages[1]["content"] == original["messages"][1]["content"].replace(FUTURE, FUTURE_ACTION_REPLY)
        expected = ['{"actions":[{"arm":{"z":2}},{},{"arm":{"z":-1}},{}]}']
    elif kind == "idm":
        assert messages[1]["content"] == original["messages"][1]["content"].replace(IDM, IDM_REPLY)
    else:
        assert messages[1] == original["messages"][1]
        assert "- ext2:" not in messages[0]["content"]
        expected = ['{"current_point_2d":[0,1],"target_point_2d":[2,0],"action":{"arm":{"z":2}}}']
    assert messages[2::2] == [{"role": "assistant", "content": text} for text in expected]


@pytest.mark.parametrize("kind,original", [
    ("subtask_multiturn", ORIGINAL), ("rot_multiturn", ORIGINAL), ("multistep_waypoints", FUTURE),
    ("idm", IDM), ("grounding_2d3d", GROUNDING),
])
@pytest.mark.parametrize("copies", [0, 2])
def test_v5_requires_exactly_one_instruction(kind, original, copies):
    doc = _dialogue(kind)
    user = doc["messages"][-2]
    user["content"] = user["content"].replace(original, original * copies)
    with pytest.raises(ValueError, match="instruction"):
        v5_sample(doc)


PLAN = "Action plan: move arm (+z 2.0cm)."
LIFT = "Subtask: Lift.. " + PLAN


@pytest.mark.parametrize("kind", ["subtask_multiturn", "rot_multiturn"])
def test_v5_control_stage_updates(kind):
    doc = _dialogue(kind, ["Scene. Subtask:  Reach\n the  杯子.. " + PLAN, PLAN, LIFT])
    messages, _ = v5_sample(doc)
    assert all(OBSERVE + CONTROL_SUBTASK_REPLY in m["content"] for m in messages[1::2])
    assert [m["content"] for m in messages[2::2]] == [
        '{"subtask":"Reach the 杯子","action":{"arm":{"z":2}}}',
        '{"subtask":"Reach the 杯子","action":{"arm":{"z":1}}}',
        '{"subtask":"Lift","action":{}}',
    ]


def test_v5_atomic_task_is_a_valid_stage():
    messages, _ = v5_sample(_dialogue(thoughts=[LIFT, PLAN, PLAN]))
    assert messages[0]["content"].endswith("## TASK\nLift.")
    assert all(json.loads(m["content"])["subtask"] == "Lift" for m in messages[2::2])


@pytest.mark.parametrize("thoughts", [
    ["", LIFT, PLAN], [PLAN, LIFT, PLAN], [LIFT, "", LIFT], [LIFT, PLAN, "unknown"],
    [LIFT, "Subtask: done. " + PLAN, PLAN], [LIFT, PLAN, LIFT + LIFT],
    [LIFT, PLAN, "Subtask: Missing plan."], [LIFT, PLAN, PLAN + " Subtask: Late."],
])
def test_v5_unreliable_stage_falls_back_for_entire_dialogue(thoughts):
    messages, _ = v5_sample(_dialogue(thoughts=thoughts))
    assert all(OBSERVE + CONTROL_ACTION_REPLY in m["content"] for m in messages[1::2])
    assert [m["content"] for m in messages[2::2]] == [
        '{"action":{"arm":{"z":2}}}', '{"action":{"arm":{"z":1}}}', '{"action":{}}',
    ]


@pytest.mark.parametrize("label", ["", "...", "DoNe..", "x" * 241, "a\x00", "<bad", "bad>", "`bad`",
                                   "Subtask: again", "Action plan: again"])
def test_v5_invalid_stage(label):
    assert subtask_update(f"<think>Subtask: {label} {PLAN}</think>") == ""


def test_v5_stage_wrapper_and_continuation():
    assert subtask_update(LIFT) == subtask_update("<think>" + LIFT) == ""
    assert subtask_update(f"<think>{PLAN}</think>") is None
    assert subtask_update("<think>Subtask: " + "x" * 240 + ". " + PLAN + "</think>") == "x" * 240


def test_v5_parse_modes_and_auxiliary_views():
    arms = robot_profiles()["oxe_droid"]["arms"]
    hold = '{"subtask":"Lift","action":{}}'
    assert parse_fast_delta_reply(PREFIX + hold, arms=arms) == _dense(0)
    assert parse_fast_delta_reply('{"action":{}}', arms=arms, require_subtask=False) == _dense(0)
    assert parse_fast_delta_reply('{"action":{}}', arms=arms, view="idm") == _dense(0)
    with pytest.raises(ValueError):
        parse_fast_delta_reply(hold, arms=arms, require_subtask=False)
    for kind, view in [("idm", "idm"), ("multistep_waypoints", "future_action"),
                       ("grounding_2d3d", "grounding_2d3d")]:
        doc = _dialogue(kind)
        reply = v5_sample(doc)[0][-1]["content"]
        dense = json.loads(doc["messages"][-1]["content"].split("```json\n")[1].split("\n```")[0])
        assert parse_fast_delta_reply(reply, view=view, arms=arms) == dense


@pytest.mark.parametrize("view,bad", [
    ("control", '{"subtask":"Lift"}'), ("control", '{"subtask":"Lift","arm":{"x":2}}'),
    ("idm", '{"arm":{"x":2}}'), ("idm", '{"subtask":"Lift","action":{}}'),
    ("future_action", '[{},{},{},{}]'), ("future_action", '{"actions":[{},{},{}]}'),
    ("future_action", '{"actions":[{},{},{},{},{}]}'), ("future_action", '{"action":[{},{},{},{}]}'),
    ("grounding_2d3d", '{"action":{}}'),
    ("grounding_2d3d", '{"current_point_2d":[0,0],"target_point_2d":[1,1],"action":{},"extra":0}'),
])
def test_v5_rejects_wrong_schema(view, bad):
    with pytest.raises(ValueError):
        parse_fast_delta_reply(bad, arms=("arm",), view=view)


@pytest.mark.parametrize("label", [None, 1, [], "", "   ", "x" * 241, " " + "x" * 240,
                                   "a\nb", "<think>", "</think>", "```"])
def test_v5_invalid_reply_stage(label):
    with pytest.raises(ValueError):
        parse_fast_delta_reply(json.dumps({"subtask": label, "action": {}}), arms=("arm",))


@pytest.mark.parametrize("turn,key,value", [
    (0, "content", "no camera metadata"), (1, "role", "assistant"), (1, "content", "[ext1]<image>"),
    (2, "role", "user"), (2, "supervised_from", 9), (2, "supervise_end", False),
    (2, "content", PREFIX + "{}"), (2, "content", PREFIX + "```json\n{}\n```"),
])
def test_v5_reject_malformed_dialogue(turn, key, value):
    doc = _dialogue()
    doc["messages"][turn][key] = value
    with pytest.raises(ValueError):
        v5_sample(doc)


@pytest.mark.parametrize("key,value", [
    ("task_type", "unknown"), ("source", "unknown"), ("embodiment", "unknown"), ("images", ["ext1"]),
])
def test_v5_reject_mismatched_metadata(key, value):
    with pytest.raises(ValueError):
        v5_sample(dict(_dialogue(), **{key: value}))


@pytest.mark.parametrize("turn,old,new", [
    (0, "8 open", "9 open"), (0, "+z", "-z"),
    (1, "[ext1]<image>[ext2]", "[ext2]<image>[ext1]"),
    (2, '"roll": 0, ', ""), (2, '"width": 0', '"width": NaN'),
])
def test_v5_validate_measurements_cameras_and_dense_fields(turn, old, new):
    doc = _dialogue()
    message = doc["messages"][turn]
    assert old in message["content"]
    message["content"] = message["content"].replace(old, new)
    with pytest.raises(ValueError):
        v5_sample(doc)


def test_v5_strict_control_and_template_settings():
    doc = _dialogue()
    user = doc["messages"][3]
    user["content"] = user["content"].replace(ORIGINAL, "changed")
    with pytest.raises(ValueError, match="instruction"):
        v5_sample(doc)
    for thinking, prefix in ((True, True), (False, False)):
        template = SimpleNamespace(enable_thinking=thinking, add_non_thinking_prefix=prefix)
        with pytest.raises(ValueError, match="enable_thinking"):
            encoded_v5_dialogue(template, {})


@pytest.mark.parametrize("model", ["Qwen3.5-9B", "Qwen3.8-27B"])
@pytest.mark.parametrize("include_subtask", [True, False])
def test_real_qwen_train_and_serve(monkeypatch, model, include_subtask):
    pytest.importorskip("swift")
    from PIL import Image

    from tools.data.check_spar_template import load_train_template

    models = os.getenv("MODELS_DIR")
    if not models or not (folder := Path(models) / "Qwen" / model).is_dir():
        pytest.skip(f"Set MODELS_DIR to test {model}")
    monkeypatch.setenv("MODEL_DIR", str(folder))
    template = load_train_template(folder, max_length=16384, padding_free=True)
    tokenizer = template.tokenizer
    thoughts = [LIFT, PLAN, "Subtask: Release. " + PLAN] if include_subtask else None
    messages, refs = v5_sample(_dialogue(thoughts=thoughts))
    row = {"messages": messages, "images": [Image.new("RGB", (64, 64)) for _ in refs]}
    encoded = encoded_v5_dialogue(template, row)
    ids = encoded["input_ids"]
    assert len(encoded["image_grid_thw"]) == len(refs) == 9
    profile = robot_profiles()["oxe_droid"]
    policy = FastDeltaPolicy(task="Lift.", width_cm=8, cameras=CAMERAS, include_subtask=include_subtask, **{
        k: profile[k] for k in ("embodiment", "arms", "frame", "reference_point", "camera_rules")
    })
    assert policy.explicit_prefix == (model == "Qwen3.5-9B")
    images = {key: {"type": "image_url", "image_url": {"url": key}} for key in CAMERAS}
    header = tokenizer.encode("<|im_start|>assistant\n" + PREFIX, add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    # Swift expands each image placeholder to the vision encoder's merged patch count.
    sizes = [int(grid.prod()) // template.processor.image_processor.merge_size ** 2
             for grid in encoded["image_grid_thw"]]
    labels = [-100] * len(ids)
    for i, reply in enumerate(messages[2::2]):
        turns = policy.messages(_dense(i), images)
        prompt = tokenizer.apply_chat_template(turns, tokenize=True, return_dict=False,
                                               add_generation_prompt=True, **FAST_DELTA_CHAT_KWARGS)
        assert prompt[-len(header):] == header
        assert prompt.count(pad) == (i + 1) * len(CAMERAS)
        patches = iter(sizes)
        expanded = [t for token in prompt for t in ([pad] * next(patches) if token == pad else [token])]
        assert expanded == ids[:len(expanded)]
        body = tokenizer.encode(reply["content"], add_special_tokens=False) + [end]
        first = len(expanded)
        assert ids[first:first + len(body)] == body
        labels[first:first + len(body)] = body
        if i == 1:
            middle = slice(first, first + len(body))
        assert policy.parse(reply["content"]) == _dense(2 - i)
        assert policy.history[-1][1] == reply
    assert encoded["labels"] == labels
    if "loss_scale" in encoded:
        assert encoded["loss_scale"] == [float(x != -100) for x in labels]
    messages[4]["loss"] = False
    masked = encoded_v5_dialogue(template, row)
    labels[middle] = [-100] * len(labels[middle])
    assert masked["input_ids"] == ids and masked["labels"] == labels


@pytest.fixture(scope="module")
def real_source():
    data = Path(os.getenv("DATA_DIR", ""))
    root = data / "SPAR-SFT-RoboDesk/v5"
    if not (root / "index.json").is_file():
        pytest.skip("Set DATA_DIR to the restored SPAR corpus")
    source = SparV5Source(root, shards_root=data / "SPAR-CPT-RoboDesk/shards")
    return source, source.manifest()


@pytest.mark.parametrize("model", ["Qwen3.5-9B", "Qwen3.8-27B"])
def test_v5_real_swift_pack_and_launch(real_source, model, tmp_path):
    pytest.importorskip("swift")
    from tools.data.check_spar_template import check_batch, load_train_template
    from wmllm.trainer.backends.swift.packed_stream import PackedStream

    folder = Path(os.getenv("MODELS_DIR", "")) / "Qwen" / model
    if not folder.is_dir():
        pytest.skip(f"Set MODELS_DIR to test {model}")
    source, shards = real_source
    root = Path(__file__).resolve().parents[1]
    family = model.lower().replace(".", "_").replace("-", "_")
    config = root / f"configs/training/sft/spar/v5_{family}_fsdp2_bf16_spar_only.yaml"
    env = dict(os.environ, CODE_DIR=str(root), RUNTIME_DIR=str(tmp_path), CUDA_VISIBLE_DEVICES="",
               NNODES="6", NPROC_PER_NODE="8")
    result = subprocess.run([sys.executable, "wmllm/trainer/sft.py", "--dry-run", f"--TRAIN_CONFIG={config}"],
                            env=env, cwd=root, check=True, text=True, capture_output=True)
    for arg in ("--enable_thinking false", "--add_non_thinking_prefix true", "--max_length 16384",
                "--dataset spar", f"--model {folder.resolve()}"):
        assert arg in result.stdout
    template = load_train_template(folder, max_length=16384, padding_free=True)
    # Use the six restored records shown in the V5 handbook, including both control prompts.
    for shard, lines in [(shards[0], (12, 21, 50, 58, 155)), (shards[147], (81,))]:
        with open(shard["records"], "rb") as stream:
            records = list(islice(stream, max(lines)))
        for n in lines:
            doc = json.loads(records[n - 1])
            row = read_record(doc, shard["images"])
            replies = [m["content"] for m in row["messages"][2::2]]
            assert all(("subtask" in json.loads(reply)) == (n in (12, 21)) for reply in replies)
            if n == 21:
                # The last upstream plan says hold, but the recorded arm moved.
                assert "hold position." in doc["messages"][-1]["content"]
                assert json.loads(replies[-1])["action"]["right_arm"]["x"] == 0.9
            encoded = encoded_v5_dialogue(template, row)
            supervised = [t for t in encoded["labels"] if t != -100]
            assert template.tokenizer.decode(supervised) == "".join(r + "<|im_end|>" for r in replies)
    stream = PackedStream(source, shards, template)
    stream.training = True
    worker, cursor, pack = next(iter(stream))
    assert worker == "0" and json.loads(cursor)["next_microstep"] == 1
    assert len(pack) > 1 and 0 < sum(len(row["input_ids"]) for row in pack) <= 16384
    check_batch(template, pack)
