"""V5 wire format, raw supervision boundaries and real multi-turn Qwen rendering."""

import json
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from wmllm.dataset.spar_v5 import encoded_v5_dialogue, v5_sample
from wmllm.eval.benchmarks.fast_delta_policy import FAST_DELTA_CHAT_KWARGS, FastDeltaPolicy
from wmllm.protocols.robot_profile import robot_profiles

PREFIX = "<think>\n\n</think>\n\n"
ORIGINAL = "End your response with one json block containing the next action."
OBSERVE = "\n\nThe current camera frames follow. "
CAMERAS = {"ext1": "left", "ext2": "right", "wrist": "gripper"}


def _dense(z):
    return {"arm": {"x": 0, "y": 0, "z": z, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}


def _dialogue(kind="subtask_multiturn"):
    header = "Robot with +z pointing upward. 0 closed, 8 open\nCameras:\n"
    header += "\n".join(f"- {key}: {value}" for key, value in CAMERAS.items())
    if kind != "idm":
        header += "\n\n## TASK\nLift."
    messages = [{"role": "system", "content": header}]
    images = []
    for i in range(3 if kind.endswith("multiturn") else 1):
        names = list(CAMERAS)
        action = _dense(2 - i)
        instruction = "Reply in JSON."
        if kind.endswith("multiturn"):
            instruction = OBSERVE + ORIGINAL
        elif kind == "idm":
            names = [phase + ":" + name for phase in ("before", "after") for name in names]
        elif kind == "grounding_2d3d":
            names = ["ext1"]
            action = {"current_point_2d": [0, 1], "target_point_2d": [2, 0], "action": action}
        else:
            action = [action, _dense(0), _dense(-1), _dense(0)]
        user = json.dumps(_dense(i)) + instruction + "".join(f"[{name}]<image>" for name in names)
        thought = "" if i == 1 else "Action plan: hold position."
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
    expected = ['{"arm":{"z":2}}']
    if kind.endswith("multiturn"):
        expected += ['{"arm":{"z":1}}', '{}']
        for message in messages[1::2]:
            assert ORIGINAL not in message["content"]
            assert OBSERVE + "Reply with compact JSON only, containing the next action." in message["content"]
    else:
        assert messages[1] == original["messages"][1]
        if kind == "multistep_waypoints":
            expected = ['[{"arm":{"z":2}},{},{"arm":{"z":-1}},{}]']
        elif kind == "grounding_2d3d":
            assert "- ext2:" not in messages[0]["content"]
            expected = ['{"current_point_2d":[0,1],"target_point_2d":[2,0],"action":{"arm":{"z":2}}}']
    assert messages[2::2] == [{"role": "assistant", "content": text} for text in expected]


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
def test_real_qwen_train_and_serve(monkeypatch, model):
    pytest.importorskip("swift")
    from PIL import Image

    from tools.data.check_spar_template import load_train_template

    models = os.getenv("MODELS_DIR")
    if not models or not (folder := Path(models) / "Qwen" / model).is_dir():
        pytest.skip(f"Set MODELS_DIR to test {model}")
    monkeypatch.setenv("MODEL_DIR", str(folder))
    template = load_train_template(folder, max_length=16384, padding_free=True)
    tokenizer = template.tokenizer
    messages, refs = v5_sample(_dialogue())
    row = {"messages": messages, "images": [Image.new("RGB", (64, 64)) for _ in refs]}
    encoded = encoded_v5_dialogue(template, row)
    ids = encoded["input_ids"]
    assert len(encoded["image_grid_thw"]) == len(refs) == 9
    profile = robot_profiles()["oxe_droid"]
    policy = FastDeltaPolicy(task="Lift.", width_cm=8, cameras=CAMERAS, **{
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
        policy.parse(reply["content"])
    assert encoded["labels"] == labels
    if "loss_scale" in encoded:
        assert encoded["loss_scale"] == [float(x != -100) for x in labels]
    messages[4]["loss"] = False
    masked = encoded_v5_dialogue(template, row)
    labels[middle] = [-100] * len(labels[middle])
    assert masked["input_ids"] == ids and masked["labels"] == labels
