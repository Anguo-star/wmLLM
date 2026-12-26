"""Verify that sparse answers change no SPAR measurement, waypoint or grounding target."""

import copy
import json

import pytest

from wmllm.dataset.spar_dialogue import encoded_dialogue, v4_sample
from wmllm.protocols.eef_delta import compact_delta_reply, parse_delta_reply

EMPTY = "<think>\n\n</think>\n\n"
SINGLE = ("arm",)
ARMS = ("left", "right")


def dense(z=0):
    return {"arm": {"x": 0, "y": 0, "z": z, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}


def reply(obj, thought=EMPTY):
    return thought + "```json\n" + json.dumps(obj) + "\n```"


def dialogue(task="subtask_multiturn"):
    cameras = ["ext1", "ext2", "wrist"]
    goal = "\n## TASK\nUnlock the door."
    obj = dense(-0.1)
    if task == "idm":
        cameras = [f"{phase}:{name}" for phase in ("before", "after") for name in cameras]
        goal = ""
    elif task == "grounding_2d3d":
        cameras = ["ext2"]
        obj = {"current_point_2d": [0, 320], "target_point_2d": [200, 0], "action": obj}
    elif task == "multistep_waypoints":
        obj = [obj, dense(), dense(2), dense()]
    header = ("Original control prompt with +z pointing upward. 0 closed, 8 open\nCameras:\n"
              "- ext1: left\n- ext2: right\n- wrist: gripper\n\nEnding: continue" + goal)
    current = json.dumps(dense()) + "".join(f"[{name}]<image>" for name in cameras)
    messages = [{"role": "system", "content": header}]
    images = []
    for i in range(6 if task.endswith("multiturn") else 1):
        messages.append({"role": "user", "content": current})
        thought = EMPTY if i % 2 == 0 else "<think>\nMove down.\n</think>\n\n"
        messages.append({"role": "assistant", "content": reply(obj, thought), "supervised_from": 8, "supervise_end": True})
        images.extend(range(len(cameras)))
    return {"source": "droid", "embodiment": "oxe_droid", "task_type": task, "messages": messages, "images": images}


@pytest.mark.parametrize("kind,view", [
    ("subtask_multiturn", "control"), ("rot_multiturn", "control"), ("idm", "idm"),
    ("multistep_waypoints", "future_action"), ("grounding_2d3d", "grounding_2d3d"),
])
def test_sparse_training_preserves_every_measurement_and_target(kind, view):
    doc = dialogue(kind)
    before = copy.deepcopy(doc)
    messages, refs = v4_sample(doc)
    assert before == doc
    assert refs == doc["images"] and messages[1::2] == doc["messages"][1::2]
    system = messages[0]["content"]
    assert "centimeters (cm)" in system and "radians (rad)" in system and "empty action {}" in system
    assert "Original control" not in system and "degrees" not in system and "normalized opening" not in system
    assert ("Unlock the door." in system) == (view != "idm")
    if view == "grounding_2d3d":
        assert "ext2: right" in system and "ext1" not in system
    for orig, new in zip(doc["messages"][2::2], messages[2::2], strict=True):
        assert orig["content"].partition("```")[0] == new["content"].partition("```")[0]
        body = json.loads(new["content"].partition("```json\n")[2].removesuffix("\n```"))
        step = {"arm": {"z": -0.1}}
        if view == "future_action":
            assert body == [step, {}, {"arm": {"z": 2}}, {}]
        elif view == "grounding_2d3d":
            assert body == {"current_point_2d": [0, 320], "target_point_2d": [200, 0], "action": step}
        else:
            assert body == step
        expected = json.loads(orig["content"].partition("```json\n")[2].removesuffix("\n```"))
        assert parse_delta_reply(new["content"], view=view, arms=SINGLE) == expected


def test_bimanual_gripper_hold_and_micro_motion():
    step = {f"{side}_{k}": v for side in ARMS for k, v in dense().items()}
    step["right_gripper"]["width"] = -2.4
    step["right_arm"]["pitch"] = 0.00001
    result = compact_delta_reply(reply(step), arms=ARMS, view="control")
    assert "left" not in result
    assert parse_delta_reply(result, view="control", arms=ARMS) == step
    assert parse_delta_reply("{}", view="control", arms=SINGLE) == dense()


@pytest.mark.parametrize("bad", ['{"arm":{"zz":0}}', '{"gripper":{"width":false}}', '{"arm":1}',
                                 '{"arm":{"z":NaN}}', '{"arm":{"z":1,"z":2}}', '{"left_arm":{}}', '[]'])
def test_reject_unknown_and_ambiguous_actions(bad):
    with pytest.raises(ValueError):
        parse_delta_reply(bad, view="control", arms=SINGLE)


def test_reject_missing_data_or_wrong_horizon():
    with pytest.raises(ValueError):
        compact_delta_reply(reply({"arm": {"x": 1}}), view="control", arms=SINGLE)
    with pytest.raises(ValueError):
        parse_delta_reply('[{}, {}, {}]', view="future_action", arms=SINGLE)
    for key, value in (("supervise_end", False), ("supervised_from", 1)):
        doc = dialogue()
        doc["messages"][2][key] = value
        with pytest.raises(ValueError, match="supervision"):
            v4_sample(doc)
    doc = dialogue()
    doc["images"].pop()
    with pytest.raises(ValueError, match="image count"):
        v4_sample(doc)


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text.startswith("<think>"):
            return [1] + self.encode(text[7:], add_special_tokens=False)
        return list(map(ord, text.replace("\n\n", "\u0100")))

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 2


class Template:
    tokenizer = Tokenizer()

    def encode(self, row, *, return_length):
        assert return_length
        ids = []
        for msg in row["messages"][2::2]:
            ids.extend([3, *msg["content"], 2, 10])
        return {"input_ids": ids, "length": len(ids), "labels": ids[:], "loss_scale": [1] * len(ids)}


def test_correct_masks_even_for_empty_thought_and_masked_last_reply():
    doc = dialogue()
    row = {"messages": v4_sample(doc)[0], "images": []}
    row["messages"][-1]["loss"] = False
    before = copy.deepcopy(row)
    encoded = encoded_dialogue(Template(), row)
    assert row == before
    expected = []
    for reply in row["messages"][2::2]:
        body = Tokenizer().encode(reply["content"][8:], add_special_tokens=False)
        target = body + [2] if reply.get("loss", True) else [-100] * (len(body) + 1)
        expected.extend([-100, -100, -100, *target, -100])
    assert encoded["labels"] == expected
    assert encoded["loss_scale"] == [float(v != -100) for v in expected]


def test_reject_lost_end_marker(monkeypatch):
    template = Template()
    monkeypatch.setattr(template.tokenizer, "convert_tokens_to_ids", lambda token: 123)
    with pytest.raises(ValueError, match="truncated"):
        encoded_dialogue(template, {"messages": v4_sample(dialogue())[0], "images": []})
