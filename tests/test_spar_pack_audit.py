import json
from collections import Counter

import numpy as np
import pytest

from tools.data.audit_spar_packs import inspect_control, rotation_probe, unpack


class StubTokenizer:
    def token_to_id(self, key):
        return {"<|image_pad|>": 2, "<|endoftext|>": 0}[key]

    def decode(self, ids, *, skip_special_tokens):
        assert -1 not in ids and not skip_special_tokens
        return "<|im_start|>system\n" + str(ids)


def test_unpack_checks_each_document_and_mask():
    ids = np.array([1, 2, -1, 1, -1, 0])
    types = np.array([31, 31, 32, 31, 32, 31])
    meta = {"task_types": ["idm", "other"], "images_info": [[{}], []], "supervised_tokens": 2}
    docs = list(unpack(ids, types, meta, StubTokenizer()))
    assert [task for task, _, _ in docs] == meta["task_types"]
    with pytest.raises(ValueError, match="Image count"):
        list(unpack(ids, types, dict(meta, images_info=[[], [{}]]), StubTokenizer()))
    with pytest.raises(ValueError, match="source mask"):
        list(unpack(ids, types, dict(meta, supervised_tokens=1), StubTokenizer()))
    with pytest.raises(ValueError, match="tail"):
        list(unpack(ids, np.array([31, 31, 32, 31, 31, 32]), meta, StubTokenizer()))


def test_world_rotation_depends_on_initial_orientation():
    pose = np.deg2rad([[0, 0, 90], [0, 0, 0]])
    delta = np.deg2rad([[10, 0, 0], [10, 0, 0]])
    naive, recovered = rotation_probe(pose, delta)
    assert naive[0] == pytest.approx(14.13, abs=0.01)
    assert naive[1] == pytest.approx(0)
    np.testing.assert_allclose(recovered, 0, atol=1e-10)


def test_gripper_residual_excludes_window_end_and_intervening_commands():
    def turn(width, delta):
        state = json.dumps({"gripper": {"width": width}})
        action = json.dumps({"gripper": {"width": delta}})
        return f"<|im_start|>user\n{state}\n<|im_start|>assistant\n```json\n{action}\n```"

    counts = Counter()
    inspect_control(turn(8, -8) + turn(6.8, 0) + turn(0.1, 7.9), counts, [])
    inspect_control(turn(8, -8) + turn(6, 2) + turn(8, 0), counts, [])
    assert counts["gripper_changes_with_next_state"] == 3
    assert counts["width_residual_over_5mm"] == 2
    assert counts["changes_with_second_obs_and_no_intervening_command"] == 1
    assert counts["gap_shrank_by_over_5mm"] == 1
