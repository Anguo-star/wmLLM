"""Protocol failures that could silently corrupt a real numeric training target."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/data'))
from export_fineart_fast_trial import (encode_actions,decode_actions,parse_response,
                                      serialize_response,validate_past,validate_rows)


@pytest.fixture
def profile():
    return json.loads((ROOT/'configs/data_preparation/fineart/joint_delta_fast_trial_v0/joint_action_profile.json').read_text())


def test_first_delta_uses_observation_but_later_deltas_use_previous_target():
    # Tracking error in q0 must affect only the first delta; do not rebase every row.
    q0=[2.0,-1.0];targets=[[2.25,-.5],[2.5,-.4],[2.5,-.4]]
    deltas=encode_actions(q0,targets,6)
    assert deltas==[[.25,.5],[.25,.1],[0.0,0.0]]
    assert decode_actions(q0,deltas)==targets


def test_real_contract_fixture_roundtrips_without_changing_progress(profile):
    fixture=json.loads((ROOT/'examples/fineart/fast/joint_delta_trial_v0.json').read_text())
    target=fixture['assistant_target']
    encoded=serialize_response(target['progress'],target['action']['deltas'],profile)
    decoded=parse_response(encoded,profile)
    assert decoded['progress']==target['progress']
    q0=fixture['student_input']['state']['values']
    expected=decode_actions(q0,target['action']['deltas'])
    assert decode_actions(q0,decoded['action']['deltas'])==expected


@pytest.mark.parametrize('bad_number',['NaN','Infinity','1e-6','0.1','0','true','"0.000000"','-0.000000'])
def test_reject_noncanonical_or_nonnumeric_action_values(profile,bad_number):
    text=serialize_response(None,[[0.0]*14 for _ in range(6)],profile)
    text=text.replace('0.000000',bad_number,1)
    with pytest.raises(ValueError):parse_response(text,profile)


def test_reject_duplicate_keys_extra_payload_and_wrong_shapes(profile):
    good=serialize_response('move',[[0.0]*14 for _ in range(6)],profile)
    for text in [good.replace('"progress":','"progress":null,"progress":',1),
                 good+' {}',good.replace('"action":','"success":true,"action":',1)]:
        with pytest.raises(ValueError):parse_response(text,profile)
    for shape in [(5,14),(6,13)]:
        text=serialize_response('move',[[0.0]*shape[1] for _ in range(shape[0])],profile)
        with pytest.raises(ValueError):parse_response(text,profile)


def test_reject_future_history_and_missing_temporal_targets():
    validate_past(8.4,8.433)
    for end in [8.433,8.5]:
        with pytest.raises(ValueError):validate_past(end,8.433)
    rows=[{'frame_index':i,'timestamp':i/30} for i in range(5)]
    validate_rows(rows,0,4,30,1e-4)
    with pytest.raises(ValueError):validate_rows(rows[:2]+rows[3:],0,4,30,1e-4)
    shifted=deepcopy(rows);shifted[3]['timestamp']+=.02
    with pytest.raises(ValueError):validate_rows(shifted,0,4,30,1e-4)
