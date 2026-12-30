"""Alignment against the actual Qwen vocabulary and Swift padding-free documents."""

import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_num_loss_megatron import CharTokenizer

from wmllm.loss.num_loss_targets import NumberTargets, action_numbers

ACTION = '{"subtask":"Pick marker","action":{"left_arm":{"x":-1.2,"y":3.4,"yaw":-0.15},"left_gripper":{"width":-7.9}}}'
CASES = [
    (ACTION, ["-1.2", "3.4", "-0.15", "-7.9"]),
    ('{"progress":"step 7","steps":[{"left":["move x +12.5"],"right":["grip -4"]}]}', ["+12.5", "-4"]),
    ('{"action":{"right_arm":{"roll":0.1,"pitch":-0.3},"right_gripper":{"width":1}}}', ["0.1", "-0.3", "1"]),
    ('{"subtask":"reach 82","actions":[{"arm":{"x":-2}},{"gripper":{"width":-2}},{}]}', ["-2", "-2"]),
    ('{"actions":[{},{"arm":{"x":2}},{"arm":{"y":3}},{"gripper":{"width":4}}]}', ["2", "3", "4"]),
    (('{"rollout":[{"action":{"arm":{"z":2}},"outcome":{"arm":{"z":22}}},'
     '{"action":{"gripper":{"width":-1}},"outcome":{"gripper":{"width":-3.5}}}]}'), ["2", "-1"]),
    (('```json\n{"current_point_2d":[0,22],"target_point_2d":[44,88],'
     '"action":{"arm":{"x":2,"y":-3.1}}}\n```'), ["2", "-3.1"]),
    ('{"action":{"leg":{"x":4},"arm":{"width":3,"z":-0.5},"gripper":{"x":9}}}', ["-0.5"]),
    ('{"subtask":"Pick \\"3\\"","action":{"arm":{"x": -2,"z":2}}}', ["-2", "2"]),
    ('{"action":{"arm":{"x":-1}', []),
    ('{"outcome":{"arm":{"x":5}},"action":{}}', []),
    ('There are 99 objects.', []),
]


@pytest.fixture(scope="module")
def qwen():
    from transformers import AutoTokenizer

    root = Path(os.getenv("MODELS_DIR", "/opt/huawei/explorer-env/dataset/ag_data/models"))
    folder = root / "Qwen/Qwen3.5-9B"
    if not (folder / "tokenizer.json").is_file():
        pytest.skip("Requires the local Qwen3.5-9B tokenizer")
    return AutoTokenizer.from_pretrained(str(folder), local_files_only=True)


@pytest.mark.parametrize("body,expected", CASES)
def test_real_qwen_spans_digits_and_signs(qwen, body, expected):
    text = '<think>Check 81. {"action":{"arm":{"x":-66}}}</think>\n\n' + body + "<|im_end|>\n"
    spans = action_numbers(text)
    assert [m.group(1) for m in spans] == [m[1] for m in spans] == expected
    assert [text[m.start(1):m.end(1)] for m in spans] == expected
    assert all(m.start(1) >= text.index("</think>") for m in spans)
    labels = [-100, *qwen.encode(text, add_special_tokens=False)]
    digits, signs = NumberTargets(qwen).terms(labels)
    assert [digit for _, digit, _ in digits] == [int(x) for n in expected for x in n if x.isdigit()]
    assert len(signs) == sum(n[0] in "+-" for n in expected)
    assert sum(weight for _, _, weight in digits) == pytest.approx(1.0 if expected else 0)
    for index, true, flip, weight in signs:
        assert labels[index] == true != flip and weight > 0
        if body == ACTION:
            assert qwen.decode([true]) == '":-' and qwen.decode([flip]) == '":'


def swift_trainer(monkeypatch, *, parallel=1):
    pytest.importorskip("swift.loss")
    from wmllm.loss.num_loss_sft import FineARTNumberLoss

    monkeypatch.setenv("NUM_LOSS_WEIGHT", "0.3")
    template = SimpleNamespace(tokenizer=CharTokenizer(), packing=False, padding_free=True,
                               sequence_parallel_size=parallel)
    trainer = SimpleNamespace(
        args=SimpleNamespace(world_size=1, per_device_train_batch_size=1),
        model=torch.nn.Identity(), template=template,
        _get_num_items_in_batch=lambda rows, device: sum(row["labels"].ne(-100).sum() for row in rows),
        custom_metrics={"train": defaultdict(lambda: SimpleNamespace(state=0, count=0))},
    )
    return trainer, FineARTNumberLoss(trainer.args, trainer)


@pytest.mark.parametrize("key", ["position_ids", "cu_seq_lens", "cu_seq_lens_q", "text_position_ids"])
@pytest.mark.parametrize("route", ["direct", "prepare", "hook", "masked"])
def test_packed_documents_equal_independent_losses(monkeypatch, key, route):
    trainer, loss = swift_trainer(monkeypatch)
    tok = CharTokenizer()
    docs = [[-100, *tok.encode(ACTION)], [-100] * 3, [-100, *tok.encode('{"action":{"arm":{"x":-2}}}')]]
    lengths = [len(row) for row in docs]
    labels = torch.tensor([[token for doc in docs for token in doc]])
    n = labels.size(1)
    info = torch.tensor([[i for size in lengths for i in range(size)]])
    if key.startswith("cu_"):
        info = torch.tensor([0, lengths[0], sum(lengths[:2]), n], dtype=torch.int32)
    data = {"labels": labels, key: info}
    n_tokens = trainer._get_num_items_in_batch([data], "cpu")
    assert loss.sample_divisor.item() == 2
    logits = torch.randn((1, n, 128), generator=torch.Generator().manual_seed(42), requires_grad=True)
    kept = logits
    kwargs = {}
    if route == "direct":
        kwargs["inputs"] = data
    elif route == "hook":
        # Exercise the hook registered on a real torch module, without label projection.
        trainer.model.forward = lambda x, **kw: x
        kept = trainer.model(logits, **{key: info})
    else:
        if route == "masked":
            def native_keep(inputs):
                mask = inputs["labels"][0] != -100
                inputs["labels"] = torch.nn.functional.pad(inputs["labels"][:, mask], (1, 0), value=-100)
                inputs["logits_to_keep"] = torch.nn.functional.pad(mask[1:], (0, 1), value=True)

            loss.native_keep = native_keep
        trainer.prepare_logits_to_keep(data)
        if route == "masked":
            kept = logits[:, data["logits_to_keep"]]
    output = SimpleNamespace(logits=kept, loss=None)
    actual = loss(output, data["labels"], num_items_in_batch=n_tokens, **kwargs)
    assert trainer.custom_metrics["train"]["num_loss"].count == 2
    assert loss.cu_seqlens is None

    # Reference training calls use exactly one document each, including all ignored labels.
    pieces = []
    for row, scores in zip(labels.split(lengths, 1), logits.split(lengths, 1), strict=True):
        if row.ne(-100).any():
            pieces.append(loss(SimpleNamespace(logits=scores, loss=None), row, cu_seq_lens=[0, row.size(1)]))
    expected = torch.stack(pieces).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])


def test_sequence_parallelism_rejected(monkeypatch):
    with pytest.raises(ValueError, match="sequence parallelism"):
        swift_trainer(monkeypatch, parallel=2)


def test_multi_turn_document_offsets(qwen):
    first = '{"action":{"arm":{"x":-3.1}}}'
    text = first + '<|im_end|><think>expected 3, saw 2</think>\n\n' + first + '<|im_end|>'
    matches = action_numbers(text)
    assert [m.start(1) for m in matches] == [text.index("-3.1"), text.rindex("-3.1")]
    digits, signs = NumberTargets(qwen).terms(qwen.encode(text, add_special_tokens=False))
    assert [d for _, d, _ in digits] == [3, 1, 3, 1] and len(signs) == 2
