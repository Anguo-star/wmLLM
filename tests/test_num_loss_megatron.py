from types import SimpleNamespace

import pytest
import torch

from wmllm.loss.num_loss_megatron import LossBatch, number_loss_sum, sample_loss
from wmllm.loss.num_loss_targets import NumberTargets


class CharTokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=self.encode(text), offset_mapping=[(i, i + 1) for i in range(len(text))])


def test_action_place_values_and_signs_exclude_progress_and_vqa():
    tokenizer = CharTokenizer()
    targets = NumberTargets(tokenizer)
    digits, signs = targets.terms(tokenizer.encode('{"progress":"step 7","steps":[["move x +12.5"]]}'))
    assert [d for _, d, _ in digits] == [1, 2, 5]
    assert [w for _, _, w in digits] == pytest.approx([10 / 11.1, 1 / 11.1, 0.1 / 11.1])
    assert signs[0][1:3] == (ord('+'), ord('-'))
    assert signs[0][-1] == pytest.approx(25 / 11.1)
    assert targets.terms(tokenizer.encode('There are 318 apples.')) == ([], [])
    assert targets.terms(tokenizer.encode('{"steps":[" not a complete array')) == ([], [])


def test_gripper_opening_and_grip_delta_share_numeric_supervision():
    tokenizer = CharTokenizer()
    text = '{"progress":"pick 3","steps":[{"left":["gripper 0.125"],"right":["grip -0.5"]}]}'
    digits, signs = NumberTargets(tokenizer).terms(tokenizer.encode(text))
    assert [digit for _, digit, _ in digits] == [0, 1, 2, 5, 0, 5]
    assert sum(weight for _, _, weight in digits[:4]) == pytest.approx(0.5)
    assert [text[i] for i, *_ in signs] == ["-"]


def test_tiktoken_offsets_match_fast_tokenizer_targets():
    text = '{"progress":"抓取 7","steps":[["move x -12.5"]]}'
    tokenizer = CharTokenizer()
    ids = tokenizer.encode(text)
    expected = NumberTargets(tokenizer).terms(ids)
    tokenizer.model = SimpleNamespace(decode_with_offsets=lambda ids: (tokenizer.decode(ids), list(range(len(ids)))))
    assert NumberTargets(tokenizer).terms(ids) == expected


def test_packed_numeric_loss_uses_equal_sample_denominator_and_gradients():
    tokenizer = CharTokenizer()
    targets = NumberTargets(tokenizer)
    action = [-100, -100] + tokenizer.encode('{"steps":[["move x -12.5"]]}')
    vqa = [-100] + tokenizer.encode('The image shows 318 apples.')
    labels = torch.tensor([action + vqa + [-100]])
    split, stop = len(action), len(action) + len(vqa)
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, split, stop, stop + 1]),
                             seq_lens=torch.tensor([split, len(vqa)]))
    batch = LossBatch()
    batch.prepare({'labels': labels, 'packed_seq_params': packed}, targets)
    assert batch.samples == [(0, 0, split, len(action) - 2), (0, split, stop, len(vqa) - 1)]
    logits = torch.zeros((labels.shape[-1], 1, 128), requires_grad=True)
    batch.numeric_sum = number_loss_sum(logits, batch, targets.digit_ids)
    token_losses = torch.tensor([[2.] * split + [6.] * len(vqa) + [9.]], requires_grad=True)
    total, count, metrics = sample_loss(token_losses, batch, 0.3)
    assert count.item() == 2
    assert total.item() == pytest.approx(8 + 0.3 * batch.numeric_sum.item())
    assert metrics['num_loss'].tolist() == pytest.approx([batch.numeric_sum.item(), 2.])
    (total / count).backward()
    assert logits.grad[:split].abs().sum().item() > 0
    assert logits.grad[split:].abs().sum().item() == 0
    assert token_losses.grad[0, :split].sum().item() == pytest.approx(0.5)
    assert token_losses.grad[0, split:stop].sum().item() == pytest.approx(0.5)


def test_zero_weight_control_still_averages_by_original_sample():
    labels = torch.tensor([[1, -100], [2, 3]])
    batch = LossBatch()
    batch.prepare({'labels': labels}, targets=None)
    batch.numeric_sum = torch.zeros(())
    total, count, metrics = sample_loss(torch.tensor([[2., 99.], [4., 8.]]), batch, 0)
    assert count.item() == 2
    assert (total / count).item() == 4
    assert metrics['num_loss'].tolist() == [0, 2]


@pytest.mark.parametrize("batch_size", [1, 2])
def test_swift_matches_megatron_loss_metrics_and_gradients_across_microbatches(monkeypatch, batch_size):
    pytest.importorskip("swift.loss")
    from collections import defaultdict
    from swift.metrics.utils import MeanMetric
    from wmllm.loss.num_loss_sft import FineARTNumberLoss

    tokenizer = CharTokenizer()
    sequences = [tokenizer.encode('{"steps":[["move x -12.5"]]}'), [-100, 86, -100, 81, 65]]
    labels = torch.nn.utils.rnn.pad_sequence([torch.tensor([-100, *s]) for s in sequences],
                                             batch_first=True, padding_value=-100)
    trainer = SimpleNamespace(template=SimpleNamespace(tokenizer=tokenizer, packing=False, padding_free=False,
                                                       sequence_parallel_size=1, model_info=SimpleNamespace(model_type="qwen3_5")),
                              args=SimpleNamespace(world_size=1, per_device_train_batch_size=batch_size,
                                                   acc_strategy="token", enable_channel_loss=False),
                              model=SimpleNamespace(training=True), prepare_logits_to_keep=lambda inputs: None,
                              _get_num_items_in_batch=lambda batches, device: sum(b["labels"].ne(-100).sum()
                                                                                 for b in batches),
                              custom_metrics={mode: defaultdict(lambda: MeanMetric(device="cpu"))
                                              for mode in ("train", "eval")})
    monkeypatch.setenv("NUM_LOSS_WEIGHT", "0.3")
    swift_loss = FineARTNumberLoss(trainer.args, trainer)
    logits = torch.randn((*labels.shape, 128), generator=torch.Generator().manual_seed(17), requires_grad=True)
    batches = [{"labels": row} for row in labels.split(batch_size)]
    n_tokens = trainer._get_num_items_in_batch(batches, "cpu")
    swift_total = 0
    for inputs, chunk in zip(batches, logits.split(batch_size), strict=True):
        trainer.prepare_logits_to_keep(inputs)
        if batch_size > 1:
            from transformers.modeling_utils import slice_logits_to_keep
            chunk = slice_logits_to_keep(chunk, inputs["logits_to_keep"])
            assert chunk.shape == (n_tokens + 1, 128)
        outputs = SimpleNamespace(logits=chunk, loss=None)
        swift_total += swift_loss(outputs, inputs["labels"], num_items_in_batch=n_tokens)
        assert outputs.logits.shape[:2] == inputs["labels"].shape

    shifted = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=-100)
    reference = LossBatch()
    reference.prepare({"labels": shifted}, NumberTargets(tokenizer))
    reference.numeric_sum = number_loss_sum(logits.transpose(0, 1), reference, reference.digit_ids)
    ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), shifted, reduction="none")
    total, count, stats = sample_loss(ce, reference, 0.3)
    expected = total / count
    torch.testing.assert_close(swift_total, expected)
    torch.testing.assert_close(torch.autograd.grad(swift_total, logits)[0], torch.autograd.grad(expected, logits)[0])
    for mode in ("train", "eval"):
        if mode == "eval":
            trainer.model.training = False
            trainer.prepare_logits_to_keep({"labels": labels})
            swift_loss(SimpleNamespace(logits=logits, loss=None), labels)
        assert trainer.custom_metrics[mode]["num_loss"].compute()["value"] == pytest.approx(
            (stats["num_loss"][0] / count).item())
