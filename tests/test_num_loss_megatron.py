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
