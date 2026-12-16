"""FineART action-number loss, averaged over the original supervised responses."""

from dataclasses import dataclass, field
from functools import partial

import torch


@dataclass
class LossBatch:
    labels: torch.Tensor | None = None
    loss_scale: torch.Tensor | None = None
    samples: list = field(default_factory=list)
    digits: list = field(default_factory=list)
    signs: list = field(default_factory=list)
    digit_ids: list = field(default_factory=list)
    numeric_sum: torch.Tensor | None = None

    def prepare(self, batch, targets, *, cu_seqlens=None):
        self.labels = batch.get("labels")
        self.loss_scale = batch.get("loss_scale")
        if self.labels is None:
            return
        self.digit_ids = [] if targets is None else targets.digit_ids
        rows = self.labels.detach().cpu().tolist()
        packed = batch.get("packed_seq_params")
        if packed is not None:
            cu_seqlens = packed.cu_seqlens_q[:packed.seq_lens.numel() + 1]
        if cu_seqlens is None:
            spans = [(row, 0, len(ids)) for row, ids in enumerate(rows)]
        else:
            bounds = cu_seqlens.tolist()
            spans = [(0, start, end) for start, end in zip(bounds, bounds[1:])]
        for row, start, end in spans:
            labels = rows[row][start:end]
            count = sum(token != -100 for token in labels)
            if not count:
                continue
            self.samples.append((row, start, end, count))
            if targets is not None:
                digits, signs = targets.terms(labels)
                self.digits.extend((start + position, row, digit, weight) for position, digit, weight in digits)
                self.signs.extend((start + position, row, true, flip, weight) for position, true, flip, weight in signs)


def number_loss_sum(logits, batch, digit_ids, select_logits=None):
    """Sum per-response numeric losses from only the required vocabulary logits."""
    if select_logits is None:
        def select_logits(positions, rows, ids):
            return logits[positions[:, None], rows[:, None], ids].float()

    result = logits.new_zeros((), dtype=torch.float32)
    tensor = partial(torch.tensor, device=logits.device)
    if batch.digits:
        pos, rows, digits, weights = zip(*batch.digits, strict=True)
        z = select_logits(tensor(pos), tensor(rows), tensor(digit_ids)[None, :])
        distance = (torch.arange(10, device=logits.device) - tensor(digits)[:, None]).abs()
        result = result + (z.softmax(-1).mul(distance).sum(-1) * tensor(weights)).sum()
    if batch.signs:
        pos, rows, true, flip, weights = zip(*batch.signs, strict=True)
        ids = tensor(list(zip(true, flip, strict=True)))
        z = select_logits(tensor(pos), tensor(rows), ids)
        result = result + ((z[:, 1] - z[:, 0]).sigmoid() * tensor(weights)).sum()
    return result


def sample_loss(token_losses, batch, weight):
    """Return loss and count for Megatron's global normalization by original samples."""
    losses = token_losses.float()
    if batch.loss_scale is not None:
        losses = losses * batch.loss_scale
    # Keep the zero connected to the graph even if this batch is entirely masked.
    ce = losses.flatten()[:0].sum()
    for row, start, end, count in batch.samples:
        mask = batch.labels[row, start:end] == -100
        ce = ce + losses[row, start:end].masked_fill(mask, 0).sum() / count
    total = ce + weight * batch.numeric_sum
    count = losses.new_tensor(len(batch.samples), dtype=torch.int32)
    metrics = {name: torch.stack((value.detach(), count.float()))
               for name, value in (("loss", total), ("num_loss", batch.numeric_sum))}
    return total, count, metrics
