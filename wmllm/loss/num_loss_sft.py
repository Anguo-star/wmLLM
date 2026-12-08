"""Optional Swift SFT loss for FineART action digits and signs."""

import math
import os

import torch
from swift.loss.causal_lm import CustomCrossEntropyLoss
from swift.loss.mapping import loss_map

from wmllm.loss.num_loss_targets import NumberTargets


class FineARTNumberLoss(CustomCrossEntropyLoss):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.weight = float(os.environ.get("NUM_LOSS_WEIGHT", "0.3"))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("NUM_LOSS_WEIGHT must be finite and nonnegative")
        template = trainer.template
        if self.weight and (template.packing or template.padding_free or template.sequence_parallel_size > 1):
            raise ValueError("FineART number loss requires unpacked sequences without sequence parallelism")
        self.targets = NumberTargets(template.tokenizer)
        self.digit_ids = self.targets.digit_ids

    def target_terms(self, labels):
        # Retain the Swift adapter's existing token denominator.
        count = sum(token != -100 for token in labels)
        digits, signs = self.targets.terms(labels)
        return ([(*term[:-1], term[-1] * count) for term in digits],
                [(*term[:-1], term[-1] * count) for term in signs])

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        loss = super().__call__(outputs, labels, num_items_in_batch=num_items_in_batch,
                                loss_scale=loss_scale, **kwargs)
        if not self.weight:
            return loss
        shifted = labels[:, 1:]
        logits = outputs.logits[:, :-1]
        digit_terms, sign_terms = [], []
        for row, tokens in enumerate(shifted.detach().cpu().tolist()):
            digits, signs = self.target_terms(tokens)
            digit_terms.extend((row, *digit) for digit in digits)
            sign_terms.extend((row, *sign) for sign in signs)

        device = logits.device
        numeric_loss = loss.new_zeros(())
        if digit_terms:
            rows, positions, targets, weights = zip(*digit_terms, strict=True)
            rows, positions, targets = (torch.tensor(x, device=device) for x in (rows, positions, targets))
            vocab_ids = torch.tensor(self.digit_ids, device=device)
            digit_logits = logits[rows[:, None], positions[:, None], vocab_ids[None, :]].float()
            distances = (torch.arange(10, device=device) - targets[:, None]).abs()
            penalties = (digit_logits.softmax(-1) * distances).sum(-1)
            numeric_loss = numeric_loss + (penalties * torch.tensor(weights, device=device)).sum()
        if sign_terms:
            rows, positions, actual, flipped, weights = zip(*sign_terms, strict=True)
            penalties = (logits[rows, positions, flipped].float() - logits[rows, positions, actual].float()).sigmoid()
            numeric_loss = numeric_loss + (penalties * torch.tensor(weights, device=device)).sum()
        if num_items_in_batch is None:
            num_items_in_batch = (shifted != -100).sum()
        return loss + self.weight * numeric_loss / num_items_in_batch


loss_map["fineart_num_loss"] = FineARTNumberLoss
