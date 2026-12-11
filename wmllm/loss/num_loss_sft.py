"""Swift Trainer adapter for the shared FineART sample-averaged loss."""

import math
import os

import torch
from swift.loss.causal_lm import CustomCrossEntropyLoss
from swift.loss.mapping import loss_map
from swift.trainers import per_token_loss_func

from wmllm.loss.num_loss import LossBatch, number_loss_sum, sample_loss
from wmllm.loss.num_loss_targets import NumberTargets


class FineARTNumberLoss(CustomCrossEntropyLoss):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.weight = float(os.environ.get("NUM_LOSS_WEIGHT", "0.3"))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("NUM_LOSS_WEIGHT must be finite and nonnegative")
        template = trainer.template
        self.unpacked = not (template.packing or template.padding_free or template.sequence_parallel_size > 1)
        if not self.unpacked:
            if self.weight:
                raise ValueError("FineART number loss requires unpacked sequences without sequence parallelism")
            return
        self.targets = NumberTargets(template.tokenizer) if self.weight else None
        self.sample_divisor = None
        self.count_tokens = trainer._get_num_items_in_batch
        trainer._get_num_items_in_batch = self.count_batch

    def count_batch(self, batches, device):
        # HF calls this once per accumulation window and separately for validation.
        # Preserve its token count for Swift's MoE router and other native losses.
        tokens = self.count_tokens(batches, device)
        self.sample_divisor = None
        if tokens is not None:
            count = sum(b["labels"][..., 1:].ne(-100).any(-1).sum() for b in batches).to(device)
            trainer = self.trainer
            if trainer.args.world_size > 1:
                count = trainer.accelerator.reduce(count, reduction="sum").clamp_min(1)
                if not (trainer.args.average_tokens_across_devices and trainer.model_accepts_loss_kwargs):
                    count = count / trainer.args.world_size
            else:
                count = count.clamp_min(1)
            self.sample_divisor = count
        return tokens

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        if not self.unpacked:
            return super().__call__(outputs, labels, num_items_in_batch=num_items_in_batch, loss_scale=loss_scale)

        shifted = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=-100)
        batch = LossBatch()
        batch.prepare({"labels": shifted}, self.targets)
        logits = outputs.logits.transpose(0, 1)
        digit_ids = self.targets.digit_ids if self.targets else []
        batch.numeric_sum = number_loss_sum(logits, batch, digit_ids)

        # Swift has already applied loss_scale when it supplies per-token CE.
        token_losses = outputs.loss
        if token_losses is None:
            token_losses = per_token_loss_func(outputs, labels)
        total, count, metrics = sample_loss(token_losses.view_as(labels), batch, self.weight)
        mode = "train" if self.trainer.model.training else "eval"
        metric = self.trainer.custom_metrics[mode]["num_loss"]
        # Swift reduces each MeanMetric's sum and count across ranks at log time.
        metric.state += metrics["num_loss"][0].item()
        metric.count += len(batch.samples)
        divisor = self.sample_divisor if num_items_in_batch is not None else None
        return total / (count.clamp_min(1) if divisor is None else divisor)


loss_map["fineart_num_loss"] = FineARTNumberLoss
