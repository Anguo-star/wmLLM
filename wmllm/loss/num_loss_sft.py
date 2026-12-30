"""Swift Trainer adapter for the shared FineART sample-averaged loss."""

import math
import os

import torch
from swift.loss.causal_lm import CustomCrossEntropyLoss
from swift.loss.mapping import loss_map
from swift.trainers import per_token_loss_func
from torch.nn.functional import pad

from wmllm.loss.num_loss import LossBatch, number_loss_sum, sample_loss
from wmllm.loss.num_loss_targets import NumberTargets


def _document_bounds(inputs):
    for key in ("cu_seq_lens", "cu_seq_lens_q", "cu_seqlens"):
        if inputs.get(key) is not None:
            return torch.as_tensor(inputs[key], dtype=torch.long).flatten()
    # Swift separates the text positions from the multimodal RoPE axes.
    for key in ("text_position_ids", "position_ids"):
        if inputs.get(key) is not None:
            positions = inputs[key]
            length = positions.shape[-1]
            starts = positions.reshape(-1, length)[0].eq(0).nonzero().flatten()
            return pad(starts, (0, 1), value=length)
    return None


def _packed_count(inputs):
    labels = inputs["labels"]
    bounds = _document_bounds(inputs)
    if bounds is None or labels.size(0) != 1:
        raise ValueError("Expected one padding-free row with document boundaries")
    # A document's first token has no predecessor in that document.
    counts = pad(labels[0].ne(-100).cumsum(0), (1, 0))
    return (counts[bounds[1:]] > counts[bounds[:-1] + 1]).sum()


class FineARTNumberLoss(CustomCrossEntropyLoss):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.weight = float(os.environ.get("NUM_LOSS_WEIGHT", "0.3"))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("NUM_LOSS_WEIGHT must be finite and nonnegative")
        template = trainer.template
        if template.sequence_parallel_size > 1:
            raise ValueError("FineART number loss does not support sequence parallelism")
        self.packing = template.packing
        self.padding_free = template.padding_free
        if self.packing:
            if self.weight:
                raise ValueError("FineART number loss does not support Swift dataset packing")
            return
        self.targets = NumberTargets(template.tokenizer) if self.weight else None
        self.sample_divisor = None
        self.count_tokens = trainer._get_num_items_in_batch
        trainer._get_num_items_in_batch = self.count_batch
        self.cu_seqlens = None
        self.projected = False
        if self.padding_free:
            self.native_keep = getattr(trainer, "prepare_logits_to_keep", None)
            trainer.prepare_logits_to_keep = self.prepare_logits_to_keep
            if hasattr(trainer.model, "register_forward_pre_hook"):
                trainer.model.register_forward_pre_hook(self._capture_bounds, with_kwargs=True)
        elif (getattr(args, "per_device_train_batch_size", 1) > 1 and template.model_info.model_type == "qwen3_5"
                and args.acc_strategy == "token" and not args.enable_channel_loss):
            self.native_keep = trainer.prepare_logits_to_keep
            trainer.prepare_logits_to_keep = self.prepare_logits_to_keep

    def _capture_bounds(self, module, args, kwargs):
        # Swift can disable logits_to_keep entirely during training or validation.
        if self.cu_seqlens is None:
            self.cu_seqlens = _document_bounds(kwargs)

    def prepare_logits_to_keep(self, inputs):
        """Project only supervised positions. Qwen3.5 flattens a 2D boolean mask in row order."""
        labels = inputs["labels"]
        self.cu_seqlens = None
        self.projected = False
        if self.padding_free:
            bounds = _document_bounds(inputs)
            if bounds is None or labels.size(0) != 1:
                raise ValueError("Expected one padding-free row with document boundaries")
            inputs["labels"] = labels.clone()
            inputs["labels"][0, bounds[:-1]] = -100
            if self.native_keep is not None:
                self.native_keep(inputs)
            # Swift may compact the supervised logits or retain only a suffix.
            # Translate the original document offsets into those coordinates.
            keep = inputs.get("logits_to_keep")
            if isinstance(keep, torch.Tensor):
                bounds = pad(keep.flatten().cumsum(0), (1, 0))[bounds]
                self.projected = True
            elif isinstance(keep, int):
                bounds = (bounds - (labels.size(1) - inputs["labels"].size(1))).clamp_min(0)
            self.cu_seqlens = bounds
            return
        if not self.trainer.model.training or labels.size(0) == 1:
            return self.native_keep(inputs)

        mask = labels[:, 1:].ne(-100)
        self.cu_seqlens = pad(mask.sum(1).cumsum(0), (1, 0))
        # Swift shifts targets by one. Pair one ignored leading label with a final unused logit.
        keep = pad(mask, (0, 1))
        keep[-1, -1] = True
        inputs["logits_to_keep"] = keep
        inputs["labels"] = pad(labels[:, 1:][mask][None], (1, 0), value=-100)
        if inputs.get("loss_scale") is not None:
            inputs["loss_scale"] = pad(inputs["loss_scale"][:, 1:][mask][None], (1, 0))

    def count_batch(self, batches, device):
        # HF calls this once per accumulation window and separately for validation.
        # Preserve its token count for Swift's MoE router and other native losses.
        tokens = self.count_tokens(batches, device)
        self.sample_divisor = None
        if tokens is not None:
            if self.padding_free:
                count = sum(_packed_count(b) for b in batches).to(device)
            else:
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
        if self.packing:
            return super().__call__(outputs, labels, num_items_in_batch=num_items_in_batch, loss_scale=loss_scale)

        bounds, self.cu_seqlens = self.cu_seqlens, None
        projected, self.projected = self.projected, False
        if self.padding_free and bounds is None:
            bounds = _document_bounds(kwargs.get("inputs", kwargs))
            if bounds is None:
                raise ValueError("Missing padding-free document boundaries")
        if bounds is not None and outputs.logits.ndim == 2:
            outputs.logits = outputs.logits.unsqueeze(0)  # Restore the batch axis for Swift's token accuracy.
        shifted = pad(labels[:, 1:], (0, 1), value=-100)
        if self.padding_free and not projected:
            shifted[0, bounds[1:-1] - 1] = -100
        batch = LossBatch()
        batch.prepare({"labels": shifted}, self.targets, cu_seqlens=bounds)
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
