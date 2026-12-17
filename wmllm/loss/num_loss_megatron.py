"""nanoAstra's sample-averaged number-token objective for Megatron SFT."""

import math
import os
from contextvars import ContextVar
from copy import copy
from functools import partial, wraps

import torch

from wmllm.loss.num_loss import LossBatch, number_loss_sum, sample_loss
from wmllm.loss.num_loss_targets import NumberTargets


def candidate_logits(logits, positions, rows, ids, tp_group=None):
    if tp_group is None or torch.distributed.get_world_size(group=tp_group) == 1:
        return logits[positions[:, None], rows[:, None], ids].float()

    from megatron.core.tensor_parallel import reduce_from_tensor_model_parallel_region

    width = logits.shape[-1]
    local_ids = ids - torch.distributed.get_rank(group=tp_group) * width
    owned = (local_ids >= 0) & (local_ids < width)
    values = logits[positions[:, None], rows[:, None], local_ids.clamp(0, width - 1)]
    return reduce_from_tensor_model_parallel_region(values.float().masked_fill(~owned, 0), group=tp_group)


def install(weight):
    from mcore_bridge.model import gpt_model
    from megatron.core import mpu
    from swift.megatron.trainers.trainer import MegatronTrainer
    from swift.utils import get_current_device

    active = ContextVar("active_number_loss", default=None)
    original_forward = MegatronTrainer.forward_step
    original_batch = MegatronTrainer.get_batch
    original_ce = gpt_model.GPTModel.compute_language_model_loss
    original_mtp = gpt_model.process_mtp_loss
    original_log = MegatronTrainer._log_callback

    @wraps(original_batch)
    def get_batch(self, *args, **kwargs):
        data = original_batch(self, *args, **kwargs)
        batch = active.get()
        if batch is not None and data.get("labels") is not None:
            targets = None
            if weight:
                if not hasattr(self, "_wm_number_targets"):
                    self._wm_number_targets = NumberTargets(self.template.tokenizer)
                targets = self._wm_number_targets
            batch.prepare(data, targets)
        return data

    @wraps(original_ce)
    def compute_ce(self, labels, logits):
        batch = active.get()
        if batch is not None and labels is not None and labels is batch.labels:
            # Capture main-head logits before fused cross-entropy can reuse its input buffer.
            if weight:
                select = partial(candidate_logits, logits, tp_group=self.tp_group)
                batch.numeric_sum = number_loss_sum(logits, batch, batch.digit_ids, select)
            else:
                batch.numeric_sum = logits.new_zeros((), dtype=torch.float32)
        return original_ce(self, labels, logits)

    @wraps(original_mtp)
    def process_mtp_loss(*args, **kwargs):
        batch = active.get()
        if batch is not None and batch.labels is not None and kwargs.get("labels") is batch.labels:
            # Main gradients are divided by samples, not tokens. Keep MTP as a
            # token mean within its microbatch, weighted by that batch's sample count.
            config = copy(kwargs["config"])
            config.calculate_per_token_loss = False
            config.mtp_loss_scaling_factor *= len(batch.samples)
            kwargs["config"] = config
        return original_mtp(*args, **kwargs)

    @wraps(original_forward)
    def forward_step(self, *args, **kwargs):
        if self.args.task_type != "causal_lm":
            return original_forward(self, *args, **kwargs)
        if self.args.context_parallel_size != 1:
            raise ValueError("Megatron num_loss needs CP=1.")
        batch = LossBatch()
        token = active.set(batch)
        try:
            output, native_loss = original_forward(self, *args, **kwargs)
        finally:
            active.reset(token)
        if batch.labels is None:
            return output, native_loss
        # Native microbatch averaging gives every sample equal weight only for fixed counts.
        if not self.args.calculate_per_token_loss and len(batch.samples) != self.args.micro_batch_size:
            raise ValueError("Variable sample counts require calculate_per_token_loss=true for Megatron num_loss.")
        if batch.numeric_sum is None:
            raise RuntimeError("Megatron num_loss did not receive main-head logits from mcore-bridge.")
        return output, partial(sample_loss, batch=batch, weight=weight)

    @wraps(original_log)
    def log(self, logs, n_steps):
        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            stats = logs.get("num_loss")
            if stats is None:
                stats = torch.zeros(2, dtype=torch.float32, device=get_current_device())
            torch.distributed.all_reduce(stats, group=mpu.get_data_parallel_group(with_context_parallel=True))
            if stats[1].item() > 0:
                logs["num_loss"] = stats
        return original_log(self, logs, n_steps)

    MegatronTrainer.get_batch = get_batch
    MegatronTrainer.forward_step = forward_step
    MegatronTrainer._log_callback = log
    gpt_model.GPTModel.compute_language_model_loss = compute_ce
    gpt_model.process_mtp_loss = process_mtp_loss


if weight := os.environ.get("NUM_LOSS_WEIGHT"):
    value = float(weight)
    if not math.isfinite(value) or value < 0:
        raise ValueError("NUM_LOSS_WEIGHT must be finite and nonnegative")
    install(value)
