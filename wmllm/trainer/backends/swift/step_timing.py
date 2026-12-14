"""Measure one Swift optimizer update, including all accumulation rounds."""

import os
from functools import wraps
from time import perf_counter

import torch
import torch.distributed as dist
from transformers import TrainerCallback


def _rank_metrics(seconds, device):
    """Collect a single small vector per log, without a barrier at each phase."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return seconds, [0] * len(seconds)
    local = torch.tensor([seconds], dtype=torch.float32, device=device)
    rows = local.new_empty((dist.get_world_size(), len(seconds)))
    dist.all_gather_into_tensor(rows, local)
    if dist.get_rank() != 0:
        return None
    maxima, ranks = rows.cpu().max(dim=0)
    return maxima.tolist(), ranks.tolist()


class StepTiming(TrainerCallback):
    def __init__(self, trainer):
        self.cuda = trainer.args.device.type == "cuda"
        self.events = [torch.cuda.Event(enable_timing=True) if self.cuda else 0.0 for _ in range(3)]
        get_batches = trainer.get_batch_samples

        @wraps(get_batches)
        def timed_batches(*args, **kwargs):
            if self.background is not None:
                self.background.clear()
            self.start = perf_counter()
            result = get_batches(*args, **kwargs)
            self.wait = perf_counter() - self.start
            return result

        trainer.get_batch_samples = timed_batches

    def _mark(self, index):
        if self.cuda:
            self.events[index].record()
        else:
            self.events[index] = perf_counter()

    def on_step_begin(self, args, state, control, **kwargs):
        self._mark(0)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self._mark(1)

    def on_optimizer_step(self, args, state, control, **kwargs):
        self._mark(2)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs:
            return
        # Swift has already materialized the reduced loss on the host at this point.
        times = [perf_counter() - self.start, self.wait]
        for start, end in zip(self.events, self.events[1:]):
            times.append(start.elapsed_time(end) / 1000 if self.cuda else end - start)
        names = ["step_time_s", "data_wait_s", "forward_backward_s", "optimizer_s"]
        if self.background is not None:
            names.extend(["sample_wait_s", "dispatch_s", "encode_s"])
            times.extend(self.background[key] for key in names[4:])
        result = _rank_metrics(times, args.device)
        if result is not None:
            seconds, ranks = result
            logs.update(zip(names, seconds))
            logs["data_wait_rank"] = ranks[1]
            if self.background is not None:
                logs["encode_rank"] = ranks[-1]


def attach_step_timing(trainer, loader):
    if os.getenv("WM_STEP_TIMING", "1").lower() in {"0", "false"}:
        return
    if not hasattr(trainer, "_wm_timing"):
        trainer._wm_timing = StepTiming(trainer)
        # Populate the same logs before the JSONL, console and SwanLab callbacks run.
        trainer.callback_handler.callbacks.insert(0, trainer._wm_timing)
    # Swift rebuilds the loader when resuming from a checkpoint.
    trainer._wm_timing.background = getattr(loader, "batch_times", None)
