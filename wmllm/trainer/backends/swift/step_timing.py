"""Measure one Swift optimizer update, including all accumulation rounds."""

import json
import os
import resource
from datetime import UTC, datetime
from functools import wraps
from time import perf_counter

import torch
import torch.distributed as dist
from transformers import TrainerCallback


def _step_json(step, elapsed_ms, first_rank, columns, data):
    """Keep each rank on one line. All non-time metrics are counts or whole MiB."""
    header = {
        "utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "step": step,
        "stats_gather_ms": elapsed_ms,
    }
    lines = ["{", *(f'  "{key}": {json.dumps(value)},' for key, value in header.items()), '  "ranks": {']
    for rank, row in enumerate(data, first_rank):
        metrics = {
            key: round(float(value), 5) if key.endswith("_s") else int(round(value))  # noqa: RUF046 - JSON counters must be native ints
            for key, value in zip(columns, row, strict=True)
        }
        comma = "," if rank + 1 < first_rank + len(data) else ""
        lines.append(f'    "{rank}": {json.dumps(metrics)}{comma}')
    return "\n".join([*lines, "  }", "}"])


def _rank_metrics(seconds, device, *, step=None, columns=()):
    """Collect a single small vector per log, without a barrier at each phase."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return seconds, [0] * len(seconds)
    local = torch.tensor([seconds], dtype=torch.float32, device=device)
    rows = local.new_empty((dist.get_world_size(), len(seconds)))
    start = perf_counter()
    dist.all_gather_into_tensor(rows, local)
    rank = dist.get_rank()
    width = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if rank and (not columns or rank % width):
        return None
    rows = rows.cpu()
    if columns:
        # Reuse the existing gather. Only each node's leader writes its local rows.
        data = rows[rank:rank + width].tolist()
        elapsed_ms = round((perf_counter() - start) * 1000, 2)
        print("[wm-step] " + _step_json(step, elapsed_ms, rank, columns, data), flush=True)
    if rank != 0:
        return None
    maxima, ranks = rows.max(dim=0)
    return maxima.tolist(), ranks.tolist()


class StepTiming(TrainerCallback):
    def __init__(self, trainer):
        self.cuda = trainer.args.device.type == "cuda"
        self.rank_details = int(os.environ.get("NNODES", "1")) > 1 or os.getenv("WM_STEP_TIMING") == "detail"
        self.events = [torch.cuda.Event(enable_timing=True) if self.cuda else 0.0 for _ in range(3)]
        get_batches = trainer.get_batch_samples

        @wraps(get_batches)
        def timed_batches(*args, **kwargs):
            if self.background is not None:
                self.background.clear()
            self.start = perf_counter()
            result = get_batches(*args, **kwargs)
            self.wait = perf_counter() - self.start
            if self.rank_details:
                self.usage = resource.getrusage(resource.RUSAGE_SELF)
                batches = result[0]
                ids = [b["input_ids"] for b in batches if b.get("input_ids") is not None]
                self.batch = {
                    "input_slots": sum(t.numel() for t in ids),
                    "max_length": max((t.shape[-1] for t in ids), default=0),
                    "image_patches": sum(
                        b["pixel_values"].shape[0] for b in batches if b.get("pixel_values") is not None
                    ),
                }
            return result

        trainer.get_batch_samples = timed_batches

    def on_train_begin(self, args, state, control, **kwargs):
        if self.cuda and self.rank_details:
            device = torch.cuda.get_device_properties(args.device)
            print(f"[wm-node] rank={args.process_index} device={args.device} "
                  f"uuid={getattr(device, 'uuid', 'unknown')}", flush=True)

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
        columns = []
        if self.rank_details:
            # Memory-mapped model tables can fault during forward, after data loading.
            usage = resource.getrusage(resource.RUSAGE_SELF)
            detail = dict(
                self.batch,
                major_faults=usage.ru_majflt - self.usage.ru_majflt,
                input_blocks=usage.ru_inblock - self.usage.ru_inblock,
            )
            if self.cuda:
                memory = torch.cuda.memory_stats(args.device)
                detail.update(
                    allocated_mib=memory.get("allocated_bytes.all.current", 0) // 2**20,
                    reserved_mib=memory.get("reserved_bytes.all.current", 0) // 2**20,
                    alloc_retries=memory.get("num_alloc_retries", 0),
                    ooms=memory.get("num_ooms", 0),
                )
            columns = [*names, *detail]
            times.extend(detail.values())
        result = _rank_metrics(times, args.device, step=getattr(state, "global_step", None), columns=columns)
        if result is not None:
            seconds, ranks = result
            logs.update(zip(names, seconds))
            logs["data_wait_rank"] = ranks[1]
            if self.background is not None:
                logs["encode_rank"] = ranks[names.index("encode_s")]


def attach_step_timing(trainer, loader):
    if os.getenv("WM_STEP_TIMING", "1").lower() in {"0", "false"}:
        return
    if not hasattr(trainer, "_wm_timing"):
        trainer._wm_timing = StepTiming(trainer)
        # Populate the same logs before the JSONL, console and SwanLab callbacks run.
        trainer.callback_handler.callbacks.insert(0, trainer._wm_timing)
    # Swift rebuilds the loader when resuming from a checkpoint.
    trainer._wm_timing.background = getattr(loader, "batch_times", None)
