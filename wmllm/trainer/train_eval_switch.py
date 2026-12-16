"""Suspend distributed training while node-local services evaluate a checkpoint."""

import os
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta

from functools import partial

import torch
from torch import distributed as dist

from wmllm.eval.serving import node_replica, run_checkpoint


def create_eval_group():
    """Use CPU collectives while inference owns the training GPUs."""
    if dist.is_initialized():
        return dist.new_group(backend="gloo", timeout=timedelta(days=1))
    return None


def _on_all_ranks(action, group, phase):
    """Finish the local action, then share every result or fail on every rank."""
    try:
        report = action(), None
    except Exception as exc:
        report = None, f"{phase} on rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, report, group=group)
    for _, error in reports:
        if error:
            raise RuntimeError(f"Training-time evaluation failed: {error}")
    return [value for value, _ in reports]


def on_rank_zero(action, group, phase):
    """Run once and propagate the result or error to every training rank."""
    if group is None:
        return action()
    return _on_all_ranks(lambda: action() if dist.get_rank() == 0 else None, group, phase)[0]


@contextmanager
def _across_ranks(context, group, enter_phase, exit_phase):
    stack = ExitStack()
    try:
        yield _on_all_ranks(lambda: stack.enter_context(context), group, enter_phase)
    finally:
        _on_all_ranks(stack.close, group, exit_phase)


def run_evaluation(evaluate, *, training_pause, group, replica=None):
    """Restore all training ranks after rank zero has collected the benchmark results."""
    if group is None:
        with training_pause:
            if replica is None:
                return evaluate()
            with replica as endpoint:
                return evaluate(replicas=[endpoint])
    with _across_ranks(training_pause, group, "offload", "restore"), ExitStack() as services:
        if replica is not None:
            endpoints = services.enter_context(_across_ranks(replica, group, "start inference", "stop inference"))
            endpoints = [endpoint for endpoint in endpoints if endpoint]

        score = evaluate if replica is None else partial(evaluate, replicas=endpoints)
        return on_rank_zero(score, group, "score")


def evaluate_training_checkpoint(model_dir, output_dir, tasks, group, *, training_pause, max_length,
                                 service=None, source_checkpoint=None):
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
    gpu = ",".join(devices[:local_size])
    multi_node = int(os.environ.get("WORLD_SIZE", 1)) > local_size
    replica = None
    if multi_node or service is not None:
        serve = service.active if service is not None else node_replica
        replica = (serve(model_dir, output_dir, gpu, max_length=max_length)
                   if int(os.environ.get("LOCAL_RANK", 0)) == 0 else nullcontext())
    scores = run_evaluation(
        partial(run_checkpoint, model_dir, output_dir, tasks, gpu=gpu, max_length=max_length,
                source_checkpoint=source_checkpoint),
        training_pause=training_pause,
        group=group, replica=replica,
    )
    return {f"eval_vqa_{name}": score for name, score in scores.items()}

