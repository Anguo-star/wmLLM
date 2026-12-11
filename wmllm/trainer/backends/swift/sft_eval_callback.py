"""Schedule evaluation at Swift SFT boundaries and suspend Megatron training state."""

from contextlib import ExitStack, contextmanager
from functools import wraps
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from swift.megatron.callbacks.base import MegatronCallback
from swift.megatron.pipelines.train.sft import MegatronSft
from swift.megatron.trainers.utils import (
    load_megatron_model_to_gpu, load_megatron_optimizer,
    offload_megatron_model_to_cpu, offload_megatron_optimizer,
)

from wmllm.eval.resident_inference import training_inference_service
from wmllm.trainer.train_eval_switch import create_eval_group, evaluate_training_checkpoint


def _timed_transfer(label, fn, value):
    started = perf_counter()
    fn(value)
    torch.cuda.synchronize()
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"[wm-eval] {label}: {perf_counter() - started:.3f}s", flush=True)


@contextmanager
def offloaded_training_state(trainer):
    if trainer is None:  # Step zero runs before the training model is allocated.
        yield
        return
    with ExitStack() as restore:
        torch.cuda.synchronize()
        restore.callback(torch.cuda.synchronize)
        restore.callback(_timed_transfer, "restore model", load_megatron_model_to_gpu, trainer.wrapped_models)
        _timed_transfer("offload model", offload_megatron_model_to_cpu, trainer.wrapped_models)
        restore.callback(_timed_transfer, "restore optimizer", load_megatron_optimizer, trainer.optimizer)
        _timed_transfer("offload optimizer", offload_megatron_optimizer, trainer.optimizer)
        yield


def evaluate_checkpoint(model_dir, output_dir, tasks, group, trainer=None, *, max_length=None, service=None):
    return evaluate_training_checkpoint(
        model_dir, output_dir, tasks, group, service=service, training_pause=offloaded_training_state(trainer),
        max_length=trainer.args.max_length if trainer is not None else max_length,
    )


class BenchmarkCallback(MegatronCallback):
    def __init__(self, trainer, tasks, interval, group, initial_scores, service=None):
        super().__init__(trainer)
        self.service = service
        self.tasks = tasks
        self.interval = interval
        self.group = group
        self.initial_scores = initial_scores

    def on_train_begin(self):
        if self.initial_scores is not None:
            self.trainer.call_event("on_log", logs=self.initial_scores)

    def on_step_end(self):
        if self.due():
            self.state.should_save = True

    def due(self):
        step = self.state.iteration
        return self.interval > 0 and (step % self.interval == 0 or step == self.args.train_iters)

    def on_save(self, output_dir):
        if self.due():
            result_dir = Path(self.args.output_dir) / "benchmarks" / f"step-{self.state.iteration}"
            metrics = evaluate_checkpoint(output_dir, result_dir, self.tasks, self.group, self.trainer, service=self.service)
            self.trainer.call_event("on_log", logs=metrics)


def install():
    original = MegatronSft.prepare_trainer
    if getattr(original, "_wm_benchmarks", False):
        return

    original_run = MegatronSft.run

    @wraps(original_run)
    def run(pipeline):
        with training_inference_service() as pipeline.eval_service:
            return original_run(pipeline)

    @wraps(original)
    def prepare_trainer(pipeline):
        args = pipeline.args
        tasks = json.loads(os.environ["WM_VQA_TASKS"])
        interval = int(os.environ.get("BENCHMARK_INTERVAL", args.save_steps or 0))
        before = os.environ.get("VAL_BEFORE_TRAIN", "true").lower() == "true"
        if not before and not interval:
            return original(pipeline)
        if args.tuner_type != "full" or args.mcore_adapter:
            raise ValueError("Same-GPU benchmarks currently support full SFT weights")
        if interval and (args.async_save or not args.save_safetensors):
            raise ValueError("Checkpoint benchmarks require synchronous safetensors exports")
        group = create_eval_group()
        results_dir = Path(args.output_dir) / "benchmarks"
        initial = None
        fresh_start = args.finetune and not args.mcore_model
        if before and fresh_start:
            # Distributed groups exist, but Megatron has not allocated training weights.
            initial = evaluate_checkpoint(args.model_dir, results_dir / "step-0", tasks, group, max_length=args.max_length, service=pipeline.eval_service)
        trainer = original(pipeline)
        if before and not fresh_start:
            result_dir = results_dir / f"step-{trainer.state.iteration}"
            initial = evaluate_checkpoint(args.mcore_model or args.model_dir, result_dir, tasks, group, trainer, service=pipeline.eval_service)
        trainer.callbacks.append(BenchmarkCallback(trainer, tasks, interval, group, initial, pipeline.eval_service))
        return trainer

    prepare_trainer._wm_benchmarks = True
    MegatronSft.run = run
    MegatronSft.prepare_trainer = prepare_trainer


if os.environ.get("WM_VQA_TASKS"):
    install()
