"""Schedule evaluation at Swift SFT boundaries and suspend Megatron training state."""

import json
import os
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter

import torch
from swift.megatron.callbacks.base import MegatronCallback
from swift.megatron.pipelines.train.sft import MegatronSft
from swift.megatron.trainers.utils import (
    load_megatron_model_to_gpu,
    load_megatron_optimizer,
    offload_megatron_model_to_cpu,
    offload_megatron_optimizer,
)

from wmllm.eval.resident_inference import training_inference_service
from wmllm.trainer import eval_benchmarks as bench
from wmllm.trainer.checkpoints import has_model_weights
from wmllm.trainer.train_eval_switch import (
    create_eval_group,
    evaluate_training_checkpoint,
    on_rank_zero,
)


def _timed_transfer(label, fn, value):
    started = perf_counter()
    fn(value)
    torch.cuda.synchronize()
    if int(os.environ.get("RANK", "0")) == 0:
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


def evaluate_checkpoint(model_dir, version_dir, tasks, group, trainer=None, *, max_length=None, service=None, plan=None):
    step = trainer.state.iteration if trainer is not None else 0
    if plan is not None:
        return bench.evaluate(
            plan, tasks, step=step, model_dir=Path(model_dir), version_dir=Path(version_dir),
            source_checkpoint=Path(model_dir), group=group, service=service,
            training_pause=offloaded_training_state(trainer),
            max_length=trainer.args.max_length if trainer is not None else max_length,
        )
    return evaluate_training_checkpoint(
        model_dir, Path(version_dir) / "benchmarks" / f"step-{step}", tasks, group, service=service,
        training_pause=offloaded_training_state(trainer),
        max_length=trainer.args.max_length if trainer is not None else max_length,
    )


class BenchmarkCallback(MegatronCallback):
    def __init__(self, trainer, tasks, interval, group, initial_scores, service=None, plan=None):
        super().__init__(trainer)
        self.service = service
        self.tasks = tasks
        self.interval = interval
        self.group = group
        self.initial_scores = initial_scores
        self.plan = plan
        self.schedule = bench.BenchmarkSchedule(plan) if plan is not None else None
        self.keep_last = False

    def on_train_begin(self):
        if self.initial_scores or (self.plan is None and self.initial_scores is not None):
            self.trainer.call_event("on_log", logs=self.initial_scores)

    def on_step_end(self):
        if self._scheduled()[0] is not None:
            self._reserve_checkpoint()
            self.state.should_save = True

    def _reserve_checkpoint(self):
        # Megatron rotates before on_save. Keep room for both best and current weights.
        if (self.plan is not None and getattr(self.args, "save_total_limit", None) == 1
                and getattr(self.state, "best_model_checkpoint", None)):
            self.args.save_total_limit = 2
            self.keep_last = True

    def _restore_limit(self):
        if self.keep_last:
            self.args.save_total_limit = 1
            self.keep_last = False

    def _scheduled(self):
        step = self.state.iteration
        if self.schedule:
            return self.schedule.pending(step, self.args.train_iters, getattr(self.state, "should_training_stop", False))
        if bench.legacy_due(step, self.args.train_iters, self.interval):
            return self.tasks, False
        return None, False

    def _handoff(self, checkpoint, tasks):
        self.schedule.handoff(self.args.output_dir, self.state.iteration, checkpoint, checkpoint, self.group, tasks)

    def on_save(self, output_dir):
        self._restore_limit()
        tasks, final = self._scheduled()
        if tasks is None:
            return
        if final:
            self._handoff(output_dir, tasks)
            return
        metrics = evaluate_checkpoint(output_dir, self.args.output_dir, tasks, self.group, self.trainer,
                                      service=self.service, plan=self.plan)
        if self.schedule:
            self.schedule.record_scores(self.state.iteration, tasks, metrics)
        if metrics or self.plan is None:
            self.trainer.call_event("on_log", logs=metrics)

    def on_train_end(self):
        if self.schedule:
            tasks, final = self.schedule.pending(self.state.iteration, self.args.train_iters, stopping=True)
            if not final:
                return
            checkpoint = Path(self.args.output_dir) / f"checkpoint-{self.state.iteration}"
            if tasks and not on_rank_zero(lambda: has_model_weights(checkpoint), self.group, "check final weights"):
                self._reserve_checkpoint()
                try:
                    self.trainer.save_checkpoint()
                finally:
                    self._restore_limit()
            self._handoff(checkpoint, tasks)


def install():
    original = MegatronSft.prepare_trainer
    if getattr(original, "_wm_benchmarks", False):
        return

    original_run = MegatronSft.run

    @wraps(original_run)
    def run(pipeline):
        plan = bench.current_plan()
        reuse = any(t["interval"] for t in plan["periodic"]) if plan is not None else None
        with training_inference_service(active=reuse) as pipeline.eval_service:
            return original_run(pipeline)

    @wraps(original)
    def prepare_trainer(pipeline):
        args = pipeline.args
        plan = bench.current_plan()
        if plan is None:
            tasks = json.loads(os.environ["WM_VQA_TASKS"])
            interval = int(os.environ.get("EVALUATION_INTERVAL", "0"))
            before = os.environ.get("EVALUATION_BEFORE_TRAIN", "false").lower() == "true"
            needs_save = bool(interval) or os.getenv("EVALUATION_AFTER_TRAIN", "true").lower() == "true"
            if not before and not needs_save:
                return original(pipeline)
        else:
            tasks = bench.due_tasks(plan, 0, args.train_iters, baseline=True)
            before = bool(tasks)
            interval = 0
            needs_save = bench.final_recipe(plan) is not None
        if args.tuner_type != "full" or args.mcore_adapter:
            raise ValueError("Same-GPU benchmarks currently support full SFT weights")
        if needs_save and (args.async_save or not args.save_safetensors):
            raise ValueError("Checkpoint benchmarks require synchronous safetensors exports")
        group = create_eval_group()
        initial = None
        fresh_start = args.finetune and not args.mcore_model
        if before and fresh_start:
            # Distributed groups exist, but Megatron has not allocated training weights.
            initial = evaluate_checkpoint(args.model_dir, args.output_dir, tasks, group,
                                          max_length=args.max_length, service=pipeline.eval_service, plan=plan)
        trainer = original(pipeline)
        if before and not fresh_start:
            initial = evaluate_checkpoint(args.mcore_model or args.model_dir, args.output_dir, tasks, group,
                                          trainer, service=pipeline.eval_service, plan=plan)
        trainer.callbacks.append(BenchmarkCallback(trainer, tasks, interval, group, initial, pipeline.eval_service, plan))
        return trainer

    prepare_trainer._wm_benchmarks = True
    MegatronSft.run = run
    MegatronSft.prepare_trainer = prepare_trainer


if os.environ.get("WM_VQA_TASKS") or os.environ.get("WM_TRAIN_BENCHMARKS"):
    install()
