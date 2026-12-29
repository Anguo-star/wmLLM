"""Pause Swift's Transformers trainer and present one HF model to the evaluation service."""

import gc
import json
import os
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from swift.pipelines.train.sft import SwiftSft
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves
from transformers import TrainerCallback

from wmllm.eval.resident_inference import training_inference_service
from wmllm.trainer import eval_benchmarks as bench
from wmllm.trainer.checkpoints import has_adapter_weights, has_model_weights, publish_hf
from wmllm.trainer.train_eval_switch import (
    _across_ranks,
    create_eval_group,
    evaluate_training_checkpoint,
    on_rank_zero,
)


def _export_hf(trainer, weights, target):
    with publish_hf(target) as payload:
        trainer._save(str(payload), state_dict=weights)


def _merge_lora(trainer, base, adapter, target):
    from peft import PeftModel
    from swift.model import save_checkpoint

    # Merge a fresh copy. Merging into live BF16 weights and unmerging would round them twice.
    original = trainer.model.get_base_model()
    model = type(original).from_pretrained(
        base, dtype=original.dtype, device_map=trainer.args.device, use_kernels=False, local_files_only=True,
    )
    merged = PeftModel.from_pretrained(model, str(adapter), local_files_only=True).merge_and_unload()
    merged.model_dir = str(base)
    save_checkpoint(merged, trainer.template.processor, str(target),
                    additional_saved_files=trainer.model_meta.additional_saved_files)


@contextmanager
def pause_training(trainer):
    model = trainer.model_wrapped

    # FSDP and the optimizer retain views into the same backing storages. Restore
    # those storages in place so both keep their original DTensors and aliases.
    storages = {}
    for tensor in chain(model.parameters(), model.buffers(), tree_leaves(trainer.optimizer.state)):
        if isinstance(tensor, DTensor):
            tensor = tensor.to_local()
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            storage = tensor.untyped_storage()
            if storage.nbytes():
                storages[storage.data_ptr()] = storage
    backups = []
    torch.cuda.synchronize()
    started = perf_counter()
    try:
        for storage in storages.values():
            backup = storage.cpu()
            storage.resize_(0)
            backups.append((storage, backup))
        torch.cuda.empty_cache()
        if trainer.is_world_process_zero():
            gib = sum(backup.nbytes() for _, backup in backups) / 2**30
            print(f"[wm-eval] Offloaded {gib:.2f} GiB on rank 0 in {perf_counter() - started:.1f}s", flush=True)
        yield
    finally:
        started = perf_counter()
        for storage, backup in backups:
            storage.resize_(backup.nbytes())
            storage.copy_(backup)
        torch.cuda.synchronize()
        if trainer.is_world_process_zero():
            print(f"[wm-eval] Restored training state in {perf_counter() - started:.1f}s", flush=True)


class TransformersEvalCallback(TrainerCallback):
    def __init__(self, trainer, pipeline_args, service=None):
        self.service = service
        self.trainer = trainer
        self.base = Path(pipeline_args.model_dir)
        self.max_length = pipeline_args.max_length
        self.plan = bench.current_plan()
        if self.plan is None:
            self.tasks = json.loads(os.environ["WM_VQA_TASKS"])
            self.interval = int(os.environ.get("EVALUATION_INTERVAL", "0"))
        self.schedule = bench.BenchmarkSchedule(self.plan) if self.plan is not None else None
        self.best_strategy = None
        self.keep_last = False
        self.group = create_eval_group()

    def _scheduled(self, state, control):
        # Legacy [] means the default VQA suite. None means no evaluation at this step.
        if self.schedule:
            return self.schedule.pending(state.global_step, state.max_steps, getattr(control, "should_training_stop", False))
        if bench.legacy_due(state.global_step, state.max_steps, self.interval):
            return self.tasks, False
        return None, False

    def _hf_target(self, checkpoint, files, persistent=False):
        """Resolve by saved format. Only rank zero touches the shared filesystem."""
        if checkpoint == self.base or ((checkpoint / "config.json").is_file() and has_model_weights(checkpoint)):
            return checkpoint, None
        target = checkpoint / "hf"
        if persistent and target.is_dir():
            return target, None
        if has_adapter_weights(checkpoint):
            if persistent:
                return target, "lora"
            parent = checkpoint if int(os.environ.get("NNODES", "1")) > 1 else None
            path = files.enter_context(TemporaryDirectory(prefix="wm-hf-", dir=parent))
            return Path(path), "lora"
        if target.is_dir():
            return target, None
        if self.trainer.is_fsdp_enabled:
            if persistent:
                checkpoint.mkdir(parents=True, exist_ok=True)
            return target, "fsdp2"
        if persistent:
            # An early stop can skip the last native save. Save the live full model or adapter.
            self.trainer._save(str(checkpoint))
            return (target, "lora") if has_adapter_weights(checkpoint) else (checkpoint, None)
        raise ValueError(f"No complete model or adapter weights in {checkpoint}")

    @contextmanager
    def _pause(self, checkpoint, target, export, *, persistent=False, scoring=True):
        trainer = self.trainer
        if export == "fsdp2":
            options = StateDictOptions(full_state_dict=True, cpu_offload=True)
            weights = get_model_state_dict(trainer.model_wrapped, options=options)
            if trainer.is_world_process_zero():
                _export_hf(trainer, weights, target)
            del weights

        with pause_training(trainer) if scoring or export == "lora" else nullcontext():
            if export == "lora" and trainer.is_world_process_zero():
                started = perf_counter()
                output = publish_hf(target) if persistent else nullcontext(target)
                with torch.random.fork_rng(devices=[trainer.args.device]), output as payload:
                    _merge_lora(trainer, self.base, checkpoint, payload)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[wm-eval] Merged {checkpoint} into HF in {perf_counter() - started:.1f}s", flush=True)
            yield

    def evaluate(self, args, state, checkpoint, *, tasks=None, final=False):
        with ExitStack() as files:
            model_dir, export = on_rank_zero(
                lambda: self._hf_target(checkpoint, files, final), self.group, "resolve weights")
            version = Path(args.output_dir)
            pause = self._pause(checkpoint, model_dir, export, persistent=final, scoring=not final)
            scores = {}
            if self.plan is None:
                scores = evaluate_training_checkpoint(
                    model_dir, version / "benchmarks" / f"step-{state.global_step}",
                    self.tasks, self.group, service=self.service, max_length=self.max_length,
                    training_pause=pause, source_checkpoint=checkpoint,
                )
            elif not final:
                scores = bench.evaluate(
                    self.plan, tasks, step=state.global_step, model_dir=model_dir, version_dir=version,
                    source_checkpoint=checkpoint, group=self.group, service=self.service,
                    max_length=self.max_length, training_pause=pause,
                )
                self.schedule.record_scores(state.global_step, tasks, scores)
            elif export:
                # Export while FSDP communication and the live optimizer are still available.
                with _across_ranks(pause, self.group, "export", "restore") if self.group is not None else pause:
                    pass
            if final:
                self.schedule.handoff(version, state.global_step, model_dir, checkpoint, self.group, tasks)
        if scores or self.plan is None:
            self.trainer.log(scores)

    def on_train_begin(self, args, state, control, **kwargs):
        if self.plan is None:
            before = os.environ.get("EVALUATION_BEFORE_TRAIN", "false").lower() == "true"
            tasks = self.tasks
        else:
            tasks = bench.due_tasks(self.plan, state.global_step, state.max_steps, baseline=True)
            before = bool(tasks)
        if before:
            checkpoint = Path(args.resume_from_checkpoint) if args.resume_from_checkpoint else self.base
            self.evaluate(args, state, checkpoint, tasks=tasks)

    def on_step_end(self, args, state, control, **kwargs):
        if self._scheduled(state, control)[0] is not None:
            control.should_save = True

    def on_epoch_end(self, args, state, control, **kwargs):
        if (self.schedule and getattr(args, "save_strategy", None) == "epoch"
                and state.global_step in (self.schedule.scored_step, self.schedule.handoff_step) and state.global_step > 0):
            control.should_save = False

    def on_evaluate(self, args, state, control, **kwargs):
        # After validation Trainer overwrites should_save for "best", even on the final
        # step. Keep best-metric tracking, but let this scheduled save go through.
        if self.schedule and self._scheduled(state, control)[0]:
            control.should_save = True
            if getattr(args, "save_strategy", None) == "best":
                self.best_strategy = args.save_strategy
                args.save_strategy = "steps"

    def on_save(self, args, state, control, **kwargs):
        if self.best_strategy is not None:
            args.save_strategy = self.best_strategy
            self.best_strategy = None
        tasks, final = self._scheduled(state, control)
        if tasks is not None:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            self.evaluate(args, state, checkpoint, tasks=tasks, final=final)
            # Transformers may otherwise delete the exported final weights before on_train_end.
            best = getattr(state, "best_model_checkpoint", None)
            if final and best and Path(best) != checkpoint and args.save_total_limit == 1:
                args.save_total_limit = 2
                self.keep_last = True

    def on_train_end(self, args, state, control, **kwargs):
        if self.keep_last:
            args.save_total_limit = 1
        if self.schedule:
            tasks, final = self.schedule.pending(state.global_step, state.max_steps, stopping=True)
            if not final:
                return
            if not tasks:
                self.schedule.handoff(args.output_dir, state.global_step, None, None, self.group, tasks)
                return
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            self.evaluate(args, state, checkpoint, tasks=tasks, final=True)


def install():
    original = SwiftSft.train
    if getattr(original, "_wm_benchmarks", False):
        return

    @wraps(original)
    def train(pipeline, trainer):
        tuner = pipeline.args.tuner_type
        if trainer.is_fsdp_enabled and (tuner != "full" or trainer.accelerator.state.fsdp_plugin.fsdp_version != 2):
            raise ValueError("Sharded training benchmarks require full FSDP2 training.")
        if trainer.is_deepspeed_enabled or tuner not in {"full", "lora"}:
            raise ValueError("Training benchmarks support full SFT and LoRA without DeepSpeed.")
        plan = bench.current_plan()
        reuse = any(t["interval"] for t in plan["periodic"]) if plan is not None else None
        with training_inference_service(active=reuse) as service:
            trainer.add_callback(TransformersEvalCallback(trainer, pipeline.args, service))
            return original(pipeline, trainer)

    train._wm_benchmarks = True
    SwiftSft.train = train


if os.environ.get("WM_VQA_TASKS") or os.environ.get("WM_TRAIN_BENCHMARKS"):
    install()
