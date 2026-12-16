"""Pause Swift's Transformers trainer and present one HF model to the evaluation service."""

import gc
import json
import os
from contextlib import ExitStack, contextmanager
from functools import wraps
from itertools import chain
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter

import torch
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves
from transformers import TrainerCallback
from swift.pipelines.train.sft import SwiftSft

from wmllm.eval.resident_inference import training_inference_service
from wmllm.trainer.checkpoints import has_adapter_weights, has_model_weights
from wmllm.trainer.train_eval_switch import create_eval_group, evaluate_training_checkpoint, on_rank_zero


def _export_hf(trainer, weights, target):
    # Publish a complete export with a relative link. The cloud mount rejects directory renames.
    with ExitStack() as cleanup:
        payload = Path(mkdtemp(prefix=".hf-", dir=target.parent))
        cleanup.callback(rmtree, payload)
        trainer._save(str(payload), state_dict=weights)
        try:
            target.symlink_to(payload.name, target_is_directory=True)
        except FileExistsError:
            if not target.is_dir():
                raise
        else:
            cleanup.pop_all()  # The checkpoint now owns the linked payload.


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
        self.tasks = json.loads(os.environ["WM_VQA_TASKS"])
        self.interval = int(os.environ.get("BENCHMARK_INTERVAL", trainer.args.save_steps or 0))
        self.group = create_eval_group()

    def due(self, state):
        return self.interval > 0 and (state.global_step % self.interval == 0 or state.global_step == state.max_steps)

    def _hf_target(self, checkpoint, files):
        """Resolve by saved format. Only rank zero touches the shared filesystem."""
        if checkpoint == self.base or ((checkpoint / "config.json").is_file() and has_model_weights(checkpoint)):
            return checkpoint, None
        if has_adapter_weights(checkpoint):
            parent = checkpoint if int(os.environ.get("NNODES", 1)) > 1 else None
            path = files.enter_context(TemporaryDirectory(prefix="wm-hf-", dir=parent))
            return Path(path), "lora"
        target = checkpoint / "hf"
        if target.is_dir():
            return target, None
        if self.trainer.is_fsdp_enabled:
            return target, "fsdp2"
        raise ValueError(f"No complete model or adapter weights in {checkpoint}")

    @contextmanager
    def _pause(self, checkpoint, target, export):
        trainer = self.trainer
        if export == "fsdp2":
            options = StateDictOptions(full_state_dict=True, cpu_offload=True)
            weights = get_model_state_dict(trainer.model_wrapped, options=options)
            if trainer.is_world_process_zero():
                _export_hf(trainer, weights, target)
            del weights

        with pause_training(trainer):
            if export == "lora" and trainer.is_world_process_zero():
                started = perf_counter()
                with torch.random.fork_rng(devices=[trainer.args.device]):
                    _merge_lora(trainer, self.base, checkpoint, target)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[wm-eval] Merged {checkpoint} into HF in {perf_counter() - started:.1f}s", flush=True)
            yield

    def evaluate(self, args, state, checkpoint):
        with ExitStack() as files:
            model_dir, export = on_rank_zero(lambda: self._hf_target(checkpoint, files), self.group, "resolve weights")
            scores = evaluate_training_checkpoint(
                model_dir, Path(args.output_dir) / "benchmarks" / f"step-{state.global_step}",
                self.tasks, self.group, service=self.service, max_length=self.max_length,
                training_pause=self._pause(checkpoint, model_dir, export),
                source_checkpoint=checkpoint,
            )
        self.trainer.log(scores)

    def on_train_begin(self, args, state, control, **kwargs):
        if os.environ.get("VAL_BEFORE_TRAIN", "true").lower() == "true":
            checkpoint = Path(args.resume_from_checkpoint) if args.resume_from_checkpoint else self.base
            self.evaluate(args, state, checkpoint)

    def on_step_end(self, args, state, control, **kwargs):
        if self.due(state):
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        if self.due(state):
            self.evaluate(args, state, Path(args.output_dir) / f"checkpoint-{state.global_step}")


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
        with training_inference_service() as service:
            trainer.add_callback(TransformersEvalCallback(trainer, pipeline.args, service))
            return original(pipeline, trainer)

    train._wm_benchmarks = True
    SwiftSft.train = train


if os.environ.get("WM_VQA_TASKS"):
    install()
