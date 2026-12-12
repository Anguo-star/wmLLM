"""Pause Swift FSDP2 at optimizer boundaries to score the current weights."""

import json
import os
from contextlib import ExitStack, contextmanager
from functools import wraps
from itertools import chain
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from time import perf_counter

import torch
from torch import distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_leaves
from transformers import TrainerCallback
from swift.pipelines.train.sft import SwiftSft

from wmllm.eval.resident_inference import training_inference_service
from wmllm.trainer.train_eval_switch import create_eval_group, evaluate_training_checkpoint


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


@contextmanager
def pause_fsdp2(trainer, export_dir=None):
    model = trainer.model_wrapped
    if export_dir is not None:
        weights = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if trainer.is_world_process_zero():
            _export_hf(trainer, weights, export_dir)
        del weights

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
            print(f"[wm-eval] Restored FSDP2 state in {perf_counter() - started:.1f}s", flush=True)


class FSDP2EvalCallback(TrainerCallback):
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

    def evaluate(self, args, state, checkpoint):
        # All ranks must enter the same state-dict collective, including on shared filesystems.
        route = [None]
        if self.trainer.is_world_process_zero():
            ready = checkpoint == self.base or (
                (checkpoint / "config.json").is_file() and any(checkpoint.glob("*.safetensors"))
            )
            model_dir = checkpoint if ready else checkpoint / "hf"
            route[0] = (model_dir, not ready and not model_dir.is_dir())
        if self.group is not None:
            dist.broadcast_object_list(route, src=0, group=self.group)
        checkpoint, needs_export = route[0]
        export_dir = checkpoint if needs_export else None
        scores = evaluate_training_checkpoint(
            checkpoint, Path(args.output_dir) / "benchmarks" / f"step-{state.global_step}",
            self.tasks, self.group, service=self.service, training_pause=pause_fsdp2(self.trainer, export_dir), max_length=self.max_length,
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
        plugin = trainer.accelerator.state.fsdp_plugin
        if plugin is None or plugin.fsdp_version != 2 or pipeline.args.tuner_type != "full":
            raise ValueError("Training benchmarks require full FSDP2 training.")
        with training_inference_service() as service:
            trainer.add_callback(FSDP2EvalCallback(trainer, pipeline.args, service))
            return original(pipeline, trainer)

    train._wm_benchmarks = True
    SwiftSft.train = train


if os.environ.get("WM_VQA_TASKS"):
    install()
