"""Deliver one locally built 16K pack per DP rank, preserving Swift's document boundaries."""

import hashlib
import json
import os
from functools import partial
from pathlib import Path

from swift.dataloader import DataLoaderShard
from torch.utils.data import IterableDataset, get_worker_info
from transformers import TrainerCallback

from wmllm.dataset.spar_training import mixed_packs
from wmllm.dataset.spar_v5 import SparV5Source, v5_packs
from wmllm.dataset.spar_v6 import SparV6Source, v6_packs
from wmllm.dataset.spar_v7 import SparV7Source, v7_packs
from wmllm.protocols.robot_profile import ROOT


class PackedStream(IterableDataset):
    def __init__(self, source, shards, template):
        if not template.padding_free or template.max_length != 16384 or template.sequence_parallel_size != 1:
            raise ValueError("Packed SPAR requires padding_free, max_length=16384 and data parallelism")
        self.source, self.shards, self.template = source, shards, template
        self.rank, self.world, self.accumulation = 0, 1, 1
        self.skip = 0
        self.positions = {}
        self.training = False

    def __iter__(self):
        packs = v5_packs if isinstance(self.source, SparV5Source) else mixed_packs
        if isinstance(self.source, SparV6Source):
            packs = v6_packs
        elif isinstance(self.source, SparV7Source):
            packs = v7_packs
        # Swift's dataset preview expects a list of independent encoded documents.
        if not self.training:
            yield next(packs(self.source, self.shards, self.template, rank=0, world=1, worker=0,
                             workers=1, accumulation=1, cursor={}))
            return
        info = get_worker_info()
        workers = info.num_workers if info else 1
        first = self.skip + (info.id if info else 0)
        worker = first % workers
        cursor = self.positions.get(str(worker), {})
        stream = packs(self.source, self.shards, self.template, rank=self.rank, world=self.world,
                       worker=worker, workers=workers, accumulation=self.accumulation, cursor=cursor)
        saved = cursor.get("next_microstep", worker)
        if saved > first or (first - saved) % workers:
            raise ValueError("SPAR worker cursor does not match the resumed microstep")
        for _ in range(saved, first, workers):
            next(stream)
        for pack in stream:
            yield str(worker), json.dumps(cursor, separators=(",", ":")), pack


def _collate(collator, row):
    worker, position, docs = row
    return worker, position, collator(docs)


class _PackLoader(DataLoaderShard):
    def __iter__(self):
        for worker, position, batch in super().__iter__():
            self.dataset.positions[worker] = json.loads(position)
            yield batch


class _SavePositions(TrainerCallback):
    """Save consumed positions only. Worker prefetch may already be several packs ahead."""

    last_written = None

    def on_step_end(self, args, state, control, **kwargs):
        # Persist every rank's cursor before FSDP publishes its shards. A crash
        # after the optimizer save must not strand one rank replaying the data.
        if control.should_save and args.save_strategy == "steps":
            self._write(args, state)

    def on_save(self, args, state, control, **kwargs):
        # Other save strategies can decide to save after on_step_end.
        self._write(args, state)

    def _write(self, args, state):
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}" / self.name
        if path == self.last_written:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"key": self.key, "step": state.global_step, "positions": self.stream.positions}))
        temp.replace(path)
        self.last_written = path


def _reader_key(stream, workers):
    # A saved position includes partially packed documents. Changing their rendering
    # changes the pack boundaries, even when all the raw shard offsets still match.
    from wmllm.dataset import honey_packs, spar_dialogue, spar_training
    from wmllm.protocols import eef_delta

    tokenizer = getattr(stream.template, "tokenizer", None)
    identity = (os.getenv("WM_DATASET_SPECS"), stream.world, stream.accumulation, workers,
                [s["sha256"] for s in stream.shards], getattr(tokenizer, "name_or_path", None),
                getattr(tokenizer, "chat_template", None),
                tuple(os.getenv(name) for name in ("IMAGE_MAX_TOKEN_NUM", "IMAGE_MIN_TOKEN_NUM", "MAX_PIXELS")))
    digest = hashlib.sha256(repr(identity).encode())
    for module in (spar_dialogue, eef_delta, honey_packs, spar_training):
        digest.update(Path(module.__file__).read_bytes())
    for config in ("action/eef_delta_cm_rad_v1/prompt.yaml", "robots/spar.yaml", "robots/agibot.yaml"):
        digest.update((ROOT / config).read_bytes())
    return digest.hexdigest()


def _v5_reader_key(stream, workers):
    from wmllm.dataset import honey_packs, spar_training, spar_v5
    from wmllm.protocols import eef_delta, robot_profile
    from wmllm.protocols.eef_delta import fast

    tokenizer = getattr(stream.template, "tokenizer", None)
    identity = ("spar_v5", os.getenv("WM_DATASET_SPECS"), stream.source.seed,
                stream.world, stream.accumulation, workers,
                [s["sha256"] for s in stream.shards], getattr(tokenizer, "name_or_path", None),
                getattr(tokenizer, "chat_template", None),
                tuple(os.getenv(name) for name in ("IMAGE_MAX_TOKEN_NUM", "IMAGE_MIN_TOKEN_NUM", "MAX_PIXELS")))
    digest = hashlib.sha256(repr(identity).encode())
    for module in (spar_v5, fast, eef_delta, robot_profile, honey_packs, spar_training):
        digest.update(Path(module.__file__).read_bytes())
    for config in ("action/eef_delta_cm_rad_v2/prompt.yaml", "robots/spar.yaml", "robots/agibot.yaml"):
        digest.update((ROOT / config).read_bytes())
    return digest.hexdigest()


def _v6_reader_key(stream, workers):
    from wmllm.dataset import honey_vqa, spar_v6
    from wmllm.protocols import action_primitives
    from wmllm.protocols.eef_delta import rollout

    # V6 reuses V5 rendering, packing and template labels, including V5's prompt.
    digest = hashlib.sha256(_v5_reader_key(stream, workers).encode())
    source = stream.source
    digest.update(repr(("spar_v6", source.robot_permille, source.rollout_percent,
                        source.decontaminate_honey, source.honey)).encode())
    for module in (spar_v6, rollout, honey_vqa, action_primitives):
        digest.update(Path(module.__file__).read_bytes())
    digest.update((ROOT / "action/eef_delta_cm_rad_v3/prompt.yaml").read_bytes())
    if source.honey is not None and source.decontaminate_honey:
        digest.update(spar_v6.HASH_FILE.read_bytes())
    return digest.hexdigest()


def _v7_reader_key(stream, workers):
    from wmllm.api import protocol, types
    from wmllm.dataset import (
        fineart_fast,
        honey_vqa,
        spar_v6,
        spar_v7,
        spar_v7_adapters,
        split_files,
    )
    from wmllm.protocols import action_primitives
    from wmllm.protocols.eef_delta import rollout, unified

    # Include V5's shared prefix validation, prompt, label masking and manifest hashes.
    digest = hashlib.sha256(_v5_reader_key(stream, workers).encode())
    source = stream.source
    identity = ("spar_v7", source.permille, source.roots, source.umi_specs, source.chunk_percent,
                source.rollout_percent, source.max_actions, source.think_mode, source.decontaminate_honey)
    digest.update(repr(identity).encode())
    for module in (spar_v7, spar_v7_adapters, spar_v6, fineart_fast, split_files,
                   honey_vqa, action_primitives, protocol, types, rollout, unified):
        digest.update(Path(module.__file__).read_bytes())
    digest.update((ROOT / "action/eef_delta_cm_rad_v4/prompt.yaml").read_bytes())
    if source.honey is not None and source.decontaminate_honey:
        digest.update(spar_v6.HASH_FILE.read_bytes())
    return digest.hexdigest()


def packed_loader(trainer, skip_batches=0):
    stream = trainer.train_dataset
    args = trainer.args
    if trainer._train_batch_size != 1 or args.group_by_length or args.train_dataloader_shuffle:
        raise ValueError("Packed SPAR uses one pack per GPU, with no extra shuffle or length grouping")
    stream.rank, stream.world = args.process_index, args.world_size
    stream.accumulation = args.gradient_accumulation_steps
    stream.skip, stream.training = skip_batches, True
    callback = next((c for c in trainer.callback_handler.callbacks if isinstance(c, _SavePositions)), None)
    if callback is None:
        callback = _SavePositions()
        trainer.add_callback(callback)
    callback.stream = stream
    callback.name = f"spar-reader-{stream.rank}.json"
    reader_key = _v5_reader_key if isinstance(stream.source, SparV5Source) else _reader_key
    if isinstance(stream.source, SparV6Source):
        reader_key = _v6_reader_key
    elif isinstance(stream.source, SparV7Source):
        reader_key = _v7_reader_key
    callback.key = reader_key(stream, args.dataloader_num_workers)
    if skip_batches:
        step, remainder = divmod(skip_batches, stream.accumulation)
        root = getattr(args, "resume_from_checkpoint", None)
        folder = Path(root) if isinstance(root, (str, Path)) else Path(args.output_dir) / f"checkpoint-{step}"
        file = folder / callback.name
        if file.is_file():
            saved = json.loads(file.read_bytes())
            if remainder or saved["key"] != callback.key or saved["step"] != step:
                raise ValueError("SPAR checkpoint data, step or worker layout changed")
            stream.positions = saved["positions"]
        else:
            print(f"[wm-data] Missing {file}, replaying {skip_batches} packs for exact resume", flush=True)
    # Trainer fetches an entire accumulation window before its first forward.
    # Keep it on the host and let _prepare_inputs move one microbatch at a time.
    return _PackLoader(stream, device=None, batch_size=None,
                       collate_fn=partial(_collate, trainer.data_collator), num_workers=args.dataloader_num_workers,
                       pin_memory=args.dataloader_pin_memory, persistent_workers=args.dataloader_persistent_workers,
                       prefetch_factor=args.dataloader_prefetch_factor, **trainer._maybe_multiprocessing_context(args))
