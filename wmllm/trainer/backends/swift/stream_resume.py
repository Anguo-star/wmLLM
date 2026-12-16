"""Checkpoint the consumed Swift stream, never the head of its prefetch queue."""

import hashlib
import json
import os
from functools import partial

import torch.distributed as dist
from datasets import IterableDataset
from swift.dataloader import DataLoaderDispatcher
from transformers import TrainerCallback
from transformers.trainer_callback import ExportableState

from .node_dispatch import NodeDispatcher


class StreamCursor(TrainerCallback, ExportableState):
    """Transformers saves this alongside the optimizer step in trainer_state.json."""

    key = None
    loader = None

    def on_train_begin(self, args, state, control, **kwargs):
        # Older checkpoints predate this callback. Register its slot for the next save.
        state.stateful_callbacks.setdefault(type(self).__name__, {})

    def state(self):
        position = self.loader.position if self.loader else None
        return {"args": {}, "attributes": {"key": self.key, "position": position}}

    def restore(self, trainer, dataset):
        saved = trainer.state.stateful_callbacks.get(type(self).__name__, {}).get("attributes", {})
        expected = trainer.state.global_step * trainer.args.gradient_accumulation_steps
        match = self.loader.skip_batches == expected and saved.get("key") == self.key and bool(saved.get("position"))
        if isinstance(self.loader, NodeDispatcher):
            # Only rank zero reads the source. All ranks must skip the same number of rounds.
            decision = [match]
            dist.broadcast_object_list(decision, src=0, group=self.loader.cpu_group)
            match = decision[0]
        if match:
            self.loader.skip_batches = 0
            if self.loader.rank == 0:
                dataset.load_state_dict(saved["position"])
                print(f"[wm-data] Restored stream at step {trainer.state.global_step}", flush=True)
        elif self.loader.rank == 0:
            print("[wm-data] No matching stream cursor, using Swift batch replay", flush=True)


def _collate(dataset, collate, samples):
    # This runs inside the DataLoader worker, before the next batch is prefetched.
    return collate(samples), dataset.state_dict()


class _LocalDispatcher(DataLoaderDispatcher):
    position = None

    def _scatter_object_list(self, inputs):
        if inputs and inputs[0] is not None:
            self.position = inputs[-1][1]
            inputs = [batch for batch, _ in inputs]
        return super()._scatter_object_list(inputs)


def checkpoint_stream(trainer, loader):
    reader = loader.base_dataloader
    if isinstance(loader, NodeDispatcher):
        dataset = reader.dataset._wm_stream[0]
    elif type(loader) is DataLoaderDispatcher and reader.num_workers <= 1:
        dataset = reader.dataset
    else:
        return loader
    # HF cannot restore buffered shuffle contents or multiple independent worker cursors.
    if not isinstance(dataset, IterableDataset) or getattr(dataset, "_shuffling", None):
        return loader

    if not isinstance(loader, NodeDispatcher):
        reader.collate_fn = partial(_collate, dataset, reader.collate_fn)
        loader = _LocalDispatcher(reader, loader.device, loader.skip_batches)

    callbacks = trainer.callback_handler.callbacks
    cursor = next((c for c in callbacks if isinstance(c, StreamCursor)), None)
    if cursor is None:
        cursor = StreamCursor()
        trainer.add_callback(cursor)
    cursor.loader = loader
    batch = reader.batch_size * loader.world_size * trainer.args.gradient_accumulation_steps
    # Swift previews one sample on rank zero. Fingerprint a fresh view on every rank.
    initial = dataset.with_format(None).state_dict()
    config = [initial, os.getenv("WM_DATASET_SPECS"), trainer.template.max_length, batch]
    cursor.key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if loader.skip_batches:
        cursor.restore(trainer, dataset)
    return loader
