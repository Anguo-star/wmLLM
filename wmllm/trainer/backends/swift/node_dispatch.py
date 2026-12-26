"""Distribute Swift streams without changing the samples in each optimizer step."""

import heapq
import os
import pickle
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
from functools import lru_cache
from itertools import islice
from time import perf_counter

import torch
import torch.distributed as dist
from swift.dataloader import DataLoaderDispatcher
from swift.utils import to_device

from wmllm.dataset.materialize import prefetch, submit_images


def node_size(group_by_length=False):
    """Single-node data parallelism only needs this dispatcher for length grouping."""
    enabled = os.environ.get("WM_NODE_DISPATCH", "1").lower() not in {"0", "false"}
    if not enabled or os.environ.get("TRAIN_BACKEND", "swift") != "swift":
        return None
    world = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
    if world == 1 or (local == world and not group_by_length):
        return None
    return local if 0 < local <= world and world % local == 0 else None


@lru_cache(maxsize=1)
def _data_group(world):
    # Keep CPU prefetch separate from training and evaluation collectives.
    return dist.new_group(backend="gloo", timeout=timedelta(days=1))


def _scatter_rows(source, pending, width, rounds, group, times):
    chunks = None
    if dist.get_rank(group) == 0:
        start = perf_counter()
        size = dist.get_world_size(group)
        try:
            pending.extend(islice(source, width * size * rounds - len(pending)))
            complete = len(pending) // (width * size)
            if not complete:
                chunks = [None] * size  # Drop only an incomplete global microbatch, as Swift does.
            else:
                count = complete * width
                chunks = [pending[i:i + count] for i in range(0, size * count, count)]
        except Exception as exc:  # noqa: BLE001 - report sampler errors to every rank before raising
            chunks = [f"{type(exc).__name__}: {exc}"] * size
        times["sample_wait_s"] += perf_counter() - start
    received = [None]
    start = perf_counter()
    dist.scatter_object_list(received, chunks, src=0, group=group)
    if chunks is not None:
        times["dispatch_s"] += perf_counter() - start
    if isinstance(received[0], str):
        raise RuntimeError(f"Sampling failed: {received[0]}")  # noqa: TRY004 - remote failure message
    return received[0]


def _batch_order(rows, width, padding_free):
    """Padded groups minimize padding. Concatenated groups balance total tokens at fixed cardinality."""
    order = sorted(rows, key=lambda row: row[0], reverse=True)
    if not padding_free or width == 1:
        return order
    # Every rank computes the same routing from metadata, with no extra collective.
    groups = [[] for _ in range(len(order) // width)]
    available = [(0, i) for i in range(len(groups))]
    for row in order:
        tokens, i = heapq.heappop(available)
        groups[i].append(row)
        if len(groups[i]) < width:
            heapq.heappush(available, (tokens + row[0], i))
    # Adjacent groups run in the same synchronization round.
    groups.sort(key=lambda group: sum(r[0] for r in group), reverse=True)
    return [row for group in groups for row in group]


def _length_batches(samples, width, group, padding_free=False):
    """Sort one update globally. Share only lengths and byte counts, then send each row to its owner."""
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    metadata = [None] * world
    dist.all_gather_object(metadata, [(length, len(data)) for length, data in samples], group=group)
    entries = [(length, src, i, size) for src, rows in enumerate(metadata)
               for i, (length, size) in enumerate(rows)]
    order = _batch_order(entries, width, padding_free)

    incoming, transfers = [], []
    for slot, (_, src, i, size) in enumerate(order):
        dst = slot // width % world
        if src == dst == rank:
            incoming.append(samples[i][1])
        elif src == rank:
            data = torch.frombuffer(samples[i][1], dtype=torch.uint8)
            transfers.append(dist.isend(data, dst, group=group, tag=slot))
        elif dst == rank:
            incoming.append(bytearray(size))
            data = torch.frombuffer(incoming[-1], dtype=torch.uint8)
            transfers.append(dist.irecv(data, src, group=group, tag=slot))
    for transfer in transfers:
        transfer.wait()
    for start in range(0, len(incoming), width):
        yield [pickle.loads(data) for data in incoming[start:start + width]]


def _check_ranks(group, error, rejected=()):
    retry = torch.tensor(int(bool(rejected or error)), device="cpu")
    dist.all_reduce(retry, group=group)
    if not retry.item():
        return set()
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, (rejected, error), group=group)
    for _, failure in reports:
        if failure:
            raise RuntimeError(f"Node encoding failed: {failure}")
    return {i for indices, _ in reports for i in indices}


class NodeDispatcher(DataLoaderDispatcher):
    """One global sampler. Each rank prefetches, encodes and collates its own rows on CPU."""

    position = None

    def __init__(self, loader, local, depth, *, group_steps=None, padding_free=False):
        super().__init__(loader.base_dataloader, loader.device, loader.skip_batches)
        self.depth = depth
        self.group_by_length = group_steps is not None
        self.padding_free = padding_free
        self.rounds = group_steps or 1
        self.batch_times = Counter()
        self.cpu_group = _data_group(dist.group.WORLD)
        if self.rank == 0:
            print(f"[wm-data] node dispatch: {self.world_size // local} nodes x {local} ranks, "
                  f"local encoding, prefetch={depth} rounds, group_by_length={self.group_by_length}, "
                  f"padding_free={padding_free}", flush=True)

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        raw, _, _ = self.base_dataloader.dataset._wm_stream
        if hasattr(raw, "set_epoch"):
            raw.set_epoch(epoch)

    def _batches(self, files):
        reader = self.base_dataloader
        raw, encode, _ = reader.dataset._wm_stream
        window = reader.batch_size * self.world_size * self.depth
        position = committed = None

        def samples():
            nonlocal position
            snapshot = getattr(raw, "state_dict", lambda: None)
            for row, position in prefetch(((row, snapshot()) for row in raw), window):
                yield row

        source = enumerate(samples()) if self.rank == 0 else None
        pending, cache = [], {}
        times = Counter()
        while rows := _scatter_rows(source, pending, reader.batch_size, self.rounds, self.cpu_group, times):
            start = perf_counter()
            error, rejected = None, []
            try:
                reads = [(i, submit_images(row, files)) for i, row in rows if i not in cache]
                for i, collect in reads:
                    sample = encode(collect())
                    if sample is None:
                        rejected.append(i)
                    else:
                        cache[i] = sample
                if not rejected:
                    # Swift pops image fields. Keep cached rows intact until all ranks accept the step.
                    local = [cache[i] for i, _ in rows]
                    if self.group_by_length:
                        payloads = [(len(row["input_ids"]), bytearray(pickle.dumps(row, protocol=5))) for row in local]
                    else:
                        batches = [reader.collate_fn([row.copy() for row in local])]
            except Exception:  # noqa: BLE001 - propagate failures through the next collective
                error = f"rank {self.rank} {traceback.format_exc()}"

            times["encode_s"] += perf_counter() - start
            skipped = _check_ranks(self.cpu_group, error, rejected)
            if skipped:
                # Drop filtered rows globally and refill in order, retaining unaffected encodings.
                pending = [(i, row) for i, row in pending if i not in skipped]
                continue

            if self.group_by_length:
                start = perf_counter()
                try:
                    groups = _length_batches(payloads, reader.batch_size, self.cpu_group, self.padding_free)
                    batches = [reader.collate_fn(group) for group in groups]
                except Exception:  # noqa: BLE001 - all ranks must reach the error check
                    error = f"rank {self.rank} {traceback.format_exc()}"
                _check_ranks(self.cpu_group, error)
                times["dispatch_s"] += perf_counter() - start

            pending.clear()
            cache.clear()
            for index, batch in enumerate(batches, 1):
                # Checkpoints only own a position after the last microbatch of the update.
                if index == len(batches):
                    committed = position
                yield batch, times, committed
                times = Counter()

    def __iter__(self):
        # Never run collectives in forked DataLoader workers.
        _, _, workers = self.base_dataloader.dataset._wm_stream
        # Drain queued collectives before shutting down their image readers.
        with (
            ThreadPoolExecutor(max_workers=workers) as files,
            closing(prefetch(self._batches(files), self.depth)) as batches,
        ):
            for batch, times, position in islice(batches, self.skip_batches, None):
                self.position = position
                self.batch_times.update(times)
                yield to_device(batch, self.device) if self.device else batch
