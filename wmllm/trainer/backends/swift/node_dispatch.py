"""Keep Swift's global sample order and send unencoded rows directly to each rank."""

import os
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


def node_size():
    """Select ordinary multi-node Swift data parallelism. Leave single-node and Megatron alone."""
    enabled = os.environ.get("WM_NODE_DISPATCH", "1").lower() not in {"0", "false"}
    if not enabled or os.environ.get("TRAIN_BACKEND", "swift") != "swift":
        return None
    world = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    return local if 0 < local < world and world % local == 0 else None


@lru_cache(maxsize=1)
def _data_group(world):
    # Keep CPU prefetch separate from training and evaluation collectives.
    return dist.new_group(backend="gloo", timeout=timedelta(days=1))


def _scatter_rows(source, pending, width, group, times):
    chunks = None
    if dist.get_rank(group) == 0:
        start = perf_counter()
        size = dist.get_world_size(group)
        try:
            pending.extend(islice(source, width * size - len(pending)))
            if len(pending) < width * size:
                chunks = [None] * size  # Drop only an incomplete global microbatch, as Swift does.
            else:
                chunks = [pending[i:i + width] for i in range(0, len(pending), width)]
        except Exception as exc:
            chunks = [f"{type(exc).__name__}: {exc}"] * size
        times["sample_wait_s"] += perf_counter() - start
    received = [None]
    start = perf_counter()
    dist.scatter_object_list(received, chunks, src=0, group=group)
    if chunks is not None:
        times["dispatch_s"] += perf_counter() - start
    if isinstance(received[0], str):
        raise RuntimeError(f"Sampling failed: {received[0]}")
    return received[0]


class NodeDispatcher(DataLoaderDispatcher):
    """One global sampler. Each rank prefetches, encodes and collates its own rows on CPU."""

    position = None

    def __init__(self, loader, local, depth):
        super().__init__(loader.base_dataloader, loader.device, loader.skip_batches)
        self.depth = depth
        self.batch_times = Counter()
        self.cpu_group = _data_group(dist.group.WORLD)
        if self.rank == 0:
            print(f"[wm-data] node dispatch: {self.world_size // local} nodes x {local} ranks, "
                  f"local encoding, prefetch={depth} rounds", flush=True)

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        raw, _, _ = self.base_dataloader.dataset._wm_stream
        if hasattr(raw, "set_epoch"):
            raw.set_epoch(epoch)

    def _batches(self, files):
        reader = self.base_dataloader
        raw, encode, _ = reader.dataset._wm_stream
        window = reader.batch_size * self.world_size * self.depth
        position = None

        def samples():
            nonlocal position
            snapshot = getattr(raw, "state_dict", lambda: None)
            for row, position in prefetch(((row, snapshot()) for row in raw), window):
                yield row

        source = enumerate(samples()) if self.rank == 0 else None
        pending, cache = [], {}
        times = Counter()
        while rows := _scatter_rows(source, pending, reader.batch_size, self.cpu_group, times):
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
                    # Swift pops image fields. A rejection on another rank can reuse these samples.
                    batch = reader.collate_fn([cache[i].copy() for i, _ in rows])
            except Exception:
                error = f"rank {self.rank} {traceback.format_exc()}"

            times["encode_s"] += perf_counter() - start
            retry = torch.tensor(int(bool(rejected or error)), device="cpu")
            dist.all_reduce(retry, group=self.cpu_group)
            if not retry.item():
                pending.clear()
                cache.clear()
                yield batch, times, position
                times = Counter()
                continue

            reports = [None] * self.world_size
            dist.all_gather_object(reports, (rejected, error), group=self.cpu_group)
            for _, failure in reports:
                if failure:
                    raise RuntimeError(f"Node encoding failed: {failure}")
            skipped = {i for indices, _ in reports for i in indices}
            # Drop filtered rows globally and refill in order, retaining unaffected encodings.
            pending = [(i, row) for i, row in pending if i not in skipped]

    def __iter__(self):
        # Never run collectives in forked DataLoader workers.
        _, _, workers = self.base_dataloader.dataset._wm_stream
        with ThreadPoolExecutor(max_workers=workers) as files:
            # Drain queued collectives before shutting down their image readers.
            with closing(prefetch(self._batches(files), self.depth)) as batches:
                for batch, times, self.position in islice(batches, self.skip_batches, None):
                    self.batch_times.update(times)
                    yield to_device(batch, self.device) if self.device else batch
