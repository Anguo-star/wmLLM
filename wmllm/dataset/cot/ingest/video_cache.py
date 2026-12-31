"""Batched native MP4 reads and replaceable, episode-local JPEG caches."""

from __future__ import annotations

import io
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZipInfo

from ..core.codec import canonical_json, sha256_hex
from ..core.contracts import require
from .media import decode_pts_batch, decode_pts_jpeg

# Shared across trajectories. Bound both the number of simultaneous camera
# streams and the compressed data held by an outstanding batch.
_CAMERAS = ThreadPoolExecutor(max_workers=16, thread_name_prefix="episode-video")
_BATCH = 128
_SEEK_GAP_S = 15


def prefetch(reader, frames):
    """Synthetic and non-video providers can still expose just reader(t)."""
    load = getattr(reader, "prefetch", None)
    if load is not None:
        load(frames)


class VideoReader:
    """Preserve the native one-frame API for non-batch and forward-only users."""

    def __init__(self, packet, cameras):
        self.cameras = cameras
        self.times = tuple(row["timestamp"] for row in packet.trajectory)
        self.tolerance = 0.99 / packet.fps
        self.episode = (packet.profile.source, packet.table, packet.episode)

    def check(self, t):
        require(type(t) is int and 0 <= t < len(self.times), "Frame out of range")

    def __call__(self, t):
        self.check(t)
        return {
            cam: decode_pts_jpeg(
                path,
                start + self.times[t],
                tolerance_s=self.tolerance,
                start_s=start,
                stop_s=stop,
            )
            for cam, (path, start, stop) in self.cameras.items()
        }

    def identity(self):
        sources = []
        for cam, (path, start, stop) in self.cameras.items():
            stat = path.stat()
            sources.append(
                (
                    cam,
                    str(path),
                    start,
                    str(stop),
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                )
            )
        return sha256_hex(
            canonical_json(
                [
                    "native-pts-jpeg92-v1",
                    self.episode,
                    self.times,
                    self.tolerance,
                    sources,
                ]
            )
        )

    def batches(self, indices):
        group = []
        for t in indices:
            if group and (
                len(group) >= _BATCH
                or self.times[t] - self.times[group[-1]] > _SEEK_GAP_S
            ):
                yield group
                group = []
            group.append(t)
        if group:
            yield group

    def decode(self, group):
        pending = {
            cam: _CAMERAS.submit(
                decode_pts_batch,
                path,
                [start + self.times[t] for t in group],
                self.tolerance,
                start_s=start,
                stop_s=stop,
            )
            for cam, (path, start, stop) in self.cameras.items()
        }
        return {cam: future.result() for cam, future in pending.items()}


class CachedVideo:
    """Immutable packs of native JPEGs. The independent pixel pins stay authoritative."""

    def __init__(self, source, directory, previous=None):
        self.source = source
        self.key = source.identity()
        self.lock = threading.Lock()
        self.index = {}
        self.loaded = OrderedDict()
        self.hits = self.reused = self.decoded = self.batches = 0
        self.directory = Path(directory) / self.key
        for root in (previous, directory):
            if root is None:
                continue
            base = Path(root) / self.key
            require(
                not base.parent.is_symlink() and not base.is_symlink(),
                "Linked frame cache",
            )
            for path in sorted(base.glob("*.zip")):
                require(not path.is_symlink(), "Linked frame pack")
                try:
                    with ZipFile(path) as z:
                        if z.comment != self.key.encode():
                            continue
                        frames = {
                            int(k.split("/")[0])
                            for k in z.namelist()
                            if k.endswith("/0.jpg")
                        }
                        if len(frames) <= _BATCH and all(
                            0 <= t < len(source.times) for t in frames
                        ):
                            self.index.update(dict.fromkeys(frames, path))
                except (BadZipFile, ValueError, FileNotFoundError):
                    # Incomplete caches are expendable. Never discard media pins.
                    continue

        self._existing = set(self.index)

    def verify_source(self):
        require(self.source.identity() == self.key, "Video changed during annotation")

    def _save(self, group):
        views = self.source.decode(group)
        self.verify_source()
        raw = io.BytesIO()
        with ZipFile(raw, "w") as archive:
            archive.comment = self.key.encode()
            for i, images in enumerate(views.values()):
                for t, jpeg in zip(group, images, strict=True):
                    # Fixed timestamps make a rebuilt pack replace its corrupted copy.
                    archive.writestr(ZipInfo(f"{t}/{i}.jpg"), jpeg)
        data = raw.getvalue()
        path = self.directory / (sha256_hex(data) + ".zip")
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(data)
            tmp_path.replace(path)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
        self._existing.difference_update(group)
        self.index.update(dict.fromkeys(group, path))
        self.decoded += len(group)
        self.batches += 1

    def prefetch(self, frames):
        with self.lock:
            self.verify_source()
            todo = set()
            for t in frames:
                self.source.check(t)
                if t not in self.index:
                    todo.add(t)
            for group in self.source.batches(sorted(todo)):
                self._save(group)

    def _read(self, path, t):
        if path not in self.loaded:
            require(not path.is_symlink(), "Linked frame pack")
            data = path.read_bytes()
            if sha256_hex(data) != path.stem:
                raise BadZipFile("Frame cache checksum mismatch")
            archive = ZipFile(io.BytesIO(data))
            if archive.comment != self.key.encode():
                raise BadZipFile("Wrong frame cache source")
            if len(self.loaded) >= 2:
                self.loaded.popitem(last=False)[1].close()
            self.loaded[path] = archive
        self.loaded.move_to_end(path)
        archive = self.loaded[path]
        return {
            cam: archive.read(f"{t}/{i}.jpg")
            for i, cam in enumerate(self.source.cameras)
        }

    def __call__(self, t):
        self.source.check(t)
        with self.lock:
            path = self.index.get(t)
            if path is not None:
                try:
                    result = self._read(path, t)
                except (BadZipFile, KeyError, FileNotFoundError):
                    # Rebuild only the affected pack. Its index never replaces the
                    # independent per-frame hashes checked by _PinnedViews.
                    group = sorted(k for k, p in self.index.items() if p == path)
                    if path in self.loaded:
                        self.loaded.pop(path).close()
                    self._save(group)
                else:
                    self.hits += 1
                    if t in self._existing:
                        self._existing.remove(t)
                        self.reused += 1
                    return result
            else:
                self._save([t])
            return self._read(self.index[t], t)
