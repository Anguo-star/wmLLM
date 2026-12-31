"""Offline checks with real MP4 streams, shared episode offsets and a synthetic model."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import av
import pytest
from test_cot_episode_m1_m2 import plan
from test_cot_episode_m3_m4 import Model
from test_cot_episode_m5_e2e import dataset

from wmllm.dataset.cot.core.contracts import thaw
from wmllm.dataset.cot.episode import EpisodeBatch, SnapshotConflict, _PinnedViews
from wmllm.dataset.cot.ingest import media, readers, video_cache
from wmllm.dataset.cot.ingest.video_cache import CachedVideo, VideoReader


def setup_video(root, source="fineart", n=12):
    record = dataset(root, source, length=n)
    packet = readers.load_episode_source(record, data_dir=root)
    return packet, readers.episode_view_reader(record, packet, root)


def test_bulk_decode_matches_previous_reader_and_preserves_order(tmp_path, monkeypatch):
    p, source = setup_video(tmp_path)
    expected = [source(t) for t in range(p.n)]
    frames = tmp_path / "frames"
    actual = CachedVideo(source, frames)
    opened = []
    original = av.open

    def record(path, *args, **kwargs):
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(av, "open", record)
    actual.prefetch([11, 5, *reversed(range(p.n)), 3])
    assert len(opened) == len(set(opened)) == len(p.profile.cameras) == 4
    assert actual.batches == 1 and actual.decoded == p.n
    for t in range(p.n):
        assert actual(t) == expected[t]
        assert tuple(actual(t)) == p.profile.cameras
    second = CachedVideo(source, frames)
    assert [second(t) for t in range(p.n)] == expected
    assert second.decoded == 0 and second.reused == p.n and len(opened) == 4
    assert actual.reused == 0
    prior = CachedVideo(source, tmp_path / "next", previous=frames)
    assert prior(5) == expected[5] and prior.decoded == 0
    for t in (-1, p.n, False):
        with pytest.raises(ValueError, match="out of range"):
            second.prefetch([t])


def test_no_future_frame_or_episode_leak(tmp_path):
    _, source = setup_video(tmp_path, "bridge")
    path, start, stop = next(iter(source.cameras.values()))
    assert start > 0
    for targets in (
        [start, start + 0.001, start + 0.198, stop - 0.1],
        [start + 0.1] * 2,
    ):
        assert media.decode_pts_batch(
            path, targets, 0.099, start_s=start, stop_s=stop
        ) == [
            media.decode_pts_jpeg(path, t, 0.099, start_s=start, stop_s=stop)
            for t in targets
        ]
    for t in (start - 0.01, start + 0.095, stop):
        with pytest.raises(ValueError, match="non-future"):
            media.decode_pts_batch(path, [t], 0.05, start_s=start, stop_s=stop)
    with pytest.raises(ValueError, match="non-future"):
        media.decode_pts_batch(
            path, [start + 0.2], 0.099, start_s=start, stop_s=round(start + 0.2, 6)
        )


def test_interleaved_requests_missing_only_and_invalidation(tmp_path, monkeypatch):
    p, source = setup_video(tmp_path)
    directory = tmp_path / "frames"
    cache = CachedVideo(source, directory)
    monkeypatch.setattr(video_cache, "_BATCH", 3)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(cache.prefetch, [range(p.n)] * 4))
    assert cache.decoded == p.n and cache.batches == 4
    assert cache(4) == source(4)
    monkeypatch.setattr(video_cache, "_SEEK_GAP_S", 0.3)
    assert list(source.batches([0, 1, 7, 8])) == [[0, 1], [7, 8]]
    # An updated timeline or a replaced source cannot reuse the old cache.
    rows = thaw(p.trajectory)
    rows[0]["timestamp"] += 0.01
    shifted = VideoReader(replace(p, trajectory=rows), source.cameras)
    assert not CachedVideo(shifted, directory).index
    path = next(iter(source.cameras.values()))[0]
    path.touch()
    with pytest.raises(ValueError, match="Video changed"):
        cache.prefetch([4])
    assert not CachedVideo(source, directory).index


def test_corruption_is_recoverable_but_pin_drift_is_not(tmp_path):
    p, source = setup_video(tmp_path)
    root = tmp_path / "case"
    root.mkdir()
    cache = CachedVideo(source, root / "frames")
    cache.prefetch([1, 3, 5])
    _PinnedViews(root, p, cache)(1)
    path = cache.index[1]
    raw = bytearray(path.read_bytes())
    raw[120] ^= 1
    path.write_bytes(raw)
    recovered = CachedVideo(source, root / "frames")
    assert recovered(1) == source(1)
    assert recovered.decoded == 3
    # The source and cache cannot silently replace an earlier pixel commitment.
    (root / "media/1.json").write_text("{}")
    with pytest.raises(SnapshotConflict, match="drift"):
        _PinnedViews(root, p, source)


def test_cache_paths_and_partial_decodes(tmp_path, monkeypatch):
    _, source = setup_video(tmp_path)
    linked = tmp_path / "link"
    linked.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Linked"):
        CachedVideo(source, linked)
    root = tmp_path / "frames"
    cache = CachedVideo(source, root)
    expected = next(iter(source.cameras.values()))[0]
    decode = video_cache.decode_pts_batch

    def fail(path, *args, **kwargs):
        if path == expected:
            raise ValueError("broken camera")
        return decode(path, *args, **kwargs)

    monkeypatch.setattr(video_cache, "decode_pts_batch", fail)
    with pytest.raises(ValueError, match="broken camera"):
        cache.prefetch(range(8))
    assert not cache.index and not list(root.rglob("*.zip"))


def test_legacy_pins_upgrade_and_resume_without_opening_video(tmp_path, monkeypatch):
    p, source = setup_video(tmp_path)
    run = tmp_path / "run"
    old = EpisodeBatch(run, Model(), "model")
    bundle = old.run(p, lambda t: source(t), plan=plan((0, p.n)))
    episode = bundle.directory.parent.parent
    assert not (episode / "frames").exists()
    model = Model()
    batch = EpisodeBatch(run, model, "model")
    assert batch.run(p, source, plan=plan((0, p.n))).digest == bundle.digest
    assert list((episode / "frames").rglob("*.zip"))
    assert not model.requests
    monkeypatch.setattr(av, "open", lambda *a, **k: pytest.fail("unexpected decode"))
    assert batch.run(p, source, plan=plan((0, p.n))).digest == bundle.digest
    assert not model.requests
    pins = json.loads((bundle.directory / "media.json").read_bytes())
    assert set(pins) == {path.stem for path in (episode / "media").glob("*.json")}
