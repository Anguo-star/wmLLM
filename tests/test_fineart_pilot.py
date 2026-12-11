"""Causal labels and timestamp handling for the local review pool."""
from pathlib import Path
import sys

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/data'))
from build_fineart_pilot import active_subtask, nearest_frame, pick_indices


def test_active_subtask_never_exposes_future_schedule():
    entries = [{'style': 'subtask', 'content': 'pick', 'timestamp': 2.0},
               {'style': 'subtask', 'content': 'place', 'timestamp': 5.0},
               {'style': 'other', 'content': 'ignore', 'timestamp': 4.0}]
    assert active_subtask(entries, 1.9) is None
    assert active_subtask(entries, 4.99)['content'] == 'pick'
    assert active_subtask(entries, 5.0)['content'] == 'place'


def test_windows_leave_complete_future_and_reject_gaps():
    ts = np.arange(300) / 30
    indices = pick_indices(ts, 5, 30, 30)
    assert len(set(indices)) == 5
    assert all(0 <= i and i + 30 < len(ts) for i in indices)
    broken = ts.copy(); broken[150:] += 2
    with pytest.raises(ValueError, match='gap'):
        pick_indices(broken, 5, 30, 30)


def test_decode_uses_video_timestamp_and_rejects_missing_tail(tmp_path):
    path = tmp_path / 'frames.mp4'
    with av.open(str(path), 'w') as writer:
        stream = writer.add_stream('mpeg4', rate=30)
        stream.width, stream.height, stream.pix_fmt = 32, 32, 'yuv420p'
        for i in range(45):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 4, dtype=np.uint8), format='rgb24')
            for packet in stream.encode(frame): writer.mux(packet)
        for packet in stream.encode(): writer.mux(packet)
    with av.open(str(path)) as reader:
        frame, error = nearest_frame(reader, .8, .51 / 30)
        assert error < 1e-6
        assert frame.time == pytest.approx(.8)
        with pytest.raises(ValueError, match='No frame'):
            nearest_frame(reader, 3.0, .51 / 30)


def test_long_recording_accepts_float32_frame_grid_and_rejects_a_shift():
    from build_fineart_event_manifest import regular_frame_times

    times = (np.arange(10_000) / 30).astype(np.float32).astype(np.float64)
    assert regular_frame_times(times, 30, np.float32)
    times[8_000:] += 1 / 30
    assert not regular_frame_times(times, 30, np.float32)
