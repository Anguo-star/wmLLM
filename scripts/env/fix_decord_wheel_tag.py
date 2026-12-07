#!/usr/bin/env python3
"""Normalize Decord 0.6.0's known incorrect internal tag after a real codec probe.

Upstream wheel filename: decord-0.6.0-py3-none-manylinux2010_x86_64.whl
Upstream bug: https://github.com/dmlc/decord/issues/366
The binary is loaded via ctypes, not a CPython 3.6 extension. No code is patched.
"""
import base64
import csv
import hashlib
from importlib.metadata import distribution
import io
from pathlib import Path
import platform
import tempfile

import av
import decord
import numpy as np


def main():
    dist = distribution('decord')
    if dist.version != '0.6.0' or platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise RuntimeError('This repair is only verified for Decord 0.6.0 on Linux x86_64')
    with tempfile.TemporaryDirectory(prefix='wm-decord-') as tmp:
        video = Path(tmp) / 'probe.mp4'
        with av.open(str(video), mode='w') as container:
            stream = container.add_stream('libx264', rate=30)
            stream.width = stream.height = 32
            stream.pix_fmt = 'yuv420p'
            for value in [40, 160]:
                frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), value, dtype=np.uint8), format='rgb24')
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        reader = decord.VideoReader(str(video), ctx=decord.cpu(0), num_threads=1)
        assert len(reader) == 2 and reader[0].shape == (32, 32, 3)
        assert reader[1].asnumpy().mean() > reader[0].asnumpy().mean()
    entry = next(f for f in dist.files if str(f).endswith('.dist-info/WHEEL'))
    path = Path(dist.locate_file(entry))
    original = path.read_text()
    old = 'Tag: cp36-cp36m-manylinux2010_x86_64'
    new = 'Tag: py3-none-manylinux2010_x86_64'
    if new in original:
        print('Decord tag already normalized; two-frame H.264 decoding passed.')
        return
    if old not in original:
        raise RuntimeError(f'Unexpected WHEEL metadata; refusing to modify {path}')
    corrected = original.replace(old, new).encode()
    record = path.with_name('RECORD')
    rows = list(csv.reader(io.StringIO(record.read_text())))
    matched = False
    for row in rows:
        if row[0] == str(entry):
            row[1] = 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(corrected).digest()).rstrip(b'=').decode()
            row[2] = str(len(corrected))
            matched = True
    if not matched:
        raise RuntimeError('WHEEL entry missing from RECORD')
    path.write_bytes(corrected)
    with record.open('w', newline='') as handle:
        csv.writer(handle).writerows(rows)
    print('Decord H.264 decoding passed; normalized WHEEL tag and updated RECORD hash.')


if __name__ == '__main__':
    main()
