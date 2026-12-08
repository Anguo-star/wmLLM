"""Safe msgpack + NumPy binary codec wire-compatible with OpenPI / starVLA / LaWAM.

Serializes contiguous NumPy arrays and scalars without pickle fallback so untrusted
or cross-environment payloads cannot trigger arbitrary code execution.
"""

from __future__ import annotations

import functools
from typing import Any

import msgpack
import numpy as np


def pack_array(obj: Any) -> Any:
    """Encode NumPy ndarrays and scalars into compact msgpack-compatible mappings."""
    if isinstance(obj, np.ndarray | np.generic) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported NumPy dtype for msgpack transport: {obj.dtype}")

    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return {
            b"__ndarray__": True,
            b"data": arr.tobytes(),
            b"dtype": arr.dtype.str,
            b"shape": arr.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack serializable")


def unpack_array(obj: Any) -> Any:
    """Reconstruct NumPy ndarrays and scalars from byte-keyed or string-keyed dicts."""
    if not isinstance(obj, dict):
        return obj

    if b"__ndarray__" in obj:
        return np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"dtype"])).reshape(
            obj[b"shape"]
        ).copy()
    if "__ndarray__" in obj:
        return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(
            obj["shape"]
        ).copy()

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    if "__npgeneric__" in obj:
        return np.dtype(obj["dtype"]).type(obj["data"])

    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array, use_bin_type=True)
packb = functools.partial(msgpack.packb, default=pack_array, use_bin_type=True)

Unpacker = functools.partial(msgpack.Unpacker, object_hook=unpack_array, raw=False)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array, raw=False)
