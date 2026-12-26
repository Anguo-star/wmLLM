"""Read-only discovery, separate configuration roots and trusted state loading."""

import hashlib
import io
import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from .availability import ROOT, runtime
from .types import require

SOURCES = json.loads((ROOT / "environments/sim/benchmark-sources.json").read_text())
LOCAL = ROOT.parent / "sparse_world_model_lawam/audit_outputs"


def locations(target):
    info = SOURCES[target]
    name = info["name"]
    root = runtime() / "simulators" / name
    local = LOCAL / info["local"]
    source = Path(os.getenv("WM_" + name.upper().replace("-", "_") + "_DIR") or local)
    base = runtime() / "envs" / (name + "-py310")
    assets = runtime() / "assets/libero-plus" if target == "plus" else root / "libero/libero/assets"
    return SimpleNamespace(
        target=target,
        info=info,
        root=root,
        local=source,
        base=base,
        python=base / "bin/python",
        config=base / "libero-config",
        assets=assets,
        lib=root / "libero/libero",
    )


def discover_archive():
    candidates = (
        [Path(os.environ["WM_LIBERO_PLUS_ZIP"])]
        if os.getenv("WM_LIBERO_PLUS_ZIP")
        else [
            runtime() / "offline/libero-plus/assets.zip",
            locations("plus").local.parent / "hf_downloads/assets.zip",
            LOCAL / SOURCES["plus"]["local"] / "../hf_downloads/assets.zip",
        ]
    )
    return next((p for p in candidates if p.is_file()), candidates[0])


def manifest_hash(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=2)
def trusted_states(config, expected):
    manifest = json.loads((config / "states.json").read_text())
    require(manifest_hash(manifest) == expected, "初始状态清单校验失败")
    return manifest


def load_state(paths, filename):
    """Never relax torch.load globally. Hash and decode exactly the same bytes."""
    import torch

    file = Path(filename).resolve(strict=True)
    lib_root = paths.lib.resolve()
    require(
        file.suffix == ".pruned_init" and file.is_relative_to(lib_root / "init_files"),
        "初始状态路径无效",
    )
    key = str(file.relative_to(lib_root))
    states = trusted_states(paths.config, paths.info["states"])
    data = file.read_bytes()
    require(hashlib.sha256(data).hexdigest() == states.get(key), "初始状态校验失败")
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
