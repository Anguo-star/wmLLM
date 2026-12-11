"""Locate native training checkpoints across Swift's versioned output directories."""

import json
from pathlib import Path
import re


def _shards(directory):
    # PyTorch DCP publishes .metadata after its workers finish writing shards.
    return (directory / ".metadata").is_file() and any(directory.glob("*.distcp"))


def _model_weights(directory):
    for filename in ("model.safetensors", "pytorch_model.bin"):
        if (directory / filename).is_file():
            return True
        index = directory / (filename + ".index.json")
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            return bool(shards) and all((directory / shard).is_file() for shard in shards)
    return False


def _complete(directory, backend):
    try:
        if backend == "megatron":
            step = int((directory / "latest_checkpointed_iteration.txt").read_text())
            if not _shards(directory / f"iter_{step:07d}"):
                return False
            settings = directory / "args.json"
            saved = json.loads(settings.read_text()) if settings.is_file() else {}
            return not saved.get("no_save_optim") and (not saved.get("save_safetensors") or _model_weights(directory))
        state = json.loads((directory / "trainer_state.json").read_text())
        return (
            isinstance(state["global_step"], int) and (directory / "scheduler.pt").is_file()
            and (_shards(directory / "pytorch_model_fsdp_0") or (directory / "pytorch_model_fsdp.bin").is_file()
                 or _model_weights(directory))
            and (_shards(directory / "optimizer_0") or (directory / "optimizer.pt").is_file()
                 or (directory / "optimizer.bin").is_file())
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def resolve_checkpoint(resume, output, backend, model):
    if resume.lower() == "false":
        return None
    if resume.lower() not in {"auto", "true"}:
        path = Path(resume).expanduser().resolve()
        if not _complete(path, backend):
            raise ValueError(f"Expected a complete {backend} training checkpoint at {path}")
        return path

    versions = sorted((int(m[1]), path) for path in output.glob("v*-*")
                      if (m := re.fullmatch(r"v(\d+)-.+", path.name)))
    for directory in [*(path for _, path in reversed(versions)), output]:
        record = directory / "wm_launch.json"
        if record.is_file():
            try:
                metadata = json.loads(record.read_text())
                if metadata["backend"] != backend or Path(metadata["model_dir"]) != model:
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
        candidates = sorted((int(m[1]), path) for path in directory.glob("checkpoint-*")
                            if (m := re.fullmatch(r"checkpoint-(\d+)", path.name)))
        for _, path in reversed(candidates):
            if _complete(path, backend):
                return path
    return None
