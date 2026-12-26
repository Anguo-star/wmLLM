"""Locate native training checkpoints across Swift's versioned output directories."""

import json
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp


def save_swanlab_run(output_dir):
    """Called once by the logging rank, after the native callback initializes SwanLab."""
    import swanlab

    run = swanlab.get_run()
    if run.mode == "online":
        try:
            (Path(output_dir) / "swanlab_run_id").write_text(run.id + "\n")
        except OSError as error:
            print(f"[wm-train] Could not save SwanLab run ID {run.id}: {error}")


def swanlab_run_id(checkpoint):
    """Resolve the experiment belonging to this training version, never the latest log."""
    version = checkpoint.parent
    saved = version / "swanlab_run_id"
    if saved.is_file():
        return saved.read_text().strip()

    # Older Megatron runs have a version-specific SwanLab log directory.
    logs = version.parent / "logs"
    archives = (logs / "swanlab" / version.name).glob("run-*/run-*.swanlab")
    ids = {path.stem.removeprefix("run-") for path in archives}
    if len(ids) == 1:
        return ids.pop()

    # Older FSDP2 runs share a log directory. Only inspect this version's launch log.
    launch = version / "wm_launch.json"
    if not launch.is_file():
        return None
    name = json.loads(launch.read_text()).get("console_log")
    if not name:
        return None
    console = logs / "console" / Path(name).name
    if console.is_file():
        with console.open(errors="replace") as lines:
            for line in lines:
                match = re.search(r"https://swanlab\.cn/@[^/\s]+/[^/\s]+/runs/([\w-]+)", line)
                if match:
                    return match[1]
    return None


def _shards(directory):
    # PyTorch DCP publishes .metadata after its workers finish writing shards.
    return (directory / ".metadata").is_file() and any(directory.glob("*.distcp"))


@contextmanager
def publish_hf(target):
    # Publish a complete export with a relative link. The cloud mount rejects directory renames.
    with ExitStack() as cleanup:
        payload = Path(mkdtemp(prefix=".hf-", dir=target.parent))
        cleanup.callback(rmtree, payload)
        yield payload
        try:
            target.symlink_to(payload.name, target_is_directory=True)
        except FileExistsError:
            if not target.is_dir():
                raise
        else:
            cleanup.pop_all()  # The checkpoint now owns the linked payload.


def has_adapter_weights(directory):
    return (directory / "adapter_config.json").is_file() and any(
        (directory / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
    )


def has_model_weights(directory):
    for filename in ("model.safetensors", "pytorch_model.bin"):
        if (directory / filename).is_file():
            return True
        index = directory / (filename + ".index.json")
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            return bool(shards) and all((directory / shard).is_file() for shard in shards)
    return False


def _complete(directory, backend, tuner_type):
    try:
        if backend == "megatron":
            step = int((directory / "latest_checkpointed_iteration.txt").read_text())
            if not _shards(directory / f"iter_{step:07d}"):
                return False
            settings = directory / "args.json"
            saved = json.loads(settings.read_text()) if settings.is_file() else {}
            return not saved.get("no_save_optim") and (not saved.get("save_safetensors") or has_model_weights(directory))
        state = json.loads((directory / "trainer_state.json").read_text())
        if tuner_type == "lora":
            weights = has_adapter_weights(directory)
        else:
            weights = (
                _shards(directory / "pytorch_model_fsdp_0")
                or (directory / "pytorch_model_fsdp.bin").is_file()
                or has_model_weights(directory)
            )
        return (
            isinstance(state["global_step"], int) and (directory / "scheduler.pt").is_file()
            and weights
            and (_shards(directory / "optimizer_0") or (directory / "optimizer.pt").is_file()
                 or (directory / "optimizer.bin").is_file())
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def resolve_checkpoint(resume, output, backend, model, tuner_type="full"):
    if resume.lower() == "false":
        return None
    if resume.lower() not in {"auto", "true"}:
        path = Path(resume).expanduser().resolve()
        if not _complete(path, backend, tuner_type):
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
            if _complete(path, backend, tuner_type):
                return path
    return None
