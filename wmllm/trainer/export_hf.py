"""Export a completed Swift FSDP2 Qwen VL checkpoint on one CPU host, outside training."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from wmllm.trainer.checkpoints import has_model_weights, publish_hf


def _restore_model(model, directory):
    """Load only the model, preserving the training dtype and checking every key and shape."""
    import torch
    from torch.distributed.checkpoint import FileSystemReader, load

    reader = FileSystemReader(directory)
    metadata = reader.read_metadata().state_dict_metadata
    expected = model.state_dict()
    if set(metadata) != {f"model.{key}" for key in expected}:
        raise ValueError(f"FSDP weights do not match the base model in {directory}")
    weights = {}
    for key, param in expected.items():
        entry = metadata[f"model.{key}"]
        if entry.size != param.shape:
            raise ValueError(f"Unexpected shape for {key}: {entry.size} != {param.shape}")
        weights[key] = torch.empty(entry.size, dtype=entry.properties.dtype, device="cpu")
    load({"model": weights}, storage_reader=reader, no_dist=True)
    model.load_state_dict(weights, strict=True, assign=True)


def _export(base, directory, output):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    config = AutoConfig.from_pretrained(base, local_files_only=True)
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
    _restore_model(model, directory)

    # Swift uses the chat end token in the text config and retains the base stop token for generation.
    tokenizer = processor.tokenizer
    text = model.config.get_text_config()
    text.eos_token_id = tokenizer.eos_token_id
    text.pad_token_id = tokenizer.pad_token_id
    generation = model.generation_config
    stops = generation.eos_token_id
    stops = stops if isinstance(stops, list) else [stops]
    generation.eos_token_id = list(dict.fromkeys(i for i in [*stops, tokenizer.eos_token_id] if i is not None))
    model.save_pretrained(output, max_shard_size="5GB")
    processor.save_pretrained(output)
    # Swift also keeps the base preprocessor file for engines that read the legacy format.
    legacy = base / "preprocessor_config.json"
    if legacy.is_file():
        copyfile(legacy, output / legacy.name)


def _check_export(target):
    required = ("config.json", "tokenizer.json", "processor_config.json", "generation_config.json")
    if not has_model_weights(target) or not all((target / name).is_file() for name in required):
        raise ValueError(f"Incomplete HF export at {target}")


def export_checkpoint(checkpoint, model_dir=None):
    checkpoint = Path(checkpoint).resolve()
    target = checkpoint / "hf"
    if target.exists() or target.is_symlink():
        _check_export(target)
        return target

    launch = json.loads((checkpoint.parent / "wm_launch.json").read_text())
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if launch["backend"] != "swift" or checkpoint.name != f"checkpoint-{state['global_step']}":
        raise ValueError(f"Expected a completed Swift checkpoint at {checkpoint}")
    directory = checkpoint / "pytorch_model_fsdp_0"
    if not (directory / ".metadata").is_file():
        raise ValueError(f"Missing FSDP model metadata in {directory}")
    recorded = Path(launch["model_dir"])
    base = Path(model_dir) if model_dir else recorded
    if base.name != recorded.name or not (base / "config.json").is_file():
        raise ValueError(f"Set --model-dir to the local copy of {recorded}")
    with publish_hf(target) as output:
        _export(base, directory, output)
        _check_export(output)
    _check_export(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Training version's checkpoint-N directory")
    parser.add_argument("--model-dir", type=Path, help="Local base model directory if the mount changed")
    args = parser.parse_args()
    print(export_checkpoint(args.checkpoint, args.model_dir))


if __name__ == "__main__":
    main()
