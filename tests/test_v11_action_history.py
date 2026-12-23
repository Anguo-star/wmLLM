"""V11 data alignment, EP group layout and final-weight evaluation contracts."""

import json
from pathlib import Path

import pytest
import yaml

from tools.data.build_action_history import (
    add_history,
    check_files,
    image_files,
    publish,
    rows,
    write_chats,
)
from wmllm.trainer import eval_benchmarks, sft

ROOT = Path(__file__).resolve().parents[1]
RECIPE = (
    ROOT / "configs/training/sft/fast_action/v11_qwen4_35b_a3b_fsdp2_ep_bf16_action_history_honey_vqa_num_loss.yaml"
)


def sample(umi=False, history=True):
    row = {
        "episode": 42,
        "segment": 1,
        "start": 30,
        "history_start": 14 if history else None,
        "history_knots": [16] if history else [],
        "validation": False,
    }
    if umi:
        row.update(table="table_003", row=50003)
        images = [
            f"../../hy_umi_events/images/table_003/1/50003_{view}.jpg"
            for view in ("high", "left_wrist", "right_wrist")
        ]
        views = "overview, left_camera, right_camera"
    else:
        images = [f"../../source/images/ep00042/f000030_cam_{view}.jpg" for view in ("left_wrist", "right_wrist")]
        views = "left_camera, right_camera"
    messages = [{"role": "system", "content": "IMAGES (attached every turn) previous turn (without images)."}]
    if history:
        messages.extend(
            [{"role": "user", "content": "before"}, {"role": "assistant", "content": "old action", "loss": False}]
        )
    messages.extend(
        [
            {"role": "user", "content": "<image>" * len(images) + f"now\n\nIMAGES: {views}."},
            {"role": "assistant", "content": "target"},
        ]
    )
    return row, {"images": images, "messages": messages}


@pytest.mark.parametrize("umi", [False, True])
def test_history_alignment_and_loss(umi):
    row, chat = sample(umi)
    before = json.loads(json.dumps(chat))
    record = add_history(row, chat)
    n = len(before["images"])
    assert record["images"][n:] == before["images"]
    assert record["images"][0] == (
        "../images/table_003/0/49987_high.jpg" if umi else "../images/ep00042/f000014_cam_left_wrist.jpg"
    )
    assert record["messages"][1]["content"].count("<image>") == n
    assert record["messages"][2:] == before["messages"][2:]
    assert "without images" not in record["messages"][0]["content"]
    row, chat = sample(umi, False)
    now = add_history(row, chat)
    assert len(now["images"]) == n and len(now["messages"]) == 3


def test_current_frame_and_replacement_path():
    row, chat = sample()
    row["start"] += 1
    with pytest.raises(ValueError, match="current frame"):
        add_history(row, chat)
    row, chat = sample(True, False)
    chat["images"] = [s.replace("../../hy_umi_events/", "../") for s in chat["images"]]
    assert add_history(row, chat)["images"][0].startswith("../../hy_umi_transitions/images/")


def test_reject_bad_timestamps_and_split_leakage(tmp_path):
    row, chat = sample()
    (tmp_path / "audit").mkdir()
    for folder, name in (("train", "train"), ("test", "validation")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{name}.jsonl").write_text(json.dumps(chat))
        (tmp_path / "audit" / f"{name}.jsonl").write_text(json.dumps(dict(row, validation=folder == "test")))
    with pytest.raises(ValueError, match="both splits"):
        write_chats(tmp_path, tmp_path / "out")
    for invalid in ({"history_start": 30}, {"history_start": 0}, {"history_knots": [1]}):
        (tmp_path / "audit/train.jsonl").write_text(json.dumps(dict(row, **invalid)))
        with pytest.raises(ValueError, match="history"):
            list(rows(tmp_path, "train", "train"))


def test_staged_manifests_reuse_existing_images(tmp_path):
    original = tmp_path / "fineart_transitions"
    dest = tmp_path / "fineart_history"
    (original / "audit").mkdir(parents=True)
    for folder, name, ep in (("train", "train", 42), ("test", "validation", 43)):
        row, chat = sample(history=folder == "train")
        row.update(episode=ep, validation=folder == "test")
        chat["images"] = [p.replace("ep00042", f"ep{ep:05d}") for p in chat["images"]]
        (original / folder).mkdir()
        (original / folder / f"{name}.jsonl").write_text(json.dumps(chat))
        (original / "audit" / f"{name}.jsonl").write_text(json.dumps(row))
    counts = write_chats(original, dest)
    assert not (dest / "train/train.jsonl").exists()
    for previous, n in ((False, 4), (True, 2)):
        paths = image_files(dest, previous)
        assert len(paths) == n
        with pytest.raises(FileNotFoundError):
            check_files(dest, paths, 1)
        for key in paths:
            path = dest / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"image")
        check_files(dest, paths, 2)
    publish(dest, counts)
    assert counts["train"] == {"samples": 1, "with_history": 1, "images": 4}
    assert counts["test"] == {"samples": 1, "with_history": 0, "images": 2}
    for path in (dest / "train/train.jsonl", dest / "test/validation.jsonl"):
        assert all((path.parent / image).is_file() for image in json.loads(path.read_text())["images"])


def launch(tmp_path, nodes, ep=None):
    data = yaml.safe_load(RECIPE.read_text())
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": {"num_experts": 256}})
    )
    data.update(model=str(tmp_path), resume=False)
    for name, sources in data["datasets"].items():
        if name == "read_workers":
            continue
        for source in sources:
            source["path"] = str(tmp_path)
    path = tmp_path / "sft.yaml"
    path.write_text(yaml.safe_dump(data))
    env = {"TRAIN_CONFIG": str(path), "NPROC_PER_NODE": "8", "NNODES": str(nodes), "CODE_DIR": str(ROOT)}
    _, args = sft.read_options([] if ep is None else [f"--EXPERT_MODEL_PARALLEL_SIZE={ep}"], env)
    _, _, command, record = sft.build_launch(env, args, output=tmp_path)
    assert record["parallel"] == {
        "ep": ep if ep is not None else 16, "sp_size": 1, "tp": 1, "pp": 1, "vpp": 1, "cp": 1, "etp": 1,
    }
    assert not {"WM_FSDP2_EP_SIZE","EXPERT_MODEL_PARALLEL_SIZE"}.intersection(record["environment"])
    return command, env


@pytest.mark.parametrize(
    "nodes,ep,expected,accum", [(6, None, 16, 4), (2, None, 16, 12), (1, 8, 8, 24), (1, 1, 1, 24)]
)
def test_ep_keeps_input_data_parallel(tmp_path, nodes, ep, expected, accum):
    command, env = launch(tmp_path, nodes, ep)
    assert int(env.get("WM_FSDP2_EP_SIZE", 1)) == expected
    assert not {"--expert_model_parallel_size", "--virtual_pipeline_model_parallel_size",
                "--tensor_model_parallel_size", "--pipeline_model_parallel_size", "--context_parallel_size",
                "--expert_tensor_parallel_size"}.intersection(command)
    assert any(arg.endswith("padded_grouped_mm.py") for arg in command) == (expected == 1)
    assert any(arg.endswith("fsdp2_expert_parallel.py") for arg in command) == (expected > 1)
    assert command[command.index("--gradient_accumulation_steps") + 1] == str(accum)
    assert "WM_FSDP2_EP_SIZE" not in eval_benchmarks._clean_env(env, {})
    plan = json.loads(env["WM_TRAIN_BENCHMARKS"])
    assert not plan["periodic"]
    assert {entry["task"] for entry in plan["after_train"]["tasks"]} == {
        "robotwin",
        "libero",
        "erqa",
        "cv-bench",
        "mmmu",
    }


@pytest.mark.parametrize("nodes,ep", [(1, None), (3, 3), (6, 32), (1, 0)])
def test_reject_invalid_ep_layout(tmp_path, nodes, ep):
    with pytest.raises(SystemExit):
        launch(tmp_path, nodes, ep)
