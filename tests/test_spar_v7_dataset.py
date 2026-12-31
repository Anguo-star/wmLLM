"""Calibrated V7 control labels, causal horizons and independent packed cursors."""

import gzip
import hashlib
import json
import math
import os
import random
import re
import subprocess
from collections import Counter
from concurrent.futures import as_completed
from copy import deepcopy
from io import BytesIO
from itertools import islice
from pathlib import Path
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation
from test_spar_v5 import CAMERAS, PLAN, _dialogue
from test_spar_v6 import binary_doc, png, window

from wmllm.dataset import DatasetSpec, SparV7Source, parse_datasets_config
from wmllm.dataset import spar_v7 as v7
from wmllm.dataset import spar_v7_adapters as adapters
from wmllm.dataset import spar_v7_sim as sim
from wmllm.protocols.eef_delta.unified import control_request, parse_unified_delta_reply
from wmllm.protocols.robot_profile import ARMS, SINGLE

ROOT = Path(__file__).resolve().parents[1]
CLOUD = Path("/opt/huawei/explorer-env/dataset/ag_data")
DATA = Path(os.environ.get("DATA_DIR", CLOUD / "data"))
MODELS = Path(os.environ.get("MODELS_DIR", CLOUD / "models"))
TRAIN = ROOT / "configs/training/sft/wm_fast"
FAMILIES = ("qwen3_5_9b", "qwen3_8_27b")
FAST_PERMILLE = {
    "spar": 405, "fineart": 290, "hy_umi": 225, "sim_calvin": 1,
    "sim_robocasa": 20, "sim_libero": 5, "sim_robodojo": 41, "honey": 13,
}


def _recipe(family):
    return TRAIN / f"v1_{family}_fsdp2_bf16_multisource.yaml"


def _runtime_recipe(family, tmp_path):
    path = _recipe(family)
    root = DATA / "processed/llm_wm"
    # Allow cloud regression runs during materialization without probing either active V1 tree.
    if os.getenv("WM_FAST_TEST_LEGACY") != "1" and all(
        (root / "wm_fast_v1" / name / "train/train.jsonl").is_file()
        for name in ("fineart_history", "hy_umi_history")
    ):
        return path
    recipe = yaml.safe_load(path.read_text())
    opts = recipe["datasets"]["train"][0]["options"]
    opts["fineart_root"] = str(root / "fineart_history")
    opts["hy_umi_root"] = str(root / "hy_umi_history")
    opts["use_strata_index"] = False
    copy = tmp_path / path.name
    copy.write_text(yaml.safe_dump(recipe, sort_keys=False))
    return copy


def _require_data():
    if not any((DATA / "SPAR-SFT-RoboDesk" / v / "index.json").is_file() for v in ("v7", "v6")):
        pytest.skip("Requires cloud SPAR shards")
    if not (MODELS / "Qwen/Qwen3.5-9B/config.json").is_file():
        pytest.skip("Requires the cloud Qwen processor")


def _swift_stream(spec, template, monkeypatch):
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift import dataset_bridge as bridge
    from wmllm.trainer.backends.swift.packed_stream import PackedStream

    monkeypatch.setattr(bridge, "_REGISTERED_SPECS", {spec.swift_id: spec})
    loader = bridge.WmSwiftDatasetLoader(streaming=True, strict=True)
    manifest = loader.load(None, SimpleNamespace(dataset_name=spec.swift_id))
    dataset = manifest.add_column("dataset", [spec.swift_id] * len(manifest))
    stream = bridge._CoveragePreprocessor(template)(dataset, strict=True)
    assert isinstance(stream, PackedStream)
    return stream


def _assert_event_mask(template, encoded, messages, *, history_masked=True):
    """Match the exact token mask, including im_end but excluding the Swift prefix and newline."""
    tokenizer = template.tokenizer
    ids, labels = encoded["input_ids"], encoded["labels"]
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stops = [i for i, token in enumerate(ids) if token == end]
    assert len(stops) == len(messages)
    expected = [-100] * len(ids)
    for i in range(2, len(messages), 2):
        reply = messages[i]
        body = tokenizer.encode(reply["content"].removeprefix("<think>\n"), add_special_tokens=False) + [end]
        stop = stops[i] + 1
        assert ids[stop - len(body):stop] == body
        if i == len(messages) - 1:
            assert reply.get("loss") is not False
        elif history_masked:
            assert reply["loss"] is False
        if reply.get("loss") is not False:
            expected[stop - len(body):stop] = body
    assert labels == expected
    if "loss_scale" in encoded:
        assert encoded["loss_scale"] == [float(t != -100) for t in expected]


def test_real_eight_streams(monkeypatch, tmp_path):
    pytest.importorskip("swift")
    import torch

    from tools.data.check_spar_template import check_batch, load_train_template
    from wmllm.trainer.backends.swift.packed_stream import _v7_reader_key

    _require_data()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    template = load_train_template(MODELS / "Qwen/Qwen3.5-9B", max_length=16384, padding_free=True)
    recipe = yaml.safe_load(_runtime_recipe(FAMILIES[0], tmp_path).read_text())
    (spec,), _, _ = parse_datasets_config(recipe["datasets"], {"DATA_DIR": str(DATA)}, seed=recipe["seed"])
    stream = _swift_stream(spec, template, monkeypatch)
    source = stream.source
    assert isinstance(source, v7.WmFastV1Source)
    stream.training, stream.world = True, 48
    key = _v7_reader_key(stream, 1)
    source.chunk_percent += 1
    assert _v7_reader_key(stream, 1) != key
    source.chunk_percent -= 1
    assert source.permille == FAST_PERMILLE
    assert source.fineart_format == source.hy_umi_format == "nanoastra_events"
    encode = v7.spar_v5.encoded_v5_dialogue
    history = set()

    def checked_encode(template, row):
        messages = row["messages"]
        encoded = encode(template, row)
        if name.startswith("sim_"):
            _assert_event_mask(template, encoded, messages, history_masked=False)
            assert len(encoded["image_grid_thw"]) == len(row["images"])
            assert all("reasoning_content" not in m and "<think>" not in m["content"] for m in messages)
            for answer in messages[2::2]:
                stage = json.loads(answer["content"]).get("subtask", "")
                assert not re.search(r"step |[/+\d]|Goal:|Next:", stage)
        if name in ("fineart", "hy_umi"):
            assert len(messages) in (3, 5)
            views = re.findall(r"^- (\w+):", messages[0]["content"], re.MULTILINE)
            assert tuple(views) in (_FINEART_VIEWS if name == "fineart" else (_UMI_VIEWS,))
            for user in messages[1::2]:
                assert re.findall(r"\[(\w+)\]<image>", user["content"]) == views
            assert len(encoded["image_grid_thw"]) == len(views) * (len(messages) // 2)
            _assert_event_mask(template, encoded, messages)
            if len(messages) == 5:
                history.add(name)
        return encoded

    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue", checked_encode)
    for name in source.permille:
        # Rare streams first occur after microstep zero. Enter the corresponding rank's slot.
        index = next(i for i in range(1000) if source.pack_kind(i) == name)
        stream.skip, slot = divmod(index, stream.world)
        stream.rank = (slot - stream.skip) % stream.world
        stream.positions = {"0": {"next_microstep": stream.skip}}
        _, position, pack = next(iter(stream))
        saved = json.loads(position)
        assert [k for k in source.permille if "next" in saved[k]] == [name]
        assert saved["next_microstep"] == stream.skip + 1
        tokens = sum(len(row["input_ids"]) for row in pack)
        assert 0 < tokens <= 16384
        print(f"{name} rank {stream.rank} has {len(pack)} documents and {tokens} tokens")
        for row in pack:
            assert any(t != -100 for t in row["labels"]) and len(row["image_grid_thw"]) > 0
            if name in ("fineart", "hy_umi"):
                assert len(row["image_grid_thw"]) in ((2, 3, 4, 6, 8) if name == "fineart" else (3, 6))
                text = template.tokenizer.decode([t for t in row["labels"] if t != -100])
                assert text.startswith('{"subtask"') and text.endswith("<|im_end|>")
                parse_unified_delta_reply(text.removesuffix("<|im_end|>"), arms=ARMS, think_mode="fast")
        check_batch(template, pack)
        if name == "sim_libero":
            # Reconstruct pending examples from the actual Swift cursor, including the flipped pixels.
            cursor = {}
            original = v7._robot_stream(source, name, stream.shards, template, stream.rank, stream.world, cursor)
            next(original)
            assert json.loads(json.dumps(cursor)) == saved[name]
            replay = v7._robot_stream(source, name, stream.shards, template, stream.rank, stream.world, saved[name])
            for a, b in zip(next(original), next(replay), strict=True):
                assert a["input_ids"] == b["input_ids"] and a["labels"] == b["labels"]
                assert torch.equal(a["image_grid_thw"], b["image_grid_thw"])
                assert torch.equal(a["pixel_values"], b["pixel_values"])
            assert json.dumps(cursor) == json.dumps(saved[name])
            original.close()
            replay.close()
    assert history == {"fineart", "hy_umi"}


@pytest.mark.parametrize("model", ["Qwen3.5-9B", "Qwen3.8-27B"])
def test_real_cot_mask(model):
    pytest.importorskip("swift")

    from tools.data.check_spar_template import load_train_template

    folder = MODELS / "Qwen" / model
    if not folder.is_dir():
        pytest.skip("Requires the Qwen processor")
    template = load_train_template(folder, max_length=16384, padding_free=True,
                                   enable_thinking=True, add_non_thinking_prefix=False)
    messages, refs = v7.v7_spar_sample(window(), random.Random(7), 0, 0, think_mode="cot")
    row = {"messages": messages, "images": [Image.new("RGB", (64, 64)) for _ in refs]}
    encoded = v7._encoded_cot_dialogue(template, row)
    expected = "".join(m["content"].removeprefix("<think>\n") + "<|im_end|>" for m in messages[2::2])
    assert template.tokenizer.decode([t for t in encoded["labels"] if t != -100]) == expected


@pytest.mark.parametrize("family", FAMILIES)
def test_cloud_train_dry_run(family, tmp_path):
    _require_data()
    venv = CLOUD / "wm_runtime/envs/swift-fp8-py312"
    if not (venv / ".wm-ready").is_file():
        pytest.skip("Requires the Swift cloud runtime")
    path = _runtime_recipe(family, tmp_path)
    run_name = f"wm_fast_{path.stem}"
    env = dict(os.environ, CODE_DIR=str(ROOT), DATA_DIR=str(DATA), MODELS_DIR=str(MODELS),
               RUNTIME_DIR=str(tmp_path), WM_VENV=str(venv), CUDA_VISIBLE_DEVICES="", NNODES="6",
               NPROC_PER_NODE="8", NODE_RANK="0", MASTER_ADDR="127.0.0.1")
    result = subprocess.run(["bash", "scripts/train/run_sft.sh", "--dry-run", f"--TRAIN_CONFIG={path}"],
                            env=env, cwd=ROOT, capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stderr
    for flag in ("effective_global_batch_size=1296", "--loss_type flash_ce", "--gradient_accumulation_steps 27",
                 "--enable_thinking false", "--add_non_thinking_prefix true", "--max_steps 3200",
                 "--save_steps 400", "--max_length 16384", "--padding_free true", "--bf16 true",
                 f"--run_name {run_name}", f"--swanlab_exp_name {run_name}", "--dataset wm_fast"):
        assert flag in result.stdout
    assert "transformers_eval_callback" not in result.stdout


@pytest.mark.parametrize("family,tp", [(FAMILIES[0], 1), (FAMILIES[1], 4)])
def test_eval_eight_checkpoint_dry_run(family, tp, tmp_path):
    """Exercise iteration discovery without exporting or loading any training weights."""
    path = ROOT / "configs/eval/sft/wm_fast" / _recipe(family).name
    train = yaml.safe_load(_recipe(family).read_text())
    base = tmp_path / "models/Qwen" / Path(train["model"]).name
    base.mkdir(parents=True)
    size, layers = (4096, 32) if tp == 1 else (5120, 64)
    (base / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5", "text_config": {"hidden_size": size, "num_hidden_layers": layers},
    }))
    version = tmp_path / "wm_runtime/outputs" / f"wm_fast_{path.stem}" / "v0-20261230-000000"
    steps = list(range(400, 3201, 400))
    for step in steps:
        checkpoint = version / f"checkpoint-{step}"
        (checkpoint / "pytorch_model_fsdp_0").mkdir(parents=True)
        (checkpoint / "pytorch_model_fsdp_0/.metadata").touch()
        (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    (version / "wm_launch.json").write_text(json.dumps({
        "datasets": train["datasets"], "backend": "swift", "model_dir": str(base), "save_dir": str(version.parent),
    }))
    env = {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"], "LD_LIBRARY_PATH": "",
           "CUDA_VISIBLE_DEVICES": "", "NPROC_PER_NODE": "8"}
    result = subprocess.run(["bash", "scripts/eval/run_eval.sh", "--dry-run", f"--EVAL_CONFIG={path}",
                             f"--DOWNLOAD_DIR={tmp_path}"], cwd=ROOT, env=env, text=True,
                            capture_output=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("model_protocol=eef_delta_cm_rad_v4") == 40
    assert result.stdout.count(f"--TP={tp} ") == 8 * 8 // tp
    assert result.stdout.count("FSDP2 auto-export") == 8
    assert all(f"/iter-{step}" in result.stdout for step in steps)
    assert not list(version.glob("*/hf"))


ROOTS = {"shards_root": ".", "fineart_root": ".", "hy_umi_root": ".", "honey_root": "."}
NO_SPAR = {"spar_percent": 0, "honey_percent": 0, "hy_umi_percent": 0, "fineart_percent": 0}


@pytest.mark.parametrize("overrides", [
    *[{name: None} for name in ROOTS],
    {"chunk_percent": -1}, {"chunk_percent": 86}, {"chunk_percent": True},
    {"rollout_percent": 66}, {"rollout_percent": 10.0}, {"max_actions": 0},
    {"max_actions": 5}, {"max_actions": True}, {"think_mode": "slow"}, {"decontaminate_honey": 1},
    {"fineart_format": "legacy_v7"}, {"hy_umi_format": "ee_delta_v3"},
    {"fineart_format": None}, {"hy_umi_format": False},
    {"spar_percent": 50.01, "fineart_percent": 24.99}, {"spar_percent": False},
    {"fineart_percent": -1, "honey_percent": 36}, {"hy_umi_percent": 14.9},
    {"honey_percent": float("nan")}, {"extra_umi_sources": {"hy_umi": {}}},
    {"extra_umi_sources": {"sensor": {"path": ".", "percent": 0}}}, {"extra_umi_sources": []},
])
def test_invalid_options(overrides):
    with pytest.raises(ValueError):
        SparV7Source(".", **(ROOTS | overrides))


def _extra(path, percent):
    return {"path": path, "percent": percent, "width_cm": 6.0, "gripper_offset_mm": 10,
            "gripper_scale_cm_per_unit": 0.1, "embodiment": "Test UMI", "frame": "Fixed.",
            "reference_point": "Grasp point.", "cameras": ["overview", "left_camera", "right_camera"]}


def test_coprime_quota_and_sorted_extensions():
    source = SparV7Source(".", **ROOTS, spar_percent=49.4,
                          extra_umi_sources={"z": _extra(".", 0.1), "a": _extra(".", 0.5)})
    expected = {"spar": 494, "fineart": 250, "hy_umi": 150, "a": 5, "z": 1, "honey": 100}
    assert list(source.permille) == list(expected)
    assert math.gcd(613, 1000) == 1
    for start in (0, 813, 10**15 + 21):
        counts = Counter(source.pack_kind(i) for i in range(start, start + 1000))
        assert counts == expected and counts.total() == 1000
    slots = [name for name, quota in expected.items() for _ in range(quota)]
    assert all(source.pack_kind(i) == slots[(i * 613) % 1000] for i in range(1000))


def _parse(row, *, arms=ARMS, think_mode="fast"):
    system, user, answer = row["messages"]
    assert system["content"].startswith("[ROBOT_CONTROL]") and "full jaw aperture" in system["content"]
    assert user["content"].count("<image>") == len(row["images"])
    state = json.loads(user["content"].splitlines()[0])
    reply = parse_unified_delta_reply(answer["content"], arms=arms, think_mode=think_mode)
    return state, reply


def _fineart(progress="  Place   cup "):
    quat = Rotation.from_euler("z", 179, degrees=True).as_quat().tolist()
    arm = {"position_mm": [12.0, 33.3, 110.0], "quaternion_xyzw": quat, "carriage_mm": 44}
    state = {"left": arm, "right": dict(arm, carriage_mm=20)}
    payload = {"task": "Move cup.", "state": state}
    views = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
    prompt = "".join(f"{name}: <image>\n" for name in views) + json.dumps(payload)
    answer = {"progress": progress, "steps": [
        {"left": ["rotate yaw +2", "move x +4.5", "grip -4.5"], "right": ["wait"]},
        {"left": ["rotate yaw -2", "grip +1.5"], "right": ["move z -1.2"]},
    ]}
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(answer)}],
            "images": [name + ".jpg" for name in views]}


def test_fineart_sequential_wrap_and_aperture():
    row = _fineart()
    original = deepcopy(row)
    state, reply = _parse(v7.fineart_to_v7_dialogue(row, random.Random(0), chunk_percent=100))
    assert row == original and reply.subtask == "Place cup" and reply.payload_kind == "actions"
    assert state["left_arm"] == {"x": 1.2, "y": 3.3, "z": 11, "roll": 0, "pitch": 0, "yaw": 3.12}
    assert state["left_gripper"]["width"] == 8.8 and state["right_gripper"]["width"] == 4
    assert json.loads(reply.canonical_json)["actions"] == [
        {"left_arm": {"x": 0.45, "yaw": 0.03}, "left_gripper": {"width": -0.9}},
        {"left_arm": {"yaw": -0.03}, "left_gripper": {"width": 0.3}, "right_arm": {"z": -0.12}},
    ]
    for label in (None, "  "):
        assert v7.fineart_to_v7_dialogue(_fineart(label), random.Random(0)) is None
    row["post_action_observations"] = {"steps": [{"images": []}, {"images": []}]}
    options = {"chunk_percent": 0, "rollout_percent": 100}
    assert _parse(v7.fineart_to_v7_dialogue(row, random.Random(0), **options))[1].payload_kind == "action"
    state = json.loads(row["messages"][0]["content"].splitlines()[-1])["state"]
    for step, x in zip(row["post_action_observations"]["steps"], [14.4, 14.6], strict=True):
        step["state"] = dict(state, left=dict(state["left"], position_mm=[x, 33.3, 110.0]))
    _, reply = _parse(v7.fineart_to_v7_dialogue(row, random.Random(0), **options))
    assert reply.outcomes == ({"left_arm": {"x": 0.2}}, {})


def _umi(progress="Lift"):
    arm = ("grasp point = (10, 20, 30) cm, approach = (0, 0, 1), "
           "finger axis = (0, 1, 0.02), measured opening = 0.50")
    user = (f"<image><image><image>TASK: Pick it up.\n\nCURRENT STATE:\nLEFT {arm}\nRIGHT {arm}"
            "\n\nIMAGES: overview, left_camera, right_camera.")
    answer = {"progress": progress, "steps": [
        {"left": ["move x +1.2", "move x -0.2", "rotate yaw +90", "gripper 0.8"], "right": ["wait"]},
        {"left": ["rotate pitch +30", "gripper close"], "right": ["gripper open"]},
        {"left": ["gripper open"], "right": ["gripper 0.4"]}, "done",
    ]}
    return {"messages": [{"role": "system", "content": "old"}, {"role": "user", "content": "history"},
                         {"role": "assistant", "loss": False, "content": "history"},
                         {"role": "user", "content": user}, {"role": "assistant", "content": json.dumps(answer)}],
            "images": ["../images/overview.jpg", "../images/left.jpg", "../images/right.jpg"]}


_UMI_VIEWS = ("overview", "left_camera", "right_camera")
_FINEART_VIEWS = (
    ("left_camera", "right_camera"), _UMI_VIEWS, ("low_camera", "left_camera", "right_camera"),
    ("overview", "low_camera", "left_camera", "right_camera"),
)
_FRAMES = (
    "The right arm base is at (0, 0, 0) facing +y and the left at (0, 91.5, 0) facing -y.",
    "The right arm base is at (50, -45.75, 75) facing +y and the left at (50, 45.75, 75) facing -y.",
    "The right arm base is at (121.5, 30, 75) facing -x and the left at (30, 30, 75) facing +x.",
    "The right arm base is at (30, -30, 75) facing +x and the left at (121.5, -30, 75) facing -x.",
)


def _event(version=11, views=_UMI_VIEWS, frame=_FRAMES[0], steps=4):
    title = "attached every turn" if version == 8 else "when present"
    system = (f"COORDINATE FRAME: Use fixed axes.\n  {frame}\n\nWORKSPACE: Table.\n\n"
              f"IMAGES ({title}, in this order):\n" + "\n".join(f"- {v}: {v} view" for v in views))
    prompt = _umi()["messages"][-2]["content"].split("TASK:")[1].split("IMAGES:")[0]
    prompt = "TASK:" + prompt + "IMAGES: " + ", ".join(views) + "."
    actions = [{"left": [cmd], "right": ["wait"]} for cmd in
               ("move z +1", "gripper open", "gripper close", "gripper 0.25")]
    messages = [{"role": "system", "content": system}]
    images = []
    for history in ([True, False] if version != 8 else [False]):
        user = prompt
        if not history or version == 11:
            user = "<image>" * len(views) + user
            images.extend(f"../images/{'past' if history else 'now'}-{v}.jpg" for v in views)
        payload = {"progress": "Reach" if history else "Lift", "steps": actions[:4 if history else steps] + ["done"]}
        answer = {"role": "assistant", "content": json.dumps(payload)}
        if history:
            answer["loss"] = False
        messages.extend(({"role": "user", "content": user}, answer))
    return {"messages": messages, "images": images}


def _convert(row, name="fineart", **kwargs):
    adapter = v7.fineart_to_v7_dialogue if name == "fineart" else v7.hy_umi_to_v7_dialogue
    return adapter(row, random.Random(0), **{name + "_format": "nanoastra_events", "chunk_percent": 0, **kwargs})


def test_media_ref_pread_and_legacy_paths(tmp_path):
    base = tmp_path / "wm_fast_v1@tmp/fineart_history/train"
    base.mkdir(parents=True)
    pack = base.parent / "packs/cam@1.bin"
    pack.parent.mkdir()
    pack.write_bytes(b"\xff\xd8ab\xff\xd8cde")
    key = str(pack.resolve())
    try:
        assert adapters.resolve_media_ref("../packs/cam@1.bin@4:5", str(base)) == {
            "bytes": b"\xff\xd8cde", "path": None}
        stream = adapters._POOL.files[key]
        assert adapters.resolve_media_ref(key + "@0:4", base) == {"bytes": b"\xff\xd8ab", "path": None}
        assert adapters._POOL.files[key] is stream and stream.tell() == 0
        assert pack not in adapters._POOL.files
        for span in ("", "0", ":4", "0:", "0:1:2", "-1:2", "0:-1", "+1:2", " 0:1", "0:2 ",
                     "0:1_0", "０:4", "0:４", "0:0", "0:33554433", f"{2**80}:4",
                     f"{2**63 - 1}:4", "2:2", "4:6", "100:1", "bad@0:1"):
            with pytest.raises(ValueError):
                adapters.resolve_media_ref(key + "@" + span, base)
        with pytest.raises(ValueError):
            adapters.resolve_media_ref("../packs/.bin@0:2", base)
        row = _event(8)
        row["images"] = ["../../../cache/a.jpg", "../images/b.jpg", "../packs/cam@1.bin@4:5"]
        assert _convert(row)["images"] is row["images"]
        expected = [str(tmp_path / "cache/a.jpg"), str(base.parent / "images/b.jpg"),
                    {"bytes": b"\xff\xd8cde", "path": None}]
        for name in ("fineart", "hy_umi"):
            assert _convert(row, name, shard_path=base / "train.jsonl")["images"] == expected
    finally:
        adapters._POOL.close([key])


def _jpeg_bytes(image):
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _jpeg(index):
    gradient = Image.linear_gradient("L").resize((424, 240))
    image = Image.merge("RGB", (gradient, Image.new("L", gradient.size, 30 * index), gradient.transpose(
        Image.Transpose.FLIP_TOP_BOTTOM)))
    return _jpeg_bytes(image)


def _dark_jpeg():
    return _jpeg_bytes(Image.new("RGB", (640, 360), (1, 1, 1)))


def test_fast_real_swift_packed_jpeg_equivalence(tmp_path):
    pytest.importorskip("swift")
    import torch

    from tools.data.check_spar_template import load_train_template

    model = MODELS / "Qwen/Qwen3.5-9B"
    if not (model / "config.json").is_file():
        pytest.skip("Requires the Qwen3.5-9B processor")
    template = load_train_template(model, max_length=16384, padding_free=True)
    shard = tmp_path / "wm_fast_v1/source/train/train.jsonl"
    pack = shard.parent.parent / "packs/file-000.bin"
    pack.parent.mkdir(parents=True)
    paths, refs = [], []
    repeated = _jpeg(1)
    images = [_dark_jpeg(), repeated, repeated, _jpeg(3), _jpeg(4), _jpeg(5)]
    with pack.open("wb") as out:
        for i, data in enumerate(images):
            path = ("../../../cache/" if i % 2 else "../images/") + f"{i}.jpg"
            file = (shard.parent / path).resolve()
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
            paths.append(path)
            refs.append(f"../packs/file-000.bin@{out.tell()}:{len(data)}")
            out.write(data)
    try:
        for name in ("fineart", "hy_umi"):
            expected = None
            for media in (paths, refs, paths[:2] + refs[2:], refs[:2] + paths[2:]):
                row = _convert(dict(_event(), images=media), name, shard_path=shard)
                encoded = v7.spar_v5.encoded_v5_dialogue(template, row)
                _assert_event_mask(template, encoded, row["messages"])
                assert len(encoded["image_grid_thw"]) == 6
                if expected is None:
                    expected = encoded
                    continue
                for key in ("input_ids", "labels"):
                    assert encoded[key] == expected[key]
                for key in ("image_grid_thw", "pixel_values"):
                    assert encoded[key].dtype == expected[key].dtype
                    assert torch.equal(encoded[key], expected[key])
    finally:
        adapters._POOL.close([str(pack.resolve())])


@pytest.mark.parametrize("views", _FINEART_VIEWS)
@pytest.mark.parametrize("frame", _FRAMES)
def test_fineart_event_calibration_and_camera_order(views, frame, tmp_path):
    row = _event(views=views, frame=frame)
    original = deepcopy(row)
    result = _convert(row, shard_path=tmp_path / "train/train.jsonl", rollout_percent=100)
    assert row == original
    system, past, masked, current, target = result["messages"]
    assert "FineART Trossen dual-arm robot" in system["content"]
    assert "Use fixed axes. " + frame in system["content"] and "WORKSPACE" not in system["content"]
    assert "midpoint between the fingertips" in system["content"]
    assert result["images"] == [str(tmp_path / "images" / f"{t}-{v}.jpg") for t in ("past", "now") for v in views]
    assert masked["loss"] is False and target.get("loss", True)
    for user, answer, label in ((past, masked, "Reach"), (current, target, "Lift")):
        state = json.loads(user["content"].splitlines()[0])
        assert state["left_gripper"] == {"width": 4.4} and state["left_arm"]["z"] == 30
        assert user["content"].endswith(control_request("adaptive", True, 4)[0] +
                                       "".join(f"[{v}]<image>" for v in views))
        assert json.loads(answer["content"]) == {"subtask": label, "actions": [
            {"left_arm": {"z": 1}}, {"left_gripper": {"width": 4.4}},
            {"left_gripper": {"width": -8.8}}, {"left_gripper": {"width": 2.2}},
        ]}


def test_fineart_event_world_rotation_and_wrap():
    row = _event(version=8)
    user = row["messages"][1]
    user["content"] = user["content"].replace("(0, 1, 0.02)", "(-0.0174524, -0.9998477, 0)")
    row["messages"][2]["content"] = json.dumps({"progress": "Twist", "steps": [
        {"left": ["rotate yaw +2"], "right": ["rotate roll +15", "rotate pitch +25", "rotate yaw +20"]},
        {"left": ["rotate yaw -2"], "right": ["wait"]},
    ]})
    state, reply = _parse(_convert(row))
    assert state["left_arm"]["yaw"] == 3.12
    assert [s["left_arm"]["yaw"] for s in reply.steps] == [0.03, -0.03]
    start = Rotation.from_euler("z", 179, degrees=True)
    final = Rotation.from_euler("xyz", [15, 25, 20], degrees=True) * start
    expected = [round(math.remainder(x, math.tau), 2) for x in final.as_euler("xyz") - start.as_euler("xyz")]
    assert [reply.steps[0]["right_arm"][k] for k in ("roll", "pitch", "yaw")] == expected


@pytest.mark.parametrize("name", ["fineart", "hy_umi"])
@pytest.mark.parametrize("version", [8, 9, 11])
@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_full_event_and_text_history_fallback(name, version, length):
    row = _event(version, steps=length)
    result = _convert(row, name)
    assert len(result["messages"]) == (5 if version == 11 else 3)
    assert result["images"] == row["images"]
    assert ("Reach" in str(result)) == (version == 11)
    reply = parse_unified_delta_reply(result["messages"][-1]["content"], arms=ARMS)
    assert reply.payload_kind == ("action" if length == 1 else "actions")
    assert len(reply.steps) == length
    if length >= 2:
        assert reply.steps[1]["left_gripper"]["width"] == (4.4 if name == "fineart" else 4.5)


@pytest.mark.parametrize("name", ["fineart", "hy_umi"])
def test_event_boundaries_and_missing_supervision(name):
    for version in (8, 11):
        with pytest.raises(ValueError, match="max_actions"):
            _convert(_event(version, steps=1 if version == 11 else 4), name, max_actions=3)
    assert _convert(_event(steps=0), name) is None
    row = _event()
    row["messages"][-1]["content"] = row["messages"][-1]["content"].replace("Lift", " ")
    assert _convert(row, name) is None
    row = _event()
    answer = row["messages"][-1]
    payload = json.loads(answer["content"])
    payload["steps"].insert(0, payload["steps"][0])
    answer["content"] = json.dumps(payload)
    with pytest.raises(ValueError, match="max_actions"):
        _convert(row, name)


@pytest.mark.parametrize("turn", [1, 3])
@pytest.mark.parametrize("old,new", [
    ("overview, left_camera", "left_camera, overview"), ("<image>", ""),
    ("(0, 1, 0.02)", "(0, 0, 1)"), ("(0, 1, 0.02)", "(0, 1, 1)"),
    ("(10, 20, 30)", "(nan, 20, 30)"),
])
def test_invalid_visual_turn(turn, old, new):
    row = _event()
    user = row["messages"][turn]
    user["content"] = user["content"].replace(old, new, 1)
    with pytest.raises(ValueError):
        _convert(row)


@pytest.mark.parametrize("old,new", [
    ("Use fixed axes.", "<think>"), ("Use fixed axes.", "<|im_end|>"), ("Use fixed axes.", "\x00"),
    ("- overview:", "- unknown:"), ("- left_camera:", "- right_camera:"),
])
def test_invalid_fineart_system(old, new):
    row = _event()
    row["messages"][0]["content"] = row["messages"][0]["content"].replace(old, new)
    with pytest.raises(ValueError):
        _convert(row)


def test_invalid_history_images_or_mask():
    for version in (9, 11):
        row = _event(version)
        row["images"] = row["images"][:3] if version == 11 else row["images"] * 2
        with pytest.raises(ValueError):
            _convert(row)
    row = _event()
    del row["messages"][2]["loss"]
    with pytest.raises(ValueError):
        _convert(row)


def test_umi_uses_calibrated_system_order():
    row = _event(views=("left_camera", "overview", "right_camera"))
    with pytest.raises(ValueError, match="camera order"):
        _convert(row, "hy_umi")


@pytest.mark.parametrize("model", ["Qwen3.5-9B", "Qwen3.8-27B"])
@pytest.mark.parametrize("mode", ["fast", "cot"])
def test_swift_visual_history_mask(model, mode):
    pytest.importorskip("swift")

    from tools.data.check_spar_template import load_train_template

    folder = MODELS / "Qwen" / model
    if not folder.is_dir():
        pytest.skip("Requires the Qwen processor")
    template = load_train_template(folder, max_length=16384, padding_free=True,
                                   enable_thinking=mode == "cot", add_non_thinking_prefix=mode == "fast")
    row = _event()
    row["messages"][2]["reasoning_content"] = "The object was nearby."
    row["messages"][4]["reasoning_content"] = "The grasp is secure."
    result = _convert(row, think_mode=mode)
    result["images"] = [Image.new("RGB", (64, 64)) for _ in result["images"]]
    encode = v7.spar_v5.encoded_v5_dialogue if mode == "fast" else v7._encoded_cot_dialogue
    _assert_event_mask(template, encode(template, result), result["messages"])


def test_umi_calibration_and_incremental_motion(tmp_path):
    for mm, width in ((0, 9), (45, 4.5), (90, 0), (100, 0)):
        state = v7.hy_umi_raw_to_eef_state([0.1, 0.2, 0.3, 0, 0, 0, 1, mm])
        assert state == pytest.approx({"x": 10, "y": 20, "z": 30, "roll": 0, "pitch": 0,
                                       "yaw": -math.pi / 2, "width": width})
    row = v7.hy_umi_to_v7_dialogue(_umi(), random.Random(2), chunk_percent=100, shard_path=tmp_path / "train/t.jsonl")
    assert row["images"][0] == str(tmp_path / "images/overview.jpg")
    assert "history" not in str(row)
    state, reply = _parse(row)
    assert state["left_gripper"]["width"] == 4.5
    assert state["left_arm"] == {"x": 10, "y": 20, "z": 30, "roll": 0, "pitch": 0, "yaw": 0}
    assert json.loads(reply.canonical_json)["actions"] == [
        {"left_arm": {"x": 1, "yaw": 1.57}, "left_gripper": {"width": 2.7}},
        {"left_arm": {"roll": 0.52}, "left_gripper": {"width": -7.2}, "right_gripper": {"width": 4.5}},
        {"left_gripper": {"width": 9}, "right_gripper": {"width": -5.4}},
    ]
    row = _umi()
    row["messages"][-1]["reasoning_content"] = "The left wrist is aligned."
    out = v7.hy_umi_to_v7_dialogue(row, random.Random(0), chunk_percent=0, think_mode="cot")
    _, reply = _parse(out, think_mode="cot")
    assert reply.payload_kind == "action" and reply.reasoning == "The left wrist is aligned."


def test_umi_horizontal_wrist_branch():
    row = _umi()
    user = row["messages"][-2]
    user["content"] = user["content"].replace("approach = (0, 0, 1)", "approach = (1, 0, 0)").replace(
        "finger axis = (0, 1, 0.02)", "finger axis = (0, 1, 0)"
    )
    state, _ = _parse(v7.hy_umi_to_v7_dialogue(row, random.Random(0)))
    pose = state["right_arm"]
    assert (pose["roll"], pose["pitch"], pose["yaw"]) == (3.14, 1.57, 3.14)


class _Cut:
    def __init__(self, draw, turn):
        self.values = iter((draw, turn))

    def randrange(self, stop):
        value = next(self.values)
        assert 0 <= value < stop
        return value


@pytest.mark.parametrize("draw,kind", [(34, "actions"), (35, "rollout"), (49, "rollout"), (50, "action")])
def test_control_horizon_and_prompts(draw, kind):
    doc = window()
    original = deepcopy(doc)
    messages, images = v7.v7_spar_sample(doc, _Cut(draw, 1))
    assert doc == original
    visible = 4 if kind == "action" else 2
    assert images == list(CAMERAS) * visible
    assert len(messages) == 2 * visible + 1
    for i, (user, answer) in enumerate(zip(messages[1::2], messages[2::2], strict=True)):
        expected = kind if i == visible - 1 else "action"
        request, allowed = control_request("rollout" if expected == "rollout" else "adaptive", True, 4)
        assert request in user["content"]
        reply = parse_unified_delta_reply(answer["content"], arms=SINGLE, think_mode="fast", allowed_kinds=allowed)
        assert reply.subtask == "Lift" and reply.payload_kind == expected
        if expected == "rollout":
            assert reply.outcomes == ({"arm": {"z": 1}}, {})
        if expected != "action":
            assert [a["arm"]["z"] for a in reply.steps] == ([1, 0, 0] if expected == "actions" else [1, 0])


@pytest.mark.parametrize("draw", [0, 35])
def test_four_step_cap(draw):
    doc = window()
    doc["messages"].extend(deepcopy(doc["messages"][-2:]) * 2)
    doc["images"].extend(list(CAMERAS) * 2)
    messages, refs = v7.v7_spar_sample(doc, _Cut(draw, 0))
    reply = parse_unified_delta_reply(messages[-1]["content"], arms=SINGLE, think_mode="fast")
    assert reply.payload_kind == ("actions" if draw == 0 else "rollout")
    assert len(reply.steps) == 4 and refs == list(CAMERAS)


@pytest.mark.parametrize("following", ["Subtask: Hidden stage. " + PLAN, "", "Subtask: No action plan."])
def test_stage_boundary_never_exposes_future(tmp_path, following):
    doc, binary = binary_doc(tmp_path, window(following=following))
    doc["images"][6]["offset"] = -1
    doc["messages"][-1]["content"] = "unread"
    for draw, kind in ((0, "actions"), (35, "action")):
        messages, frames = v7.v7_spar_sample(doc, _Cut(draw, 1), binary=binary)
        assert len(frames) == 6 and len(messages) == 5 and "Hidden stage" not in str(messages)
        reply = parse_unified_delta_reply(messages[-1]["content"], arms=SINGLE, think_mode="fast")
        assert reply.subtask == "Lift" and reply.payload_kind == kind and len(reply.steps) == 1
    for draw in (0, 35):
        messages, _ = v7.v7_spar_sample(doc, _Cut(draw, 0))
        reply = parse_unified_delta_reply(messages[-1]["content"], arms=SINGLE, think_mode="fast")
        assert reply.payload_kind == ("actions" if draw == 0 else "rollout")
        assert len(reply.steps) == 2


@pytest.mark.parametrize("kind,view", [("idm", "idm"), ("multistep_waypoints", "future_action"),
                                        ("grounding_2d3d", "grounding_2d3d"), ("rot_multiturn", "control")])
@pytest.mark.parametrize("mode", ["fast", "cot"])
def test_all_spar_views_and_reasoning(kind, view, mode):
    doc = _dialogue(kind)
    messages, images = v7.v7_spar_sample(doc, _Cut(0, 0), max_actions=1, think_mode=mode)
    assert "full jaw aperture" in messages[0]["content"]
    assert sum(m["content"].count("<image>") for m in messages) == len(images)
    for answer in messages[2::2]:
        assert ("<think>" in answer["content"]) == (mode == "cot")
        result = parse_unified_delta_reply(answer["content"], arms=SINGLE, think_mode=mode,
                                           view=view, require_subtask=False, max_actions=1)
        if view == "control":
            assert len(result.steps) == 1 and control_request("adaptive", False, 1)[0] in messages[1]["content"]
        elif view == "future_action":
            assert len(result) == 4


def _prepare_spar(root):
    from hashlib import sha256

    from tools.data import build_spar_v6

    data, cpt = root / "sft", root / "cpt"
    name = "chunk_0000_droid__oxe_droid"
    folder = data / "dialogues" / name
    folder.mkdir(parents=True)
    bins = cpt / "shards" / name
    bins.mkdir(parents=True)
    doc, binary = binary_doc(bins, window())
    records = folder / "dialogues.jsonl"
    records.write_text(json.dumps(doc) + "\n")
    stats = {"rows": 1, "jpegs": len(doc["images"]), "supervised_tokens": 1}
    entry = {**stats, "chunk_id": name, "source": "droid", "embodiment_tag": "oxe_droid",
             "bin_bytes": binary.stat().st_size}
    (cpt / "all_full").mkdir()
    (cpt / "all_full/row_sources.json").write_text(json.dumps({"shards": [entry], "total_chunks": 1}))
    (folder / "summary.json").write_text(json.dumps({
        "format": "spar-dialogues-v1", "stats": stats, "total_rows": 1, "shard": name,
        "source_documents": {"control": 1}, "sha256": {records.name: sha256(records.read_bytes()).hexdigest()},
    }))
    build_spar_v6.build(data, cpt, 1)
    return data, cpt


def test_index_builder_fallback_and_no_stale_override(tmp_path):
    data, cpt = _prepare_spar(tmp_path)
    opts = NO_SPAR | {"spar_percent": 100, "shards_root": cpt / "shards"}
    fast = v7.WmFastV1Source(data / "v6", **opts)
    legacy = SparV7Source(data / "v7", **opts)
    manifest = fast.manifest()
    assert manifest and legacy.manifest() == manifest
    assert not legacy.path.exists()

    legacy.path.mkdir()
    (data / "v7/index.json").write_text("bad")
    with pytest.raises(ValueError):
        legacy.manifest()
    assert fast.manifest() == manifest
    (data / "v6/index.json").write_text("bad")
    with pytest.raises(ValueError):
        fast.manifest()


def _write_shard(root, rows):
    (root / "train").mkdir(parents=True)
    (root / "train/data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return root


@pytest.mark.parametrize("name,legacy", [("fineart", "ee_delta_v3"), ("hy_umi", "legacy_v7")])
def test_format_isolates_resume_key(name, legacy, tmp_path, monkeypatch):
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift.packed_stream import _v7_reader_key

    root = _write_shard(tmp_path, [_event()])
    (root / "images").mkdir()
    (root / "images/ignore.jsonl").write_text("bad")
    monkeypatch.setattr(Path, "rglob", lambda *args: pytest.fail("Recursive shard discovery"))
    options = NO_SPAR | {name + "_root": root, name + "_percent": 100}

    def key(data_format):
        source = SparV7Source(".", **options, **{name + "_format": data_format})
        shard, = source.manifest()
        assert shard["records"] == str((root / "train/data.jsonl").resolve())
        stream = SimpleNamespace(source=source, shards=[shard], template=None, world=48, accumulation=27)
        return shard["format"], _v7_reader_key(stream, 1)

    auto = key("auto")
    assert auto == key("nanoastra_events")
    assert auto[1] != key(legacy)[1]


@pytest.mark.parametrize("audit", ["train_metrics.json", "counts.json"])
@pytest.mark.parametrize("extra", [False, True])
def test_umi_auto_uses_audit_for_text_history(tmp_path, audit, extra):
    (tmp_path / "data.jsonl").write_text(json.dumps(_event(9)) + "\n")
    (tmp_path / "audit").mkdir()
    (tmp_path / "audit/distribution.json").write_text("{}")
    opts = ({"extra_umi_sources": {"other": _extra(tmp_path, 100)}} if extra else
            {"hy_umi_root": tmp_path, "hy_umi_percent": 100})
    source = SparV7Source(".", chunk_percent=0, **(NO_SPAR | opts))
    assert source.manifest()[0]["format"] == "legacy_v7"
    assert _parse(next(source.iter_records()))[1].payload_kind == "action"
    (tmp_path / "audit" / audit).write_text("{}")
    assert source.manifest()[0]["format"] == "nanoastra_events"
    assert len(_parse(next(source.iter_records()))[1].steps) == 4


def test_fineart_event_discovery_and_relative_media(tmp_path, monkeypatch):
    row = _event(9)
    row["images"][0] = "../../fineart_file_groups_7/cam.jpg"
    root = _write_shard(tmp_path / "source", [row])
    (root / "train/data.jsonl").rename(root / "train/train.jsonl")
    monkeypatch.setattr(v7, "read_fineart_shards", lambda *a, **kw: pytest.fail("Unexpected legacy discovery"))
    source = SparV7Source(".", fineart_root=root, **(NO_SPAR | {"fineart_percent": 100}))
    assert source.manifest()[0]["format"] == "nanoastra_events"
    assert next(source.iter_records())["images"][0] == str(tmp_path / "fineart_file_groups_7/cam.jpg")


def test_training_recipes_share_the_measured_mix():
    small, large = [yaml.safe_load(_recipe(family).read_text()) for family in FAMILIES]
    assert small["datasets"] == large["datasets"]
    for train in (small, large):
        assert train["max_steps"] == 3200
        assert train["max_global_batch_size"] == 1296
        packs = train["max_steps"] * train["max_global_batch_size"]
        assert packs == 4_147_200
        assert train["save_interval"] == 400
        assert train["save_total_limit"] == 9
        dataset = train["datasets"]["train"][0]
        assert dataset["name"] == "wm_fast"
        assert dataset["type"] == "wm_fast_v1"
        assert dataset["path"] == "${DATA_DIR}/SPAR-SFT-RoboDesk/v6"
        opts = dataset["options"]
        assert opts["fineart_root"] == "${DATA_DIR}/processed/llm_wm/wm_fast_v1/fineart_history"
        assert opts["hy_umi_root"] == "${DATA_DIR}/processed/llm_wm/wm_fast_v1/hy_umi_history"
        assert opts["fineart_format"] == opts["hy_umi_format"] == "nanoastra_events"
        assert opts["spar_sim_root"] == "${DATA_DIR}/SPAR-CoSFT-Sim/data"
        assert opts["sim_window_turns"] == 8
        assert opts["sim_offset_windows"] is True
        assert opts["sim_libero_image_size"] == [256, 256]
        assert opts["sim_robodojo_image_size"] == [480, 360]
        assert opts["stratified_after_cycles"] == 2
        assert opts["use_strata_index"] is True
        assert opts["spar_embodiment_weights"] == {"head": 0.25, "mid": 3.35, "priority": 4.5}
        assert opts["sim_max_epochs"] == 8.0
        assert opts["honey_max_supervised_percent"] == 10.0
        assert opts["honey_soft_supervised_percent"] == 9.0
        assert opts["decontaminate_honey"] is True
        source = v7.WmFastV1Source(".", **opts)
        assert source.permille == FAST_PERMILLE
        cycles, tail = divmod(packs, 1000)
        period = Counter(source.pack_kind(i) for i in range(1000))
        counts = Counter({name: count * cycles for name, count in period.items()})
        counts.update(source.pack_kind(i) for i in range(tail))
        assert counts == {
            "spar": 1_679_618, "fineart": 1_202_688, "hy_umi": 933_120, "sim_calvin": 4_147,
            "sim_robocasa": 82_942, "sim_libero": 20_737, "sim_robodojo": 170_036, "honey": 53_912,
        }


@pytest.mark.parametrize("name", ["fineart", "hy_umi", "hifi_umi"])
def test_no_spar_manifest_and_umi_hook(name, tmp_path):
    row = _fineart() if name == "fineart" else _umi()
    if name == "hifi_umi":
        user = row["messages"][-2]
        user["content"] = user["content"].replace("opening = 0.50", "opening = 40 mm")
        opts = {"extra_umi_sources": {name: _extra(tmp_path, 100)}}
    else:
        opts = {name + "_root": tmp_path, name + "_percent": 100}
    _write_shard(tmp_path, [row])
    source = SparV7Source(tmp_path / "missing", **(NO_SPAR | opts))
    source.validate()
    manifest = source.manifest()
    assert manifest and manifest == source.manifest() and all(len(s["sha256"]) == 64 for s in manifest)
    dialogue, = source.iter_records(limit=1)
    state, reply = _parse(dialogue)
    if name == "hifi_umi":
        assert "Test UMI" in dialogue["messages"][0]["content"]
        assert state["left_gripper"]["width"] == 3
        assert reply.steps[0]["left_gripper"]["width"] == 1.8


def test_extra_source_recipe_path(tmp_path):
    opts = NO_SPAR | {"extra_umi_sources": {"abc_130k": _extra("${DATA_DIR}/abc", 100)}}
    data = {"train": [{"name": "abc", "type": "spar_v7", "path": "unused", "options": opts}]}
    (spec,), _, _ = parse_datasets_config(data, {"DATA_DIR": str(tmp_path)})
    source = SparV7Source(spec.path, **spec.options)
    assert source.roots == {"abc_130k": tmp_path / "abc"}
    assert opts["extra_umi_sources"]["abc_130k"]["path"] == "${DATA_DIR}/abc"


def _stream(source, shards, cursor, rank=0, world=1):
    return v7.v7_packs(source, shards, None, rank=rank, world=world, worker=0, workers=1,
                       accumulation=27, cursor=cursor)


def test_swift_without_spar(tmp_path, monkeypatch):
    root = _write_shard(tmp_path, [_umi()])
    options = NO_SPAR | {"hy_umi_root": str(root), "hy_umi_percent": 100}
    spec = DatasetSpec(name="umi", type="spar_v7", swift_id="umi", path=str(root / "missing"), options=options)
    template = SimpleNamespace(max_length=16384, sequence_parallel_size=1, padding_free=True)
    stream = _swift_stream(spec, template, monkeypatch)
    from wmllm.trainer.backends.swift.packed_stream import _v7_reader_key

    assert len(_v7_reader_key(stream, 1)) == 64
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue", _encode)
    pack = next(iter(stream))
    assert parse_unified_delta_reply(pack[0]["reply"], arms=ARMS, think_mode="fast").subtask == "Lift"


def _encode(template, row, *args):
    return {"input_ids": [1] * 9000, "reply": row["messages"][-1]["content"]}


def test_single_shard_partition(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue", _encode)
    root = _write_shard(tmp_path, [_umi(str(i)) for i in range(16)])
    source = SparV7Source(".", hy_umi_root=root, **(NO_SPAR | {"hy_umi_percent": 100}))
    shards = source.manifest()
    labels = []
    for rank in range(4):
        stream = _stream(source, shards, {}, rank, 4)
        labels.extend(json.loads(pack[0]["reply"])["subtask"] for pack in islice(stream, 4))
    assert sorted(map(int, labels)) == list(range(16))


def test_exact_four_stream_resume(tmp_path, monkeypatch):
    import pyarrow as pa
    from pyarrow import parquet

    data, cpt = _prepare_spar(tmp_path)
    fineart = _write_shard(tmp_path / "fineart", [_fineart(None), _fineart("Move"), _fineart("Grasp")])
    umi = _write_shard(tmp_path / "umi", [_umi("Reach"), _umi("Lift")])
    honey = tmp_path / "honey"
    folder = honey / "a/b"
    folder.mkdir(parents=True)
    messages = [{"role": "user", "content": "<image>"}, {"role": "assistant", "content": "yes"}]
    table = pa.Table.from_pylist([{"data": [{"messages": messages}], "images": [{"bytes": png()}]}])
    parquet.write_table(table, folder / "train-0.parquet")
    source = SparV7Source(data / "v7", shards_root=cpt / "shards", fineart_root=fineart,
                          hy_umi_root=umi, honey_root=honey, decontaminate_honey=False)
    shards = source.manifest()
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue", _encode)
    monkeypatch.setattr(v7.spar_v6, "encoded_honey_dialogue", _encode)
    state = {}
    original = _stream(source, shards, state)
    list(islice(original, 19))
    saved = json.loads(json.dumps(state))
    assert saved["next_microstep"] == 19
    for name in source.permille:
        assert saved[name]["next"] and len(saved[name]["pending"]) == 3
    replay = _stream(source, shards, saved)
    for i in range(19, 53):
        actual = next(replay)
        assert next(original) == actual
        assert (actual[0]["reply"] == "yes") == (source.pack_kind(i) == "honey")
        assert json.dumps(state, sort_keys=True) == json.dumps(saved, sort_keys=True)


_LIBERO_TASK = "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate"
_SIM_VIEWS = {"calvin": ("agentview", "wrist"), "libero": ("agentview", "wrist"),
              "robocasa": ("left_view", "right_view", "wrist_view"), "robodojo": ("head", "left_wrist", "right_wrist")}


def _sim_row(suite="calvin", n=1, *, width=4.0, dw=0, marker=0):
    """Match the Parquet wire format, with asymmetric JPEGs and distinct per-turn positions."""
    frame = Image.new("RGB", (32, 16), "blue")
    frame.paste("red", (0, 0, 16, 16))
    jpeg = BytesIO()
    frame.save(jpeg, "JPEG", quality=95)
    ident = f"libero/libero_90/{_LIBERO_TASK}/demo_1" if suite == "libero" else f"{suite}/episode_{marker}"
    messages = [{"role": "system", "content": "## TASK\n\nPut the mug on the right plate.\n"}]
    images = []
    for i in range(n):
        state, delta = {}, {}
        for prefix in ("left_", "right_") if suite == "robodojo" else ("",):
            state[prefix + "arm"] = {"x": marker + i, "y": 1.5, "z": 25.1, "roll": 3.11, "pitch": 0.07, "yaw": 0.02}
            delta[prefix + "arm"] = {"x": i + 1, "y": 0, "z": -0.9, "roll": -0.17, "pitch": 0.05, "yaw": 0}
            state[prefix + "gripper"] = {"width": width}
            delta[prefix + "gripper"] = {"width": dw}
        content = [{"type": "text", "text": json.dumps(state) + "\n\nCamera frames follow."}]
        for view in _SIM_VIEWS[suite]:
            content.extend([{"type": "text", "text": f"[{view}]"}, {"type": "image", "image_index": len(images)}])
            images.append({"bytes": jpeg.getvalue(), "path": "unused.jpg"})
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": "```json\n" + json.dumps(delta) + "\n```",
                         "reasoning_content": "Goal: hidden. Stage: approach target (step 1/8). Next: (+3,-1,0)."})
    body = {"calvin": "franka_panda", "libero": "franka_panda", "robocasa": "franka_panda_omron",
            "robodojo": "arx_x5_bimanual"}
    return {"id": ident, "suite": suite, "task": "libero_90" if suite == "libero" else "Metadata fallback",
                "embodiment": body[suite], "replay_success": True, "turn_n": n, "masked_turns": [], "messages": messages, "images": images}


def _convert_sim(row, draw=50, turn=0, start=0, **options):
    return sim.sim_to_v7_dialogue(row, row["suite"], start, _Cut(draw, turn), **options)


@pytest.mark.parametrize("suite", ["robotwin2_clean", "robotwin2_rand", "other", "../libero"])
def test_sim_reject_unknown_suite_before_discovery(suite):
    with pytest.raises(ValueError):
        sim.admitted(suite, {})
    with pytest.raises(ValueError):
        SparV7Source(".", **ROOTS, spar_sim_percent={suite: 0})
    with pytest.raises(ValueError):
        SparV7Source(".", **ROOTS, extra_umi_sources={"sim_" + suite: _extra(".", 0)})


@pytest.mark.parametrize("options", [
    {"spar_sim_percent": 1}, {"spar_sim_percent": False}, {"spar_sim_percent": {"calvin": 0.05}},
    {"spar_sim_root": None}, {"spar_sim_root": "/data/robotwin2_clean"}, {"sim_window_turns": 0},
    {"sim_window_turns": True}, {"sim_libero_image_size": [256]}, {"sim_robodojo_image_size": (0, 360)},
    {"think_mode": "cot"},
])
def test_invalid_sim_options(options):
    with pytest.raises(ValueError):
        SparV7Source(".", **(NO_SPAR | {"spar_sim_root": ".", "spar_sim_percent": {"calvin": 100}} | options))


def test_sim_admission_and_eval_slug_spoofing():
    row = _sim_row("libero")
    assert sim.admitted("libero", row)
    assert not sim.admitted("calvin", row)
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert _convert_sim(dict(row, id=f"libero/{suite}/{_LIBERO_TASK}/demo_0")) is None
    assert len(sim.libero_eval_tasks()) == 40
    for task in (*sim.libero_eval_tasks(), "SCENE_", "STUDY_SCENE1_", "", "libero_90"):
        assert _convert_sim(dict(row, id=f"libero/libero_90/{task}/demo_0")) is None
    assert _convert_sim(dict(row, id=None)) is None
    for success in (False, 1, "True", None):
        assert _convert_sim(dict(_sim_row("robodojo"), replay_success=success, messages=None)) is None


@pytest.mark.parametrize("reasoning,expected", [
    ("Goal: get it. Stage: grasp. Next: (+4.2,-2,0).", "grasp"),
    ("Stage: release (step 2/7). Open gripper (+3.1).", "release"),
    ("Stage: continuous manipulation (2/51). arm large move", "continuous manipulation"),
    ("Continuing approach target at step 2/14: arm large move", "approach target"),
    ("Progress 3/9 (transport and align): lower by 5", "transport and align"),
    ("<think>Stage: final alignment. Next: roll +1.2</think>", "final alignment"),
    ("Next: move +0.4", None), ("Stage: (+2.0,0,0)", None), ("", None), (None, None),
])
def test_sim_clean_stage(reasoning, expected):
    stage = sim.subtask({"reasoning_content": reasoning})
    assert stage == expected
    assert not re.search(r"<think>|step |[/+\d]|Goal:|Next:", stage or "")


def test_sim_libero_controller_parity_and_rigid_transform(monkeypatch):
    from wmllm.eval.benchmarks.libero_delta import Controller as LiberoController
    from wmllm.eval.benchmarks.libero_delta import Target

    monkeypatch.setenv("WM_BENCHMARK_ENABLE_THINKING", "false")
    row = _sim_row("libero", width=8.2, dw=-1)
    result = _convert_sim(row)
    task = "put the red mug on the left plate"
    policy = LiberoController(task, "eef_delta_cm_rad_v4").policy
    assert result["messages"][0]["content"] == policy.system
    assert result["messages"][1]["content"].endswith("[ext1]<image>[wrist]<image>")
    for image in result["images"]:
        assert image.size == (256, 256)
        assert image.getpixel((10, 128))[2] > 240 and image.getpixel((245, 128))[0] > 240
    displayed, reply = _parse(result, arms=SINGLE)
    assert displayed["gripper"]["width"] == 8.0
    assert reply.steps[0]["gripper"]["width"] == -0.8
    assert "yaw" not in json.loads(result["messages"][-1]["content"])["action"]["arm"]
    # Evaluation applies a parsed delta to the exact measured flange, not its rounded prompt.
    offset = Rotation.from_euler("xyz", [3.11, .07, .02]).as_matrix()[:, 2] * 9.65
    xyz = [0, 1.5, 25.1] - offset
    for k, x in zip("xyz", xyz, strict=True):
        assert displayed["arm"][k] == round(x, 1)
        displayed["arm"][k] = x
    target = Target.from_delta(displayed, reply.steps[0], flange=True)
    assert math.dist(target.position, [1, 1.5, 24.2]) * 10 < 0.1
    assert target.width == pytest.approx(7.2)
    assert target.orientation.as_euler("xyz") == pytest.approx([2.94, .12, .02])
    assert all(im.size == (32, 16) for im in _convert_sim(row, libero_image_size=None)["images"])


@pytest.mark.parametrize("suite,views", [("calvin", ("ext1", "wrist")), ("robocasa", ("ext1", "ext2", "wrist"))])
def test_sim_panda_preserves_bytes_and_native_pose(suite, views):
    row = _sim_row(suite, width=7.8, dw=2)
    result = _convert_sim(row)
    state, reply = _parse(result, arms=SINGLE)
    assert state["arm"]["z"] == 25.1 and reply.steps[0]["arm"]["x"] == 1
    assert reply.steps[0]["gripper"]["width"] == 0.2
    assert result["messages"][0]["content"].endswith("Put the mug on the right plate.")
    assert result["messages"][1]["content"].endswith("".join(f"[{v}]<image>" for v in views))
    for before, after in zip(row["images"], result["images"], strict=True):
        assert before["bytes"] is after["bytes"] and after["path"] is None
    row["messages"][0]["content"] = ""
    assert _convert_sim(row)["messages"][0]["content"].endswith("Metadata fallback")
    row["messages"][1]["content"][1]["text"] = "[wrong_view]"
    with pytest.raises(ValueError, match="camera"):
        _convert_sim(row)


@pytest.mark.parametrize("draw", [0, 35, 50])
def test_sim_robodojo_unannotated(draw):
    row = _sim_row("robodojo", n=4, width=9, dw=-12)
    for answer in row["messages"][2::2]:
        answer.pop("reasoning_content")
    result = _convert_sim(row, draw)
    assert all(im.size == (480, 360) for im in result["images"])
    assert result["messages"][0]["content"].endswith("Put the mug on the right plate.")
    assert "ARX-X5" in result["messages"][0]["content"]
    for user, answer in zip(result["messages"][1::2], result["messages"][2::2], strict=True):
        assert control_request("adaptive", False, 4)[0] in user["content"]
        assert user["content"].endswith("[head]<image>[left_wrist]<image>[right_wrist]<image>")
        assert json.loads(user["content"].splitlines()[0])["left_gripper"]["width"] == 8.8
        reply = parse_unified_delta_reply(answer["content"], arms=ARMS, require_subtask=False)
        assert reply.payload_kind == "action" and reply.steps[0]["right_gripper"]["width"] == -8.8


def test_sim_masks_and_window_end():
    row = _sim_row(n=12)
    row["masked_turns"] = [1, 6, 7, 8, 9, 10, 11]
    for draw, turn in [(50, 0), (0, 6)]:
        result = _convert_sim(row, draw, turn)
        assert len(result["images"]) == 12 and len(result["messages"]) == 13
        assert [i for i, a in enumerate(result["messages"][2::2]) if a.get("loss") is False] == [1]
        final = parse_unified_delta_reply(result["messages"][-1]["content"], arms=SINGLE)
        assert len(final.steps) == 1 and final.steps[0]["arm"]["x"] == 6
    assert _convert_sim(row, start=8) is None
    row["masked_turns"] = [8]
    result = _convert_sim(row, 35, start=8)
    assert result["messages"][2]["loss"] is False
    assert [a["arm"]["x"] for a in parse_unified_delta_reply(result["messages"][-1]["content"],
                                                             arms=SINGLE).steps] == [10, 11]
    assert len(_convert_sim(row, 0, 6)["images"]) == 14
    assert len(json.loads(_convert_sim(row, 0, 6)["messages"][-1]["content"])["actions"]) == 2


@pytest.mark.parametrize("boundary", ["mask", "change", "missing"])
def test_sim_segments_observe_stage_and_mask_boundaries(boundary):
    row = _sim_row("libero", n=6)
    if boundary == "mask":
        row["masked_turns"] = [3]
    else:
        row["messages"][8]["reasoning_content"] = "Stage: release." if boundary == "change" else ""
    row["messages"][8]["content"] = "unread past the boundary"
    for image in row["images"][2:]:
        image["bytes"] = b"future images must not be decoded"
    for draw, kind, count in [(0, "actions", 3), (35, "rollout", 2)]:
        result = _convert_sim(row, draw)
        assert len(result["images"]) == 2 and len(result["messages"]) == 3
        assert "reasoning_content" not in str(result) and "<think>" not in str(result)
        assert "hidden" not in str(result) and "release" not in result["messages"][-1]["content"]
        _, reply = _parse(result, arms=SINGLE)
        assert reply.payload_kind == kind and len(reply.steps) == count
        if draw == 35:
            assert reply.outcomes == ({"arm": {"x": 1}},) * 2
    row["masked_turns"] = [2]
    _, reply = _parse(_convert_sim(row, 35), arms=SINGLE)
    assert reply.payload_kind == "action"


def test_sim_rollout_differences_precede_display_rounding():
    row = _sim_row("libero", n=3)
    middle = row["messages"][3]["content"][0]
    state = json.loads(middle["text"].splitlines()[0])
    state["arm"]["pitch"] = 0.12
    state["gripper"]["width"] = 3.5
    middle["text"] = json.dumps(state)
    _, plan = _parse(_convert_sim(row, 35), arms=SINGLE)
    # The first two flange x coordinates display as 0.7 and 2.1. Their physical difference is 1.47994.
    assert plan.outcomes == ({"arm": {"x": 1.5}, "gripper": {"width": -0.5}},
                             {"arm": {"x": 0.5}, "gripper": {"width": 0.5}})


def test_sim_contact_requires_fresh_observation():
    row = _sim_row(n=5, width=0.2, dw=-0.5)
    _, reply = _parse(_convert_sim(row, 0), arms=SINGLE)
    assert reply.payload_kind == "actions" and len(reply.steps) == 1
    assert reply.steps[0]["gripper"]["width"] == -0.2
    _, reply = _parse(_convert_sim(_sim_row(n=6, width=-0.1), 0), arms=SINGLE)
    assert len(reply.steps) == 4 and all(step["gripper"]["width"] == 0 for step in reply.steps)


def _write_sim(root, suite, index, rows, *, group_size=None):
    import pyarrow as pa
    from pyarrow import parquet

    path = root / suite / f"train-{index:05d}.parquet"
    path.parent.mkdir(exist_ok=True)
    table = pa.Table.from_pylist([dict(r, messages=json.dumps(r["messages"])) for r in rows])
    parquet.write_table(table, path, row_group_size=group_size)
    return path


def _sim_source(root, suite="calvin", **options):
    return SparV7Source(".", **NO_SPAR, spar_sim_root=root, spar_sim_percent={suite: 100}, **options)


def test_sim_robodojo_split_records_and_failures(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    rows = [_sim_row("robodojo", n=3, marker=i) for i in range(3)]
    for i, row in enumerate(rows):
        row.update(id=f"robodojo/stack_bowls/episode_001#w{i}", replay_success=i < 2)
    _write_sim(tmp_path, "robodojo", 0, rows)
    source = _sim_source(tmp_path, "robodojo", chunk_percent=100, rollout_percent=0)
    seen = set()
    for row in source.iter_records():
        seen.add(json.loads(row["messages"][1]["content"].splitlines()[0])["left_arm"]["x"])
        plan = parse_unified_delta_reply(row["messages"][-1]["content"], arms=ARMS)
        assert len(row["messages"]) // 2 + len(plan.steps) - 1 == 3
    assert seen == {0, 1}


def test_sim_metadata_index_and_48_reader_partition(tmp_path, monkeypatch):
    from pyarrow.parquet import ParquetFile

    cache = tmp_path / "cache"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    for shard in range(2):
        rows = [_sim_row(n=9, marker=10 * (25 * shard + j)) for j in range(25)]
        _write_sim(tmp_path, "calvin", shard, rows, group_size=10)
    source = _sim_source(tmp_path, chunk_percent=0, rollout_percent=0)
    manifest = source.manifest()
    reads, groups = [], []
    read, group = ParquetFile.read, ParquetFile.read_row_group

    def metadata(file, *, columns):
        reads.append(columns)
        return read(file, columns=columns)

    def media(file, index, *, columns):
        groups.append(index)
        return group(file, index, columns=columns)

    monkeypatch.setattr(ParquetFile, "read", metadata)
    monkeypatch.setattr(ParquetFile, "read_row_group", media)
    all_windows = []
    for reader in range(48):
        stream = v7._robot_stream(source, "sim_calvin", manifest, v7._RAW, reader, 48, {})
        indices = [json.loads(row["messages"][1]["content"].splitlines()[0])["arm"]["x"] for row in stream]
        assert len(indices) == 100 * (reader + 1) // 48 - 100 * reader // 48
        all_windows.extend(indices)
    assert sorted(all_windows) == [10*i + t for i in range(50) for t in (0, 8)]
    assert reads == [["id", "suite", "embodiment", "replay_success", "turn_n", "masked_turns"]] * 2
    assert len(list(cache.rglob("*.npz"))) == 1
    groups.clear()
    assert len(list(source.iter_records())) == 100 and len(groups) == 6
    assert len(list(_sim_source(tmp_path, sim_window_turns=3).iter_records())) == 150
    assert len(list(cache.rglob("*.npz"))) == 2


def test_sim_resume_key_and_serialized_cursor(tmp_path, monkeypatch):
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift.packed_stream import _v7_reader_key

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue", _encode)
    path = _write_sim(tmp_path, "calvin", 0, [_sim_row(n=n) for n in (11, 3, 9)], group_size=2)

    def key(**options):
        source = _sim_source(tmp_path, **options)
        stream = SimpleNamespace(source=source, shards=source.manifest(), template=None, world=48, accumulation=27)
        return _v7_reader_key(stream, 1)

    before = key()
    assert before == key(sim_libero_image_size=[256, 256])
    assert len({before, key(sim_window_turns=4), key(sim_libero_image_size=None),
                key(sim_robodojo_image_size=[240, 180])}) == 4
    with monkeypatch.context() as changed:
        original = Path.read_bytes
        changed.setattr(Path, "read_bytes", lambda p: original(p) + (b"#" if p == Path(sim.__file__) else b""))
        assert key() != before
    stamp = path.stat().st_mtime_ns
    os.utime(path, ns=(stamp, stamp + 1_000_000_000))
    assert key() != before
    source, cursor = _sim_source(tmp_path), {}
    original = _stream(source, source.manifest(), cursor)
    list(islice(original, 7))
    saved = json.loads(json.dumps(cursor))
    assert len(saved["sim_calvin"]["pending"]) == 3
    restored = _stream(source, source.manifest(), saved)
    for _ in range(17):
        assert json.dumps(next(original)) == json.dumps(next(restored))
        assert json.dumps(cursor) == json.dumps(saved)


def test_sim_disabled_by_default():
    default = SparV7Source(".", **ROOTS)
    assert default.permille == {"spar": 500, "fineart": 250, "hy_umi": 150, "honey": 100}
    for disabled in (0, 0.0, {}, {"calvin": 0}):
        other = SparV7Source(".", **ROOTS, spar_sim_percent=disabled)
        assert other.roots == default.roots and other._slots == default._slots


def test_fast_registration_and_protocol(tmp_path):
    from wmllm.dataset import WmFastV1Source, get_dataset_class
    from wmllm.eval.benchmarks.model_protocol import training_protocol

    opts = NO_SPAR | {"extra_umi_sources": {"other": _extra("${DATA_DIR}/other", 100)}}
    data = {"train": [{"name": "fast", "type": "wm_fast_v1", "path": "unused", "options": opts}]}
    (spec,), _, _ = parse_datasets_config(data, {"DATA_DIR": str(tmp_path)})
    assert get_dataset_class(spec.reader) is WmFastV1Source
    assert isinstance(WmFastV1Source(spec.path, **spec.options), SparV7Source)
    assert spec.options["extra_umi_sources"]["other"]["path"] == str(tmp_path / "other")
    assert training_protocol(data) == "eef_delta_cm_rad_v4"


def test_fast_swift_index_and_keys(tmp_path, monkeypatch):
    from wmllm.dataset import WmFastV1Source

    root = _write_shard(tmp_path, [_umi(str(i)) for i in range(6)])
    _write_strata(root, [0, 1, 2] * 2)
    opts = NO_SPAR | {"hy_umi_root": str(root), "hy_umi_percent": 100, "stratified_after_cycles": 2,
                      "use_strata_index": True}
    spec = DatasetSpec(name="fast", type="wm_fast_v1", swift_id="fast", path=str(root), options=opts)
    template = SimpleNamespace(max_length=16384, sequence_parallel_size=1, padding_free=True)
    stream = _swift_stream(spec, template, monkeypatch)
    assert isinstance(stream.source, WmFastV1Source)
    assert stream.source.strata["hy_umi"][0] == bytes([0, 1, 2] * 2)
    from wmllm.trainer.backends.swift.packed_stream import _v7_reader_key

    def key(**changes):
        source = WmFastV1Source(".", **(opts | changes))
        return _v7_reader_key(SimpleNamespace(source=source, shards=source.manifest(), template=template,
                                              world=1, accumulation=1), 1)

    keys = {key(), key(sim_offset_windows=True), key(stratified_after_cycles=3), key(use_strata_index=False),
            key(spar_embodiment_weights={"head": .25, "mid": 3.5, "priority": 4.5}), key(sim_max_epochs=8),
            key(honey_max_supervised_percent=10), key(honey_max_supervised_percent=10, honey_soft_supervised_percent=8)}
    _write_strata(root, [2, 1, 0] * 2)
    assert len(keys) == 8 and key() not in keys


@pytest.mark.parametrize("invalid", [
    {"sim_offset_windows": 1}, {"sim_offset_windows": True, "sim_window_turns": 7},
    {"stratified_after_cycles": True}, {"stratified_after_cycles": -1}, {"use_strata_index": 1},
    {"spar_embodiment_weights": {"head": 0}}, {"spar_embodiment_weights": {"head": 1, "mid": -1, "priority": 2}},
    {"sim_max_epochs": float("nan")}, {"sim_max_epochs": -1}, {"honey_max_supervised_percent": 101},
    {"honey_max_supervised_percent": 10, "honey_soft_supervised_percent": 11},
])
def test_fast_invalid_options(invalid):
    with pytest.raises(ValueError):
        v7.WmFastV1Source(".", **ROOTS, **invalid)


def test_fast_sim_prefix_offset_and_masks():
    row = _sim_row(n=17)
    row["masked_turns"] = [1, 6, 7, 16]
    assert list(sim.window_starts(row, 8, True)) == [0, 8, 4]
    base = _convert_sim(row, draw=0, sim_offset_windows=True)
    assert len(base["messages"]) == 13 and len(base["images"]) == 12
    assert [i for i, m in enumerate(base["messages"][2::2]) if m.get("loss") is False] == [1]
    assert all("action" in json.loads(m["content"]) for m in base["messages"][2::2])
    for draw, kind in ((69, "actions"), (70, "rollout")):
        window = _convert_sim(row, draw=draw, start=4, turn=4, sim_offset_windows=True)
        assert len(window["images"]) == 10
        assert kind in json.loads(window["messages"][-1]["content"])
        assert "hidden" not in str(window["messages"])
    # A masked outcome, stage boundary or missing current stage cannot form a rollout.
    for i in (8, 9):
        changed = deepcopy(row)
        changed["messages"][2 * i + 2]["reasoning_content"] = ""
        result = _convert_sim(changed, draw=70, start=4, turn=4, sim_offset_windows=True)
        assert "action" in json.loads(result["messages"][-1]["content"])
    assert _convert_sim(row, start=16, sim_offset_windows=True) is None
    assert list(sim.window_starts({"turn_n": 12, "masked_turns": list(range(4, 12))}, 8, True)) == [0]


def test_fast_sim_complete_metadata():
    from pyarrow.parquet import ParquetFile

    root = DATA / "SPAR-CoSFT-Sim/data"
    if not root.is_dir():
        pytest.skip("Requires SPAR-CoSFT-Sim")
    totals = Counter()
    base = clean = 0
    for suite in sim.SIM_SUITES:
        for file in sim.parquet_files(root / suite, suite):
            with ParquetFile(file) as reader:
                rows = reader.read(columns=sim._METADATA).to_pylist()
            for row in rows:
                if sim.admitted(suite, row):
                    masked = set(row["masked_turns"])
                    for start in sim.window_starts(row, 8, True):
                        totals[suite] += 1
                        if start % 8 == 0:
                            base += 1
                            clean += sum(i not in masked for i in range(start, min(start + 8, row["turn_n"])))
    assert totals == {"calvin": 7216, "robocasa": 60637, "libero": 17564, "robodojo": 65598}
    assert (sum(totals.values()), base, clean) == (151015, 90556, 645501)


def _write_strata(root, groups):
    audit = root / "audit"
    audit.mkdir(exist_ok=True)
    (audit / "strata.json").write_text(json.dumps({"target_epochs": [2.25, 3, 4]}))
    (audit / "strata_uint8.bin").write_bytes(bytes(groups))


def _one_pack(template, row):
    return {"input_ids": [1] * 16384, "labels": [-100] * 16380 + [1, 2, 3, 4],
            "reply": row["messages"][-1]["content"]}


def test_fast_stratified_full_coverage_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue", _one_pack)
    root = _write_shard(tmp_path, [_umi(str(i)) for i in range(48)])
    _write_strata(root, [0, 1, 2] * 16)
    source = v7.WmFastV1Source(".", hy_umi_root=root, use_strata_index=True, stratified_after_cycles=2,
                               **(NO_SPAR | {"hy_umi_percent": 100}))
    shards = source.manifest()

    def labels(stream, n):
        return [int(json.loads(next(stream)[0]["reply"])["subtask"]) for _ in range(n)]

    for rank in range(2):
        state = {}
        stream = _stream(source, shards, state, rank, 2)
        for _ in range(2):
            assert sorted(labels(stream, 24)) == list(range(rank, 48, 2))
        heads = []
        for _ in range(8):
            batch = labels(stream, 13)
            assert len(set(batch)) == 13 and Counter(i % 3 for i in batch) == {0: 1, 1: 4, 2: 8}
            heads.extend(i for i in batch if i % 3 == 0)
        assert len(set(heads)) == 8
        labels(stream, 4)
        saved = json.loads(json.dumps(state))
        restored = _stream(source, shards, saved, rank, 2)
        assert labels(stream, 35) == labels(restored, 35)
        assert state == saved


def test_fast_strata_missing_and_corrupt(tmp_path, monkeypatch):
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue", _one_pack)
    root = _write_shard(tmp_path, [_umi(str(i)) for i in range(3)])
    options = NO_SPAR | {"hy_umi_percent": 100, "hy_umi_root": root,
                         "use_strata_index": True, "stratified_after_cycles": 0}
    source = v7.WmFastV1Source(".", **options)
    stream = _stream(source, source.manifest(), {})
    assert {json.loads(next(stream)[0]["reply"])["subtask"] for _ in range(3)} == {"0", "1", "2"}
    _write_strata(root, [0, 1])
    source = v7.WmFastV1Source(".", **options)
    with pytest.raises(ValueError, match="strata index"):
        next(_stream(source, source.manifest(), {}))
    _write_strata(root, [0, 3, 1])
    with pytest.raises(ValueError, match="strata index"):
        v7.WmFastV1Source(".", **options).manifest()


def test_fast_spar_embodiment_rotation(monkeypatch):
    tags = ["dualarm3cam_agibot", "oxe_droid", "robocoin_piper"]
    assert [v7._embodiment_group(tag) for tag in tags] == [0, 1, 2]
    assert [v7._embodiment_group(tag) for tag in ("robomind_franka_1rgb", "robomind_franka_3rgb",
                                                "robomind_franka_dual", "robomind_agilex")] == [1, 2, 2, 2]
    weights = {"head": .25, "mid": 1, "priority": 2}
    source = v7.WmFastV1Source(".", shards_root=".", stratified_after_cycles=2, spar_embodiment_weights=weights,
                               **(NO_SPAR | {"spar_percent": 100}))
    shards = [{"stream": "spar", "embodiment": tag} for tag in tags]
    units = [(i, j) for i in range(3) for j in range(8)]
    monkeypatch.setattr(v7, "_spar_reader", lambda *_: (units, lambda *_: [0], lambda key, rng: key))
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue",
                        lambda template, row: {"input_ids": [1] * 16384, "key": row})
    stream = _stream(source, shards, {})
    for cycle in range(4):
        batch = [next(stream)[0]["key"] for _ in range(24 if cycle < 2 else 13)]
        assert all(k[0] == cycle for k in batch)
        assert len(batch) == len(set(batch))
        assert Counter(k[1] for k in batch) == ({0: 8, 1: 8, 2: 8} if cycle < 2 else {0: 1, 1: 4, 2: 8})


def test_fast_sim_guard_flush_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue",
                        lambda template, row: {"input_ids": [1] * 5000, "labels": [-100] * 4999 + [7],
                                               "text": row["messages"][1]["content"]})
    _write_sim(tmp_path, "calvin", 0, [_sim_row(n=12)])
    root = _write_shard(tmp_path / "umi", [_umi()])
    source = v7.WmFastV1Source(".", spar_sim_root=tmp_path, spar_sim_percent={"calvin": 90},
                               sim_offset_windows=True, sim_max_epochs=8, hy_umi_root=root,
                               **(NO_SPAR | {"hy_umi_percent": 10}))
    shards, cursor = source.manifest(), {}
    stream = _stream(source, shards, cursor)
    while cursor.get("sim_calvin", {}).get("exposed_windows", 0) < 18:
        next(stream)
    saved = json.loads(json.dumps(cursor))
    assert saved["sim_calvin"]["pending"]
    replay = _stream(source, shards, saved)
    for _ in range(20):
        assert next(stream) == next(replay)
        assert json.dumps(cursor) == json.dumps(saved)
    state = cursor["sim_calvin"]
    assert state["max_windows"] == state["exposed_windows"] == state["supervised_tokens"] == 24
    assert state["total_tokens"] == 120000 and not state["pending"] and cursor["rerouted"] > 0
    assert cursor["hy_umi"]["packs"] + state["packs"] == cursor["next_microstep"]


def test_fast_honey_guard_candidate_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(v7.spar_v5, "encoded_v5_dialogue", _one_pack)
    root = _write_shard(tmp_path / "umi", [_umi()])

    def honey(source, template, rank, readers, cursor):
        i = cursor.get("next", 0)
        while True:
            i += 1
            cursor["next"] = i
            yield [{"input_ids": [i] * 20, "labels": [-100] * 12 + [i] * 8}]

    monkeypatch.setattr(v7.spar_v6, "_honey_packs", honey)
    source = v7.WmFastV1Source(".", hy_umi_root=root, honey_root=tmp_path, decontaminate_honey=False,
                               honey_max_supervised_percent=10, honey_soft_supervised_percent=9,
                               **(NO_SPAR | {"hy_umi_percent": 90, "honey_percent": 10}))
    shards = [v7._descriptor("hy_umi", root / "train/data.jsonl", 0, "legacy_v7")]
    cursor = {}
    stream = _stream(source, shards, cursor)
    while not cursor.get("rerouted"):
        next(stream)
        assert cursor["next_microstep"] < 100
    saved = json.loads(json.dumps(cursor))
    replay = _stream(source, shards, saved)
    previous = cursor["honey"]["next"]
    for _ in range(180):
        pack = next(stream)
        assert pack == next(replay) and json.dumps(cursor) == json.dumps(saved)
        if "reply" not in pack[0]:
            previous += 1
            assert pack[0]["input_ids"][0] == previous
            assert 9 * cursor["honey"]["supervised_tokens"] <= cursor["hy_umi"]["supervised_tokens"]
    assert cursor["honey"]["packs"] == previous > 2
    assert cursor["honey"]["supervised_tokens"] == 8 * previous
    assert cursor["honey"]["total_tokens"] == 20 * previous
    assert cursor["honey"]["packs"] + cursor["hy_umi"]["packs"] == cursor["next_microstep"]


@pytest.mark.parametrize("fps", [30, 90])
def test_fast_builder_raw_timestamps_and_cache(fps, tmp_path):
    import numpy as np

    from tools.data import build_wm_fast_v1 as build

    raw = np.arange(fps * 2935)
    times = (raw / fps).astype(np.float32)
    assert np.max(np.abs(times - raw / fps)) > 1e-4
    assert build.aligned_timestamps(times, fps)
    times[-1] = times[-2]
    assert not build.aligned_timestamps(times, fps)
    meta = {"episode": 7, "source_fps": fps}
    cache = tmp_path / "fineart_history/images"
    (cache / "ep00007").mkdir(parents=True)
    assert build.cache_roots(tmp_path, meta) == ([cache] if fps == 30 else [])


def test_fast_builder_gapped_physical_rows_and_hash():
    import numpy as np

    from tools.data import build_wm_fast_v1 as build

    assert build.episode_runs(np.array([9, 9, 13, 27, 27])) == [(9, 0, 2), (13, 2, 3), (27, 3, 5)]
    with pytest.raises(ValueError, match="Disjoint"):
        build.episode_runs(np.array([9, 13, 9]))
    state = np.zeros((4, 2, 8), dtype=np.float32)
    state[:, :, 6] = 1
    before = build.state_hash(state)
    state[1, :, 3:7] *= -1
    assert build.state_hash(state) == before and state[1, 0, 6] == -1
    state[1, 0, 7] += 1
    assert build.state_hash(state) != before


def test_fast_builder_priorities_and_exact_exposure():
    from tools.data import build_wm_fast_v1 as build

    tasks = {"把书放回书架": 10000, "打开收纳箱盖子": 10000, "将杯子放回柜子": 40,
             "将两只袜子夹取到适合操作的位置": 8000, "折袖子": 60, "将试管插入试管架": 8000,
             "将颗粒扫进簸箕": 10000, "将工具传给左夹爪": 9000}
    assert list(build.task_groups("hy_umi", tasks, None).values()) == [0, 1, 1, 2, 2, 2, 2, 2]
    ids = bytes([0] * 120 + [1] * 13 + [2] * 40)
    meta = build.strata_metadata("fineart", ids, None)
    assert meta["counts"] == [120, 13, 40]
    assert sum(n * e for n, e in zip(meta["counts"], meta["target_epochs"], strict=True)) == pytest.approx(
        1202688 * 6.771)


def test_fast_builder_journal_and_checksum(tmp_path):
    from tools.data import build_wm_fast_v1 as build

    journal, image = tmp_path / "episode.done", tmp_path / "sample.jpg"
    draws = []

    def extract():
        draws.append(1)
        build.atomic(image, b"image")

    build.progress(journal, "first", [image], extract)
    build.progress(journal, "first", [image], extract)
    assert len(draws) == 1
    image.unlink()
    build.progress(journal, "first", [image], extract)
    build.progress(journal, "second", [image], extract)
    assert len(draws) == 3 and not list(tmp_path.glob("*.pending"))
    audit = tmp_path / "audit"
    audit.mkdir()
    build.atomic(audit / "scan_manifest.json", {"source": "fineart", "hashes": {"index": "bad"}})
    (audit / "index").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        build.materialize("fineart", tmp_path, tmp_path, 1)
    assert not (tmp_path / "train").exists()


def _scan_episode(ep, *, umi=False, validation=False, history=True):
    meta = {"episode": ep, "validation": validation}
    if umi:
        meta["table"] = "table_006"
    frames = {7: [12 if umi else 7 / 30, [None] * 3]}
    if history:
        frames[0] = [0, [None] * 3]
    keys = ("history_row", "row") if umi else ("raw_history_frame", "raw_frame")
    window = {keys[0]: 0 if history else None, keys[1]: 7, "messages": _event(11 if history else 8)["messages"][1:]}
    return {"meta": meta, "frames": frames, "windows": [window]}


def _frozen_part(dest, episodes, *, skip=()):
    from tools.data import build_wm_fast_v1 as build

    umi = "table" in episodes[0]["meta"]
    stem = "table_006-000000" if umi else "file-000"
    audit = dest / "audit"
    path = audit / "parts" / f"{stem}.jsonl.gz"
    path.parent.mkdir(parents=True)
    journal = audit / "progress" / stem
    journal.mkdir(parents=True)
    records = []
    totals = {"train": Counter(), "validation": Counter()}
    with gzip.open(path, "wt") as out:
        for j, episode in enumerate(episodes):
            print(build.compact(episode), file=out)
            meta, windows = episode["meta"], episode["windows"]
            history = sum(len(w["messages"]) == 4 for w in windows)
            records.append(dict(meta, tasks=["task"] * len(windows), history=history))
            if j not in skip:
                totals["validation" if meta["validation"] else "train"].update(windows=len(windows), with_history=history)
    build.atomic(path.with_suffix(".index"), records)
    part = {"file": str(path.relative_to(audit)), "sha256": build.digest(path), "skip": list(skip)}
    build.atomic(audit / "system.json", _event()["messages"][0])
    build.atomic(audit / "scan_summary.json", totals)
    _write_strata(dest, [0] * totals["train"]["windows"])
    files = ["system.json", "scan_summary.json", "strata.json", "strata_uint8.bin"]
    if umi:
        build.atomic(audit / "tables.json", [{"table": "table_006", "version": 11, "complete": True}])
        files.append("tables.json")
    build.atomic(audit / "scan_manifest.json", {
        "source": "hy_umi" if umi else "fineart", "parts": [part], "hashes": {f: build.digest(audit / f) for f in files},
    })
    return part, journal


def _guard_legacy_jpegs(monkeypatch):
    original = Path.stat

    def stat(path, *args, **kwargs):
        if path.suffix == ".jpg":
            pytest.fail(f"Unexpected JPEG stat: {path}")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)


def test_fast_fineart_pack_publication_and_recovery(tmp_path, monkeypatch):
    from tools.data import build_wm_fast_v1 as build

    dest = tmp_path / "wm_fast_v1/fineart_history"
    legacy, fresh = _scan_episode(7, history=False), _scan_episode(8)
    hit = "../../../cache/img.jpg"
    legacy["frames"][7][1][0] = fresh["frames"][0][1][0] = hit
    fresh["windows"].append(_scan_episode(8, history=False)["windows"][0])
    part, journal = _frozen_part(dest, [legacy, _scan_episode(9), fresh], skip=[1])
    (journal / "ep00007.done").write_text(part["sha256"] + "\n")
    (journal / "ep00008.done").write_text("stale")
    (journal / "train.pending").write_text("interrupted")
    (journal / "test.pending").touch()
    images = [_jpeg(i) for i in range(6)]
    images[3] = _dark_jpeg()
    calls = []

    def extract(raw, meta, frames):
        assert meta["episode"] == 8 and set(frames) == {0, 7}
        calls.append(8)
        for i in range(3):
            for k in (0, 7):
                if not frames[k][1][i]:
                    yield i, k, images[3 * int(k == 7) + i]

    digest = build.digest

    def checked_digest(path):
        assert path.suffix != ".bin" or path.name == "strata_uint8.bin"
        return digest(path)

    # Run the actual publisher without bootstrapping the cloud geometry worker in a forkserver.
    monkeypatch.setattr(build, "ProcessPoolExecutor", lambda n, **kw: build.ThreadPoolExecutor(n))
    monkeypatch.setattr(build, "extract_video_bytes", extract)
    monkeypatch.setattr(build, "digest", checked_digest)
    _guard_legacy_jpegs(monkeypatch)
    build.materialize("fineart", tmp_path, dest, 1)
    assert calls == [8] and (journal / "ep00008.done").read_text() == "stale"
    assert (journal / "part.done").read_text().strip() == part["sha256"]
    pack = dest / "packs/file-000.bin"
    data = pack.read_bytes()
    assert data == b"".join(images[i] for i in (3, 1, 4, 2, 5))
    info = json.loads((journal / "pack.done").read_bytes())
    index = (journal / "pack_index.json").read_bytes()
    assert info["sha256"] == hashlib.sha256(data).hexdigest()
    assert info["index_sha256"] == hashlib.sha256(index).hexdigest()
    assert info["skip"] == [1] and info["part_sha256"] == part["sha256"]
    refs = json.loads(index)
    assert refs["8:7:0"] == f"../packs/file-000.bin@0:{len(images[3])}"
    assert len(refs) == info["images"] == 5
    audit = dest / "audit"
    counts = json.loads((audit / "counts.json").read_bytes())
    assert counts == {"train": {"samples": 3, "images": 12, "with_history": 1}, "test": {},
                      "packs": {"files": 1, "bytes": len(data), "images": 5}}
    sums = (audit / "SHA256SUMS").read_text()
    assert f"{info['sha256']}  packs/file-000.bin\n" in sums
    for line in sums.splitlines():
        expected, path = line.split("  ", 1)
        assert digest(dest / path) == expected
    published = (dest / "train/train.jsonl").read_bytes()
    old, current, repeat = map(json.loads, published.splitlines())
    assert old["images"] == [hit, *["../images/" + n for n in build.filenames({"episode": 7}, 7)[1:]]]
    assert current["images"] == [hit, refs["8:0:1"], refs["8:0:2"], *repeat["images"]]
    assert repeat["images"] == [refs[f"8:7:{i}"] for i in range(3)]
    assert (dest / "test/validation.jsonl").read_bytes() == b""

    # Prove fast resume never needs the gzip payload or any pack reads.
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path != pack
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", guarded_open)
        guard.setattr(build, "_episodes", lambda *_: pytest.fail("Replayed committed scan"))
        build.materialize("fineart", tmp_path, dest, 1)
        assert (audit / "SHA256SUMS").read_text() == sums
        assert json.loads((audit / "counts.json").read_bytes()) == counts
    (journal / "part.done").unlink()
    (journal / "test.jsonl").unlink()
    (journal / "train.jsonl").write_text("old generation")
    build.materialize("fineart", tmp_path, dest, 1)
    assert calls == [8] and (dest / "train/train.jsonl").read_bytes() == published
    assert (audit / "SHA256SUMS").read_text() == sums
    assert not list(dest.rglob("*.pending"))

    # Only the builder must avoid JPEG stats. The reader resolves legacy filenames as usual.
    monkeypatch.undo()
    source = v7.WmFastV1Source(".", **(NO_SPAR | {
        "fineart_root": dest, "fineart_percent": 100, "use_strata_index": True, "stratified_after_cycles": 2,
    }))
    try:
        records = list(source.iter_records())
        assert len(records) == 3 and source.strata["fineart"][0] == bytes(3)
        row, = [r for r in records if len(r["messages"]) == 5]
        assert row["messages"][2]["loss"] is False
        assert row["images"] == [str(tmp_path / "cache/img.jpg"),
                                 *[{"bytes": b, "path": None} for b in images[1:]]]
    finally:
        adapters._POOL.close([str(pack.resolve())])


@pytest.mark.parametrize("committed", [True, False])
def test_fast_materialize_clears_pending_on_resume(tmp_path, monkeypatch, committed):
    from tools.data import build_wm_fast_v1 as build

    part, journal = _frozen_part(tmp_path, [_scan_episode(3, history=False)])
    monkeypatch.setattr(build, "extract_video_bytes", lambda *_: [(i, 7, _jpeg(i)) for i in range(3)])
    args = {"dest": tmp_path, "raw": None, "versions": {}}
    result = build.materialize_part(part, **args)
    pack = tmp_path / "packs/file-000.bin"
    train = journal / "train.jsonl"
    original = pack.read_bytes(), train.read_bytes()
    if not committed:
        (journal / "part.done").unlink()
        train.unlink()
    for path in (pack.with_suffix(".bin.pending"), journal / "train.pending", journal / "test.pending"):
        path.write_bytes(b"interrupted")
    monkeypatch.setattr(build, "extract_video_bytes", lambda *_: pytest.fail("Rebuilt a valid pack"))
    assert build.materialize_part(part, **args) == result
    assert (pack.read_bytes(), train.read_bytes()) == original
    assert not list(tmp_path.rglob("*.pending"))


@pytest.mark.parametrize("sidecar", ["present", "absent", "short"])
def test_fast_legacy_part_upgrade(tmp_path, monkeypatch, sidecar):
    from tools.data import build_wm_fast_v1 as build

    episodes = [_scan_episode(2), _scan_episode(4), _scan_episode(12, validation=True, history=False)]
    part, journal = _frozen_part(tmp_path, episodes, skip=[1])
    index = (tmp_path / "audit" / part["file"]).with_suffix(".index")
    if sidecar == "absent":
        index.unlink()
    elif sidecar == "short":
        build.atomic(index, json.loads(index.read_bytes())[:1])
    for ep in (2, 12):
        (journal / f"ep{ep:05d}.done").write_text(part["sha256"] + "\n")
    for split, version in (("train", 11), ("test", 8)):
        (journal / f"{split}.jsonl").write_text(json.dumps(_event(version)) + "\n")
    _guard_legacy_jpegs(monkeypatch)
    monkeypatch.setattr(build, "_pack_plan", lambda *_: pytest.fail("Unnecessary replay"))
    monkeypatch.setattr(build, "extract_video_bytes", lambda *_: pytest.fail("Decoded legacy MP4"))
    if sidecar == "present":
        monkeypatch.setattr(build, "_episodes", lambda *_: pytest.fail("Unnecessary gzip scan"))
    start = perf_counter()
    result = build.materialize_part(part, dest=tmp_path, raw=None, versions={})
    elapsed = perf_counter() - start
    assert elapsed < 0.1
    assert result == (journal, {"train": Counter(samples=1, images=6, with_history=1),
                                "test": Counter(samples=1, images=3, with_history=0)})
    assert (journal / "part.done").read_text().strip() == part["sha256"]
    if sidecar != "short":
        monkeypatch.setattr(build, "_legacy_markers", lambda *_: pytest.fail("Rechecked legacy markers"))
        assert build.materialize_part(part, dest=tmp_path, raw=None, versions={}) == result
    assert not (tmp_path / "packs").exists()


@pytest.mark.parametrize("mode", ["cached", "legacy", "skipped"])
def test_fast_no_pack_needed(tmp_path, monkeypatch, mode):
    from tools.data import build_wm_fast_v1 as build

    episode = _scan_episode(12, history=False)
    if mode == "cached":
        episode["frames"][7][1] = _event(8)["images"]
    part, journal = _frozen_part(tmp_path, [episode], skip=[0] if mode == "skipped" else [])
    if mode == "legacy":
        (journal / "ep00012.done").write_text(part["sha256"])
    monkeypatch.setattr(build, "extract_video_bytes", lambda *_: pytest.fail("Unwanted decode"))
    for _ in range(2):
        for name in ("pack.done", "pack_index.json"):
            (journal / name).write_text("stale")
        _, counts = build.materialize_part(part, dest=tmp_path, raw=None, versions={})
        assert counts["train"]["samples"] == int(mode != "skipped")
        assert not (tmp_path / "packs").exists()
        assert not list(journal.glob("pack*"))
        assert (journal / "part.done").is_file()


@pytest.mark.parametrize("damage", ["size", "skip", "index", "keys", "journal", "short", "marker"])
def test_fast_corrupt_pack_recovery(tmp_path, monkeypatch, damage):
    from tools.data import build_wm_fast_v1 as build

    part, journal = _frozen_part(tmp_path, [_scan_episode(3, history=False)])
    jpeg = _jpeg(0)
    calls = []

    def extract(*args):
        calls.append(1)
        return [(i, 7, jpeg) for i in range(3)]

    monkeypatch.setattr(build, "extract_video_bytes", extract)
    args = {"dest": tmp_path, "raw": None, "versions": {}}
    result = build.materialize_part(part, **args)
    pack = tmp_path / "packs/file-000.bin"
    done = journal / "pack.done"
    index = journal / "pack_index.json"
    train = journal / "train.jsonl"
    original = [p.read_bytes() for p in (pack, done, index, train)]
    if damage == "size":
        pack.write_bytes(jpeg)
    elif damage == "skip":
        build.atomic(done, dict(json.loads(done.read_bytes()), skip=[2]))
    elif damage in ("index", "keys"):
        (journal / "part.done").unlink()
        index.write_bytes(index.read_bytes().replace(b"3:7:1", b"3:9:1"))
        if damage == "keys":
            build.atomic(done, dict(json.loads(done.read_bytes()), index_sha256=build.digest(index)))
    elif damage == "marker":
        done.write_text("malformed")
    else:
        train.write_bytes(b"{" if damage == "journal" else b"")
    assert build.materialize_part(part, **args) == result
    assert len(calls) == (1 if damage in ("journal", "short") else 2)
    assert [p.read_bytes() for p in (pack, done, index, train)] == original


def _mock_lance(monkeypatch, images, *, bad_column=None):
    from tools.data import build_wm_fast_v1 as build

    batches = []

    def take(ids, *, columns):
        batches.append(ids)
        assert columns == [*["observation_images_cam_" + v for v in build.VIEWS], "episode_index", "frame_index"]
        rows = []
        for k in ids:
            row = dict(zip(columns, [*images, 19, k + 5], strict=True))
            if bad_column:
                row[bad_column] += 1
            rows.append(row)
        return SimpleNamespace(to_pylist=lambda: rows)

    def open_table(raw, name, version):
        assert (name, version) == ("table_006", 11)
        return SimpleNamespace(take=take)

    monkeypatch.setattr(build, "open_table", open_table)
    return batches


def test_fast_lance_batches_and_legacy_chunks(tmp_path, monkeypatch):
    from tools.data import build_wm_fast_v1 as build

    episode = _scan_episode(19, umi=True, history=False)
    keys = [3 * i + 5 for i in range(1024 + 513)]
    hit = "../../../cache/left.jpg"
    # Reverse scan order and add a fully cached row before the legacy boundary.
    episode["frames"] = {k: [k + 5, [None, hit, None]] for k in reversed(keys)}
    episode["frames"][6] = [11, [hit] * 3]
    episode["windows"] = [dict(episode["windows"][0], row=k) for k in (keys[-1], keys[0], keys[1023], keys[1024], 6)]
    part, journal = _frozen_part(tmp_path, [episode])
    (journal / "rows-0.done").write_text(part["sha256"])
    (journal / "rows-1024.done").write_text("stale")
    _guard_legacy_jpegs(monkeypatch)
    images = [_jpeg(i) for i in range(3)]
    batches = _mock_lance(monkeypatch, images)
    opts = {"dest": tmp_path, "raw": None, "versions": {"table_006": 11}}
    result = build.materialize_part(part, **opts)
    assert result[1]["train"] == Counter(samples=5, images=15, with_history=0)
    assert batches == [keys[1024:1536], keys[1536:]]
    assert (journal / "rows-1024.done").read_text() == "stale"
    first, old, boundary, new, cached = map(json.loads, (journal / "train.jsonl").read_bytes().splitlines())
    for row, k in ((old, keys[0]), (boundary, keys[1023])):
        names = build.filenames(episode["meta"], k)
        assert row["images"] == ["../images/" + names[0], hit, "../images/" + names[2]]
    index = json.loads((journal / "pack_index.json").read_bytes())
    assert set(index) == {f"{k}:{i}" for k in keys[1024:] for i in (0, 2)}
    assert cached["images"] == [hit] * 3
    for row, k in ((new, keys[1024]), (first, keys[-1])):
        assert row["images"] == [index[f"{k}:0"], hit, index[f"{k}:2"]]
    pack = tmp_path / "packs/table_006-000000.bin"
    assert pack.read_bytes() == (images[0] + images[2]) * 513
    assert json.loads((journal / "pack.done").read_bytes())["sha256"] == build.digest(pack)
    (journal / "part.done").unlink()
    assert build.materialize_part(part, **opts) == result
    assert build.materialize_part(part, **opts) == result
    assert len(batches) == 2


@pytest.mark.parametrize("failure", [
    "episode_index", "frame_index", "corrupt", "missing_soi", "missing_eoi", "empty", "oversized", "non_bytes",
])
def test_fast_lance_rejects_invalid_rows(tmp_path, monkeypatch, failure):
    from tools.data import build_wm_fast_v1 as build

    row = _scan_episode(19, umi=True, history=False)
    row["frames"][7][1][1] = "../../../cache/left.jpg"
    part, journal = _frozen_part(tmp_path, [row])
    images = [_jpeg(i) for i in range(3)]
    bad_column = failure if failure.endswith("_index") else None
    if failure == "corrupt":
        images[2] = b"\xff\xd8corrupt\xff\xd9"
    elif failure == "missing_soi":
        images[2] = images[2][2:]
    elif failure == "missing_eoi":
        images[2] = images[2][:-2]
    elif failure == "empty":
        images[2] = b""
    elif failure == "oversized":
        images[2] = images[2].ljust(32 * 1024 * 1024 - 1, b"\0") + b"\xff\xd9"
    elif failure == "non_bytes":
        images[2] = bytearray(images[2])
    _mock_lance(monkeypatch, images, bad_column=bad_column)
    error = "Lance row mismatch at table_006/7" if bad_column else "Invalid image at table_006/7/right_wrist"
    with pytest.raises(ValueError, match=error):
        build.materialize_part(part, dest=tmp_path, raw=None, versions={"table_006": 11})
    assert not (tmp_path / "packs/table_006-000000.bin").exists()
    assert not list(journal.glob("*.done")) and not list(journal.glob("*.jsonl"))


@pytest.mark.parametrize("case", ["dark", "black", "white", "duplicate", "resized", "grayscale", "cached_corrupt"])
def test_fast_lance_preserves_camera_bytes(tmp_path, monkeypatch, case):
    from tools.data import build_wm_fast_v1 as build

    row = _scan_episode(19, umi=True, history=False)
    images = [_jpeg(i) for i in range(3)]
    if case == "dark":
        images[1] = _dark_jpeg()
    elif case in ("black", "white"):
        images[1] = _jpeg_bytes(Image.new("RGB", (424, 240), case))
    elif case == "duplicate":
        images[1] = images[0]
    elif case == "resized":
        images[1] = _jpeg_bytes(Image.linear_gradient("L").resize((640, 360)).convert("RGB"))
    elif case == "grayscale":
        images[1] = _jpeg_bytes(Image.linear_gradient("L"))
    elif case == "cached_corrupt":
        row["frames"][7][1][1] = "../../../cache/left.jpg"
        images[1] = b"corrupt"
    part, journal = _frozen_part(tmp_path, [row])
    _mock_lance(monkeypatch, images)
    build.materialize_part(part, dest=tmp_path, raw=None, versions={"table_006": 11})

    pack = tmp_path / "packs/table_006-000000.bin"
    expected = {}
    refs = row["frames"][7][1].copy()
    data = b""
    for camera, image in enumerate(images):
        if not refs[camera]:
            refs[camera] = f"../packs/{pack.name}@{len(data)}:{len(image)}"
            expected[f"7:{camera}"] = refs[camera]
            data += image
    assert pack.read_bytes() == data
    assert json.loads((journal / "pack_index.json").read_bytes()) == expected
    assert json.loads((journal / "train.jsonl").read_bytes())["images"] == refs


def test_fast_builder_duplicate_stems(tmp_path):
    from tools.data import build_wm_fast_v1 as build

    part, _ = _frozen_part(tmp_path, [_scan_episode(7)])
    manifest = tmp_path / "audit/scan_manifest.json"
    build.atomic(manifest, dict(json.loads(manifest.read_bytes()), parts=[part, part]))
    with pytest.raises(ValueError, match="Duplicate part stem"):
        build.materialize("fineart", tmp_path, tmp_path, 2)


def _frozen_fineart_parts(dest, stems):
    from tools.data import build_wm_fast_v1 as build

    audit = dest / "audit"
    (audit / "parts").mkdir(parents=True)
    parts = []
    for i, stem in enumerate(stems):
        path = audit / f"parts/{stem}.jsonl.gz"
        with gzip.open(path, "wt") as out:
            print(build.compact(_scan_episode(2 * i, history=False)), file=out)
            print(build.compact(_scan_episode(2 * i + 1, validation=True, history=False)), file=out)
        parts.append({"file": str(path.relative_to(audit)), "sha256": build.digest(path), "skip": []})
    build.atomic(audit / "system.json", _event()["messages"][0])
    build.atomic(audit / "scan_summary.json", {name: {"windows": len(parts)} for name in build.SPLITS.values()})
    build.atomic(audit / "scan_manifest.json", {"source": "fineart", "parts": parts, "hashes": {}})


def test_fast_materialize_publishes_in_manifest_order(tmp_path, monkeypatch, capsys):
    from tools.data import build_wm_fast_v1 as build

    stems = [f"file-{i:03d}" for i in (4, 1, 8, 6, 2, 3, 7, 0, 5, 10, 9)]
    _frozen_fineart_parts(tmp_path, stems)
    gates = [Event() for _ in stems]
    jpeg = _jpeg(0)

    def extract(raw, meta, frames):
        assert gates[meta["episode"] // 2].wait(10)
        return [(i, 7, jpeg) for i in range(3)]

    def reverse_completion(futures):
        completed = as_completed(futures, timeout=10)
        for gate in reversed(gates):
            gate.set()
            yield next(completed)

    monkeypatch.setattr(build, "ProcessPoolExecutor", lambda n, **kw: build.ThreadPoolExecutor(n))
    monkeypatch.setattr(build, "extract_video_bytes", extract)
    monkeypatch.setattr(build, "as_completed", reverse_completion)
    build.materialize("fineart", tmp_path, tmp_path, len(stems))
    assert capsys.readouterr().out.splitlines()[:2] == ["fineart 10/11 parts", "fineart 11/11 parts"]
    packs = [f"packs/{stem}.bin" for stem in stems]
    for split, name in build.SPLITS.items():
        lines = (tmp_path / split / f"{name}.jsonl").read_bytes().splitlines()
        assert [json.loads(line)["images"][0].split("@")[0] for line in lines] == ["../" + p for p in packs]
    sums = (tmp_path / "audit/SHA256SUMS").read_text().splitlines()
    assert [line.split("  ")[1] for line in sums if "  packs/" in line] == packs


def test_fast_materialize_fails_before_blocked_part(tmp_path, monkeypatch):
    from tools.data import build_wm_fast_v1 as build

    _frozen_fineart_parts(tmp_path, ["file-000", "file-001", "file-002", "file-003"])
    started, release = Event(), Event()
    futures = []

    def process(part, **kwargs):
        if part["file"] == "parts/file-001.jsonl.gz":
            assert started.wait(10)
            raise ValueError("second part failed")
        if part["file"] == "parts/file-000.jsonl.gz":
            started.set()
        # The worker that reports the error may start the third part before shutdown.
        assert release.wait(10)

    with build.ThreadPoolExecutor(2) as pool:
        submit = pool.submit

        def track_submit(*args):
            future = submit(*args)
            futures.append(future)
            return future

        monkeypatch.setattr(pool, "submit", track_submit)
        monkeypatch.setattr(build, "ProcessPoolExecutor", lambda n, **kw: pool)
        monkeypatch.setattr(build, "materialize_part", process)
        try:
            with pytest.raises(ValueError, match="second part failed"):
                build.materialize("fineart", tmp_path, tmp_path, 2)
            assert futures[0].running() and futures[3].cancelled()
        finally:
            release.set()
    assert not (tmp_path / "train").exists()
    assert not (tmp_path / "audit/SHA256SUMS").exists()


def test_fast_redirect_is_proportional():
    source = v7.WmFastV1Source(".", **ROOTS, spar_percent=40.5, fineart_percent=29,
                               hy_umi_percent=22.5, honey_percent=8, honey_max_supervised_percent=10)
    cursor = {}
    assert Counter(v7._reroute(source, cursor, 15) for _ in range(920)) == {
        "spar": 405, "fineart": 290, "hy_umi": 225}
    with pytest.raises(ValueError, match="one packed reader"):
        next(v7.v7_packs(source, [], None, rank=0, world=1, worker=0, workers=2, accumulation=1, cursor={}))
