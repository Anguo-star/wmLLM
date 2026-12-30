"""Calibrated V7 control labels, causal horizons and independent packed cursors."""

import json
import math
import os
import random
import subprocess
from collections import Counter
from copy import deepcopy
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from scipy.spatial.transform import Rotation
from test_spar_v5 import CAMERAS, PLAN, _dialogue
from test_spar_v6 import binary_doc, png, window

from wmllm.dataset import DatasetSpec, SparV7Source, parse_datasets_config
from wmllm.dataset import spar_v7 as v7
from wmllm.protocols.eef_delta.unified import control_request, parse_unified_delta_reply
from wmllm.protocols.robot_profile import ARMS, SINGLE

ROOT = Path(__file__).resolve().parents[1]
CLOUD = Path("/opt/huawei/explorer-env/dataset/ag_data")
DATA = Path(os.environ.get("DATA_DIR", CLOUD / "data"))
MODELS = Path(os.environ.get("MODELS_DIR", CLOUD / "models"))
TRAIN = ROOT / "configs/training/sft/spar"
FAMILIES = ("qwen3_5_9b", "qwen3_8_27b")


def _recipe(family):
    return TRAIN / f"v7_{family}_fsdp2_bf16_multisource.yaml"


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


def test_real_four_streams(monkeypatch, tmp_path):
    pytest.importorskip("swift")

    from tools.data.check_spar_template import check_batch, load_train_template
    from wmllm.trainer.backends.swift.packed_stream import _v7_reader_key

    _require_data()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    template = load_train_template(MODELS / "Qwen/Qwen3.5-9B", max_length=16384, padding_free=True)
    recipe = yaml.safe_load(_recipe(FAMILIES[0]).read_text())
    (spec,), _, _ = parse_datasets_config(recipe["datasets"], {"DATA_DIR": str(DATA)}, seed=recipe["seed"])
    stream = _swift_stream(spec, template, monkeypatch)
    source = stream.source
    stream.training, stream.world = True, 48
    key = _v7_reader_key(stream, 1)
    source.chunk_percent += 1
    assert _v7_reader_key(stream, 1) != key
    source.chunk_percent -= 1
    assert source.permille == {"spar": 500, "fineart": 250, "hy_umi": 150, "honey": 100}
    for name in source.permille:
        stream.rank = next(i for i in range(stream.world) if source.pack_kind(i) == name)
        _, position, pack = next(iter(stream))
        saved = json.loads(position)
        assert [k for k in source.permille if "next" in saved[k]] == [name]
        assert saved["next_microstep"] == 1
        tokens = sum(len(row["input_ids"]) for row in pack)
        assert 0 < tokens <= 16384
        print(f"{name} rank {stream.rank} has {len(pack)} documents and {tokens} tokens")
        for row in pack:
            assert any(t != -100 for t in row["labels"]) and len(row["image_grid_thw"]) > 0
            if name in ("fineart", "hy_umi"):
                assert len(row["image_grid_thw"]) == (4 if name == "fineart" else 3)
                text = template.tokenizer.decode([t for t in row["labels"] if t != -100])
                assert text.startswith('{"subtask"') and text.endswith("<|im_end|>")
                parse_unified_delta_reply(text.removesuffix("<|im_end|>"), arms=ARMS, think_mode="fast")
        check_batch(template, pack)


@pytest.mark.parametrize("model", ["Qwen3.5-9B", "Qwen3.8-27B"])
def test_real_cot_mask(model):
    pytest.importorskip("swift")
    from PIL import Image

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
    path = _recipe(family)
    env = dict(os.environ, CODE_DIR=str(ROOT), DATA_DIR=str(DATA), MODELS_DIR=str(MODELS),
               RUNTIME_DIR=str(tmp_path), WM_VENV=str(venv), CUDA_VISIBLE_DEVICES="", NNODES="6",
               NPROC_PER_NODE="8", NODE_RANK="0", MASTER_ADDR="127.0.0.1")
    result = subprocess.run(["bash", "scripts/train/run_sft.sh", "--dry-run", f"--TRAIN_CONFIG={path}"],
                            env=env, cwd=ROOT, capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stderr
    for flag in ("effective_global_batch_size=1296", "--loss_type flash_ce", "--gradient_accumulation_steps 27",
                 "--enable_thinking false", "--add_non_thinking_prefix true", "--max_steps 2000",
                 "--save_steps 400", "--max_length 16384", "--padding_free true", "--bf16 true",
                 "--run_name " + path.stem, "--swanlab_exp_name " + path.stem, "--dataset spar"):
        assert flag in result.stdout
    assert "transformers_eval_callback" not in result.stdout


@pytest.mark.parametrize("family,tp", [(FAMILIES[0], 1), (FAMILIES[1], 4)])
def test_eval_five_checkpoint_dry_run(family, tp, tmp_path):
    """Exercise iteration discovery without exporting or loading any training weights."""
    path = ROOT / "configs/eval/sft/spar" / _recipe(family).name
    train = yaml.safe_load(_recipe(family).read_text())
    base = tmp_path / "models/Qwen" / Path(train["model"]).name
    base.mkdir(parents=True)
    size, layers = (4096, 32) if tp == 1 else (5120, 64)
    (base / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5", "text_config": {"hidden_size": size, "num_hidden_layers": layers},
    }))
    version = tmp_path / "wm_runtime/outputs" / path.stem / "v0-20261230-000000"
    steps = list(range(400, 2001, 400))
    for step in steps:
        checkpoint = version / f"checkpoint-{step}"
        (checkpoint / "pytorch_model_fsdp_0").mkdir(parents=True)
        (checkpoint / "pytorch_model_fsdp_0/.metadata").touch()
        (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    (version / "wm_launch.json").write_text(json.dumps({
        "datasets": train["datasets"], "backend": "swift", "model_dir": str(base), "save_dir": str(version.parent),
    }))
    env = {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"], "CUDA_VISIBLE_DEVICES": "", "NPROC_PER_NODE": "8"}
    result = subprocess.run(["bash", "scripts/eval/run_eval.sh", "--dry-run", f"--EVAL_CONFIG={path}",
                             f"--DOWNLOAD_DIR={tmp_path}"], cwd=ROOT, env=env, text=True,
                            capture_output=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("model_protocol=eef_delta_cm_rad_v4") == 25
    assert result.stdout.count(f"--TP={tp} ") == 5 * 8 // tp
    assert result.stdout.count("FSDP2 auto-export") == 5
    assert all(f"/iter-{step}" in result.stdout for step in steps)
    assert not list(version.glob("*/hf"))


ROOTS = {"shards_root": ".", "fineart_root": ".", "hy_umi_root": ".", "honey_root": "."}
NO_SPAR = {"spar_percent": 0, "honey_percent": 0, "hy_umi_percent": 0, "fineart_percent": 0}


@pytest.mark.parametrize("overrides", [
    *[{name: None} for name in ROOTS],
    {"chunk_percent": -1}, {"chunk_percent": 86}, {"chunk_percent": True},
    {"rollout_percent": 66}, {"rollout_percent": 10.0}, {"max_actions": 0},
    {"max_actions": 5}, {"max_actions": True}, {"think_mode": "slow"}, {"decontaminate_honey": 1},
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
    from tools.data import build_spar_v7

    data, cpt = _prepare_spar(tmp_path)
    source = SparV7Source(data / "v7", shards_root=cpt / "shards", **(NO_SPAR | {"spar_percent": 100}))
    fallback = source.manifest()
    assert not source.path.exists()
    build_spar_v7.build(data, cpt, 1)
    assert source.manifest() == fallback
    assert (data / "v7/index.json").read_bytes() == (data / "v6/index.json").read_bytes()
    (data / "v7/index.json").write_text("bad")
    with pytest.raises(ValueError):
        source.manifest()


def _write_shard(root, rows):
    (root / "train").mkdir(parents=True)
    (root / "train/data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return root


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
