"""CPU contracts for V6 causal windows, closed-loop history and packed training."""

import json
import os
import random
import subprocess
import sys
from copy import deepcopy
from io import BytesIO
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image
from test_spar_v5 import CAMERAS, LIFT, PLAN, PREFIX, _dense, _dialogue

from wmllm.dataset import create_dataset_source, parse_datasets_config
from wmllm.dataset import spar_v6 as v6
from wmllm.dataset.spar_v5 import encoded_v5_dialogue, v5_sample
from wmllm.eval.benchmarks.rollout_delta_policy import RolloutDeltaPolicy
from wmllm.protocols.eef_delta.fast import CONTROL_ACTION_REPLY, CONTROL_SUBTASK_REPLY
from wmllm.protocols.eef_delta.rollout import (
    ROLLOUT_ONLY_REPLY,
    ROLLOUT_SUBTASK_REPLY,
    measured_outcome,
    parse_rollout_delta_reply,
)
from wmllm.protocols.robot_profile import robot_profiles

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("DATA_DIR", ""))
MODELS = ("Qwen3.5-9B", "Qwen3.8-27B")


def training_recipe(model):
    family = model.lower().replace(".", "_").replace("-", "_")
    return ROOT / f"configs/training/sft/spar/v6_{family}_fsdp2_bf16_spar_only.yaml"


def window(subtask=True, *, current=PLAN, following=PLAN):
    doc = _dialogue(thoughts=[LIFT if subtask else PLAN, current, following])
    doc["messages"].extend(deepcopy(doc["messages"][-2:]))
    doc["images"].extend(CAMERAS)
    return doc


def render(doc):
    return v6.v6_sample(doc, random.Random("0/0/0/0/0"), 100)


@pytest.mark.parametrize("subtask,following", [(False, PLAN), (False, LIFT), (False, ""), (True, PLAN), (True, LIFT)])
def test_causal_window(subtask, following):
    doc = window(subtask, following=following)
    messages, refs = render(doc)
    assert len(messages) == 5 and refs == list(CAMERAS) * 2
    assert messages[0]["content"].startswith("[ROBOT_CONTROL]") and "outcome" in messages[0]["content"]
    assert (CONTROL_SUBTASK_REPLY if subtask else CONTROL_ACTION_REPLY) in messages[1]["content"]
    assert (ROLLOUT_SUBTASK_REPLY if subtask else ROLLOUT_ONLY_REPLY) in messages[3]["content"]
    reply = json.loads(messages[4]["content"])
    assert ("subtask" in reply) == subtask
    if subtask:
        assert reply["subtask"] == "Lift"
    assert reply["rollout"] == [
        {"action": {"arm": {"z": 1}}, "outcome": {"arm": {"z": 1}}},
        {"action": {}, "outcome": {}},
    ]
    doc["messages"][6]["content"] = doc["messages"][6]["content"].replace(PLAN, "Action plan: hidden.")
    doc["messages"][-1]["content"] = "hidden"
    assert render(doc) == (messages, refs)


@pytest.mark.parametrize("following", ["Subtask: Grasp. " + PLAN, LIFT, "", "Subtask: Missing plan."])
def test_stage_mismatch_keeps_full_fast_window(tmp_path, following):
    doc = window(current="Subtask: Reach. " + PLAN, following=following)
    # The deterministic cut is t=1. Falling back must not resample a different cut.
    rng = random.Random("0/0/0/0/0")
    messages, refs = v6.v6_sample(doc, rng, 100)
    expected = random.Random("0/0/0/0/0")
    expected.randrange(100)
    assert expected.randrange(2) == 1 and rng.getstate() == expected.getstate()
    fast, _ = v5_sample(doc)
    assert messages[1:] == fast[1:] and "outcome" in messages[0]["content"]
    assert len(messages) == 9 and refs == list(CAMERAS) * 4
    assert all("action" in json.loads(m["content"]) for m in messages[2::2])
    doc, binary = binary_doc(tmp_path, doc)
    row = v6.read_record(doc, binary, seed=0, location=(0, 0, 0, 0), rollout_percent=100)
    assert row["messages"] == messages and len(row["images"]) == len(refs)


def binary_doc(tmp_path, doc):
    binary = tmp_path / "part-0000_frames.bin"
    binary.write_bytes(b"\xff\xd8ab" * len(doc["images"]))
    doc["images"] = [{"bin_path": binary.name, "offset": 4 * i, "length": 4, "is_video": False}
                     for i in range(len(doc["images"]))]
    return doc, binary


@pytest.mark.parametrize("subtask", [False, True])
def test_no_future_pread(tmp_path, monkeypatch, subtask):
    doc, binary = binary_doc(tmp_path, window(subtask))
    calls = []
    pread = os.pread

    def read(fd, size, start):
        calls.append((size, start))
        return pread(fd, size, start)

    monkeypatch.setattr(os, "pread", read)
    row = v6.read_record(doc, binary, seed=0, location=(0, 0, 0, 0), rollout_percent=100)
    assert calls == [(24, 0)] and len(row["images"]) == 6
    assert row["messages"] == render(doc)[0]


@pytest.mark.parametrize("kind", ["idm", "multistep_waypoints", "grounding_2d3d", "rot_multiturn"])
def test_preserve_fast_and_auxiliary(kind):
    doc = _dialogue(kind)
    before, images = v5_sample(doc)
    after, actual = v6.v6_sample(doc, random.Random(1), 0 if kind == "rot_multiturn" else 100)
    assert after[1:] == before[1:] and images == actual
    if kind == "rot_multiturn":
        assert "outcome" in after[0]["content"]
        assert "rollout" in json.loads(render(doc)[0][-1]["content"])
    else:
        assert after == before


def test_outcome():
    a, b = _dense(0), _dense(0.049)
    b["arm"]["roll"] = 3
    assert measured_outcome(a, b, ("arm",)) == {}
    a["arm"]["x"] = 1.2
    b["arm"].update(x=1.25, y=-0.05)
    b["gripper"]["width"] = 2.46
    assert measured_outcome(a, b, ("arm",)) == {"arm": {"x": 0.1, "y": -0.1}, "gripper": {"width": 2.5}}


@pytest.mark.parametrize("bad", [
    {"outcome": {"arm": {"yaw": 0.1}}}, {"outcome": {"arm": {"x": 0.01}}},
    {"outcome": {"gripper": {"z": 2}}}, {"outcome": {"gripper": {"width": False}}},
    {"outcome": {"arm": {"y": 0}}}, {"outcome": []}, {"outcome": {"left_arm": {}}},
    {"action": {"arm": {"q": 1}}}, {"action": {"arm": {"x": True}}}, {"extra": 0},
])
@pytest.mark.parametrize("step", [0, 1])
def test_validate_both_transitions(step, bad):
    obj = json.loads(render(window())[0][-1]["content"])
    obj["rollout"][step].update(bad)
    with pytest.raises(ValueError):
        parse_rollout_delta_reply(json.dumps(obj), arms=("arm",))


@pytest.mark.parametrize("bad", ['{"rollout":[]}', '{"rollout":[{},{}]}', '{"rollout":null}',
                                 '{"rollout":[{"action":{},"outcome":{}}]}', '{"rollout":[],"rollout":[]}'])
def test_strict_shape(bad):
    with pytest.raises(ValueError):
        parse_rollout_delta_reply(bad, arms=("arm",), require_subtask=False)


def policy(subtask, model, mode):
    profile = robot_profiles()["oxe_droid"]
    return RolloutDeltaPolicy(task="Lift.", width_cm=8, cameras=CAMERAS, include_subtask=subtask,
                              model_family=model.lower().replace(".", "_").replace("-", "_"), mode=mode,
                              **{k: profile[k] for k in ("embodiment", "arms", "frame", "reference_point", "camera_rules")})


@pytest.mark.parametrize("subtask", [True, False])
@pytest.mark.parametrize("model", MODELS)
def test_normalized_history(subtask, model):
    fast, rollout = (policy(subtask, model, mode) for mode in ("fast", "rollout"))
    images = {k: {"type": "image"} for k in CAMERAS}
    doc = window(subtask)
    messages, _ = render(doc)
    single = v5_sample(doc)[0]
    for i in range(2):
        fast.messages(_dense(i), images)
        turn = rollout.messages(_dense(i), images)
        assert "Predict a 2-step" in turn[-1]["content"][0]["text"]
        with pytest.raises(ValueError):
            rollout.parse(single[2]["content"])
        assert len(rollout.history) == i
        reply = messages[-1]["content"]
        assert rollout.parse(reply) == fast.parse(single[4]["content"]) == _dense(1)
        assert fast.history == rollout.history and "rollout" not in str(rollout.history)
    with pytest.raises(ValueError):
        policy(subtask, model, "other")


@pytest.mark.parametrize("options", [
    {"robot_percent": p} for p in [0, 0.01, 98.41, 101, True, float("nan"), "98"]
] + [{"rollout_percent": -1}, {"rollout_percent": 101}, {"rollout_percent": True},
     {"rollout_percent": 1.0}, {"decontaminate_honey": 1}])
def test_bad_schedule(options):
    with pytest.raises(ValueError):
        v6.SparV6Source(".", shards_root=".", honey_root=".", **options)


def test_robot_only_default(monkeypatch):
    source = v6.SparV6Source(".", shards_root=".")
    assert source.robot_permille == 1000 and source.rollout_percent == 30
    assert source.honey is None
    monkeypatch.setattr(source, "manifest", list)
    monkeypatch.setattr(v6, "eval_hashes", lambda: pytest.fail("Robot-only validation read Honey hashes"))
    source.validate()


def test_quota():
    with pytest.raises(ValueError, match="honey_root"):
        v6.SparV6Source(".", shards_root=".", robot_percent=98.4)
    ratio = v6.SparV6Source(".", shards_root=".", robot_percent=98.4, honey_root=".").robot_permille
    assert ratio == 984
    assert v6._permille_quota(2000 * 1296, ratio) == 2550528
    counts = [0] * 48
    for i in range(2000 * 1296):
        if v6._permille_quota(i, ratio) == v6._permille_quota(i + 1, ratio):
            counts[(i % 48 - i // 48) % 48] += 1
    assert counts == [864] * 48


def png():
    buffer = BytesIO()
    Image.new("RGB", (16, 16), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def test_honey_filter_and_mask():
    class Template:
        tokenizer = SimpleNamespace(encode=lambda text, **kw: list(text))

        @staticmethod
        def encode(row, **kw):
            assert row["images"][0].mode == "RGB"
            ids = list(("<|im_start|>assistant\n" + PREFIX + "answer") * 2)
            return {"input_ids": ids, "labels": ids.copy()}

    row = {"messages": [{"content": "<image>"}], "images": [{"bytes": png()}]}
    assert v6.encoded_honey_dialogue(Template, row, {0}) is None
    encoded = v6.encoded_honey_dialogue(Template, row, None)
    assert "".join(x for x in encoded["labels"] if x != -100) == "answeranswer"
    for ref in [{"bytes": b"corrupt"}, {"bytes": None, "path": "missing.jpg"}]:
        assert v6.encoded_honey_dialogue(Template, dict(row, images=[ref]), None) is None
    row["images"].append({"bytes": png()})
    assert v6.encoded_honey_dialogue(Template, row, None) is None


@pytest.mark.parametrize("ratio", [100, 50])
def test_cross_cycle_replay(tmp_path, monkeypatch, ratio):
    doc, binary = binary_doc(tmp_path, window())
    records = tmp_path / "records"
    records.write_text(json.dumps(doc) + "\n")
    shards = [{"records": records, "images": binary, "offsets": [0, records.stat().st_size]}]
    honey = None
    if ratio < 100:
        pa = pytest.importorskip("pyarrow")
        from pyarrow import parquet

        honey = tmp_path / "honey"
        folder = honey / "a/b"
        folder.mkdir(parents=True)
        data = [{"messages": [{"role": "user", "content": "<image>"}, {"role": "assistant", "content": "yes"}]}]
        rows = [{"data": data, "images": [{"bytes": val}]} for val in [b"broken", png()]]
        parquet.write_table(pa.Table.from_pylist(rows), folder / "train-0.parquet")
    source = v6.SparV6Source(tmp_path, shards_root=tmp_path, honey_root=honey, robot_percent=ratio,
                             decontaminate_honey=False, rollout_percent=75)

    def encode(template, row, *args):
        return {"input_ids": [1] * 9000, "reply": row["messages"][-1]["content"]}

    monkeypatch.setattr(v6.spar_v5, "encoded_v5_dialogue", encode)
    monkeypatch.setattr(v6, "encoded_honey_dialogue", encode)

    def stream(cursor):
        return v6.v6_packs(source, shards, None, rank=0, world=1, worker=0, workers=1, accumulation=27, cursor=cursor)

    state = {}
    original = stream(state)
    list(islice(original, 5))
    saved = json.loads(json.dumps(state))
    assert len({key[0] for pack in saved["robot"]["pending"] for key in pack}) == 3
    replay = stream(saved)
    packs = list(islice(original, 16))
    assert packs == list(islice(replay, 16))
    assert json.dumps(state, sort_keys=True) == json.dumps(saved, sort_keys=True)
    assert sum(pack[0]["reply"] == "yes" for pack in packs) == (0 if ratio == 100 else 8)
    assert len({pack[0]["reply"] for pack in packs}) >= 2


def test_legacy_reader_inputs():
    from hashlib import sha256

    # Raw bytes at b8d3e1d, including line endings. Also works without git on the cloud mount.
    paths = [
        *(f"wmllm/dataset/{name}.py" for name in ("spar_dialogue", "spar_training", "honey_packs", "spar_v5")),
        "wmllm/protocols/eef_delta/__init__.py", "wmllm/protocols/eef_delta/fast.py",
        "wmllm/protocols/robot_profile.py",
        *(f"configs/protocols/action/eef_delta_cm_rad_v{i}/prompt.yaml" for i in (1, 2)),
        "configs/protocols/robots/spar.yaml", "configs/protocols/robots/agibot.yaml",
    ]
    digest = sha256(b"".join((ROOT / p).read_bytes() for p in paths))
    assert digest.hexdigest() == "b59bd1f8e91af860eceedfb94a4d07c108c3f2bf4b0c0eecec7eaa9371f4db31"


def test_real_cv_bench_overlaps():
    from PIL import features

    parquet = pytest.importorskip("pyarrow.parquet")
    root = DATA / "HoneyDataV2/Honey-Data-V2/General"
    if not root.is_dir() or not features.check("webp"):
        pytest.skip("Requires HoneyDataV2 and WebP")
    # Seed 42, cycle 0, 48 readers. The last number is the evaluation dHash,
    # measured independently of the encoded Honey copy of each COCO photo.
    for subset, number, group, row, photo, reference in [
        ("SVIT", 146, 3, 163, 115946, 7194774392377276900),
        ("SVIT", 505, 0, 206, 115946, 7194774392377276900),
        ("SVIT", 308, 3, 104, 47819, 5354304525743955343),
        ("ALLaVA", 359, 3, 26, 277689, 8665089066068114552),
        ("ALLaVA", 359, 4, 34, 408696, 4114328730985464482),
    ]:
        path, = (root / subset).glob(f"train-{number:05d}-*.parquet")
        with parquet.ParquetFile(path) as file:
            refs = file.read_row_group(group, columns=["images"])["images"][row].as_py()
        with Image.open(BytesIO(refs[0]["bytes"])) as image:
            assert reference in v6.eval_hashes(), photo
            assert v6.overlaps_eval(image.convert("RGB"), {reference}), photo
        assert v6.encoded_honey_dialogue(None, {"images": refs}, v6.eval_hashes()) is None


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("mixed", [False, True])
def test_real_template_and_packs(model, mixed, monkeypatch):
    pytest.importorskip("swift")
    from tools.data.check_spar_template import check_batch, load_train_template
    from wmllm.trainer.backends.swift.packed_stream import PackedStream, _v6_reader_key

    folder = Path(os.getenv("MODELS_DIR", "")) / "Qwen" / model
    if not folder.is_dir():
        pytest.skip("Set MODELS_DIR to the Qwen weights")
    template = load_train_template(folder, max_length=16384, padding_free=True)
    tokenizer = template.tokenizer
    pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    header = tokenizer.encode("<|im_start|>assistant\n" + PREFIX, add_special_tokens=False)
    images = {key: {"type": "image_url", "image_url": {"url": key}} for key in CAMERAS}
    for subtask in (True, False):
        doc = window(subtask)
        for mode in ("fast", "rollout"):
            agent = policy(subtask, model, mode)
            messages, refs = render(doc) if mode == "rollout" else v6.v6_sample(doc, random.Random(0), 0)
            row = {"messages": messages, "images": [Image.new("RGB", (64, 64)) for _ in refs]}
            encoded = encoded_v5_dialogue(template, row)
            bodies = "".join(r["content"] + "<|im_end|>" for r in messages[2::2])
            assert tokenizer.decode([t for t in encoded["labels"] if t != -100]) == bodies
            # A past rollout must look exactly like the first Fast training turn.
            agent.messages(_dense(0), images)
            first = json.loads(messages[2]["content"])
            if mode == "rollout":
                first["rollout"] = [{"action": first.pop("action"), "outcome": {}},
                                    {"action": {"arm": {"z": 3}}, "outcome": {}}]
            assert agent.parse(v6.compact(first)) == _dense(2)
            turns = agent.messages(_dense(1), images)
            prompt = tokenizer.apply_chat_template(turns, tokenize=True, return_dict=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            assert prompt[-len(header):] == header
            sizes = iter(int(grid.prod()) // template.processor.image_processor.merge_size ** 2
                         for grid in encoded["image_grid_thw"])
            expanded = [x for token in prompt for x in ([pad] * next(sizes) if token == pad else [token])]
            assert encoded["input_ids"][:len(expanded)] == expanded
            assert agent.parse(messages[4]["content"]) == _dense(1)

    if not (DATA / "SPAR-SFT-RoboDesk/v6/index.json").is_file():
        pytest.skip("Set DATA_DIR for real SPAR packs")
    recipe = yaml.safe_load(training_recipe(model).read_text())
    (spec,), _, _ = parse_datasets_config(recipe["datasets"], os.environ, seed=recipe["seed"])
    if mixed:
        honey = DATA / "HoneyDataV2/Honey-Data-V2"
        if not honey.is_dir():
            pytest.skip("Requires HoneyDataV2 for explicit mixing")
        spec.options.update(robot_percent=98.4, honey_root=str(honey))
    else:
        monkeypatch.setattr(v6, "HASH_FILE", DATA / "unused-honey-hashes.json")
        monkeypatch.setattr(v6, "_honey_packs", lambda *args: pytest.fail("Unexpected Honey reader"))
    source = create_dataset_source(spec)
    assert (source.honey is not None) == mixed
    stream = PackedStream(source, source.manifest(), template)
    key = _v6_reader_key(stream, 1)
    source.rollout_percent = 31
    assert key != _v6_reader_key(stream, 1)
    source.rollout_percent = 30
    stream.training, stream.world = True, 48
    for rank in (0, 31):  # Rank 31 gets Honey only in the explicit 98.4% mix.
        stream.rank = rank
        _, cursor, pack = next(iter(stream))
        state = json.loads(cursor)
        assert ("next" in state["robot"]) == (not mixed or rank == 0)
        if mixed:
            assert ("next" in state["honey"]) == (rank == 31)
        else:
            assert "honey" not in state
        assert 0 < sum(len(row["input_ids"]) for row in pack) <= 16384
        check_batch(template, pack)
        assert template.data_collator([dict(r) for r in pack]).get("loss_scale") is None
        turns = 0
        for row in pack:
            ids = row["input_ids"]
            assert any(t != -100 for t in row["labels"])
            for i, token in enumerate(ids):
                if token == header[0] and ids[i:i + len(header)] == header:
                    assert row["labels"][i:i + len(header)] == [-100] * len(header)
                    turns += 1
        assert turns > 0


@pytest.mark.parametrize("model", MODELS)
def test_cloud_recipe(model):
    path = training_recipe(model)
    spec = yaml.safe_load(path.read_text())
    assert "loss_scale" not in spec and spec["loss_type"] == "flash_ce"
    assert spec["enable_thinking"] is False and spec["add_non_thinking_prefix"] is True
    assert spec["resume"] == "auto"
    expected = yaml.safe_load(path.with_name(path.name.replace("v6_", "v5_")).read_text())
    expected.update(output_dir="${RUNTIME_DIR}/outputs/" + path.stem, swanlab_exp_name=path.stem, run_name=path.stem)
    train, = expected["datasets"]["train"]
    train.update(type="spar_v6", path="${DATA_DIR}/SPAR-SFT-RoboDesk/v6")
    train["options"] = {"shards_root": "${DATA_DIR}/SPAR-CPT-RoboDesk/shards", "robot_percent": 100,
                        "rollout_percent": 30}
    for task in expected["evaluation"]["tasks"]:
        if task["task"] in ("robotwin", "libero"):
            task["model_protocol"] = "eef_delta_cm_rad_v3"
    assert spec == expected
    standalone = yaml.safe_load((ROOT / "configs/eval/sft/spar" / path.name).read_text())
    assert len(standalone["tasks"]) == 8 and standalone["tasks"] == spec["evaluation"]["tasks"]


@pytest.mark.parametrize("model", MODELS)
def test_cloud_recipe_dry_run(model, tmp_path):
    path = training_recipe(model)
    if not (DATA / "SPAR-SFT-RoboDesk/v6/index.json").is_file() or not os.getenv("MODELS_DIR"):
        pytest.skip("Requires cloud data and weights for trainer dry-run")
    env = dict(os.environ, RUNTIME_DIR=str(tmp_path), CODE_DIR=str(ROOT), NNODES="6", NPROC_PER_NODE="8",
               CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, "wmllm/trainer/sft.py", "--dry-run", f"--TRAIN_CONFIG={path}"],
                            cwd=ROOT, env=env, check=True, text=True, capture_output=True)
    for arg in ("effective_global_batch_size=1296", "--loss_type flash_ce", "--gradient_accumulation_steps 27",
                "--enable_thinking false", "--add_non_thinking_prefix true", "--save_steps 400", "--max_steps 2000"):
        assert arg in result.stdout
    assert "--loss_scale" not in result.stdout
