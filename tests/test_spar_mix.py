"""Exercise the SPAR recipe through the standard SFT parser and sources."""

import json
import re
from copy import deepcopy
from html import unescape
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools.data.check_spar_mix import check, plan, sampling
from tools.data.check_spar_template import check_batch, checked_spans
from wmllm._yaml import UniqueKeyLoader
from wmllm.dataset import create_dataset_source, parse_datasets_config

CONFIG = Path(__file__).resolve().parents[1] / "configs/training/sft/spar/qwen4_35b.yaml"


def test_offline_sft_links_and_recipe():
    from tools.data.export_spar_review import prompt_files

    docs = Path(__file__).resolve().parents[1] / "docs"
    html = (docs / "sft.html").read_text()
    static = html.split('<script type="application/json"', 1)[0]
    ids = re.findall(r'\bid="([^"]+)"', static)
    assert len(ids) == len(set(ids))
    for link in re.findall(r'href="([^"]+)"', static):
        if link.startswith("#"):
            assert link[1:] in ids
        elif not link.startswith("https://"):
            assert "/" not in link and (docs / link).is_file()
    yaml_text = static.split('<pre id="recipe-yaml">', 1)[1].split('</pre>', 1)[0]
    assert unescape(yaml_text) == CONFIG.read_text()
    assert prompt_files() in static


def test_handbook_navigation_and_sft_chapters():
    docs = CONFIG.parents[4] / "docs"
    order = ["index", "simulation", "cot", "sft", "rl", "benchmark", "experiments"]
    expected = [name + ".html" for name in order]
    pages = {name: (docs / name).read_text() for name in expected}
    for name, page in pages.items():
        nav = page.split('<nav id="chapters"', 1)[1].split("</nav>", 1)[0]
        assert re.findall(r'href="([^"]+)"', nav) == expected
        assert nav.count('aria-current="page"') == 1
        assert f'href="{name}" class="active" aria-current="page"' in nav
    tiles = pages["index.html"].split('<div class="tiles">', 1)[1].split("</section>", 1)[0]
    assert re.findall(r'href="([^"]+)"', tiles) == expected[1:]

    page = pages["sft.html"]
    toc = page.split('id="toc"', 1)[1].split('<section class="chapter"', 1)[0]
    chapters = {
        "samples": ["overview", "examples", "review", "system-prompt", "labels"],
        "prepare": ["downloads", "restore", "conversion", "validation"],
        "training": ["plan", "mix", "vqa", "recipe"],
        "efficiency": ["speed", "moe-choice", "batch-memory", "reproduce"],
    }
    assert re.findall(r'<section class="chapter" id="([^"]+)"', page) == list(chapters)
    for name, anchors in chapters.items():
        block = page.split(f'<section class="chapter" id="{name}"', 1)[1].split('<section class="chapter"', 1)[0]
        positions = [block.index(f'id="{anchor}"') for anchor in anchors]
        assert positions == sorted(positions)
        for anchor in anchors:
            assert f'href="#{anchor}"' in toc
    # Native fragment navigation reveals the contents of a closed details element.
    guides = re.findall(r'<details class="guide">\s*<summary>.*?</summary>\s*<div class="body" id="([^"]+)">', page)
    assert guides == chapters["samples"][-2:] + chapters["prepare"] + chapters["training"] + ["reproduce"]


def test_sft_speed_table_matches_downloadable_results():
    docs = CONFIG.parents[4] / "docs"
    page = (docs / "sft.html").read_text()
    section = page.split('id="speed">', 1)[1].split('id="reproduce"', 1)[0]
    assert section.count("<table") == 1
    snapshot = json.loads(page.split('id="moe-records">', 1)[1].split("</script>", 1)[0])
    keys = re.findall(r'<tr data-key="([^"]+)"', section)
    assert len(keys) == len(set(keys)) and set(keys) == set(snapshot["rows"])
    assert "candidates" not in snapshot
    assert "<th scope=\"col\">模型</th><th scope=\"col\">后端</th>" in section
    assert re.findall(r'<tbody data-model="([^"]+)">', section) == ["9B", "27B", "35B-A3B"]
    assert not re.search(r"复测|首测|重跑|未测候选", section)
    runs = [dict(zip(snapshot["headers"], row, strict=True)) for row in snapshot["rows"].values()]
    axes = ("模型", "后端", "TP", "PP", "EP", "ETP", "CP", "DP", "EDP", "单卡批量", "每次更新总样本")
    assert len({tuple(run[key] for key in axes) for run in runs}) == len(runs) == 67
    assert sum(run["FP8_状态"] == "ok" and run["BF16_状态"] == "ok" for run in runs) == 14
    assert sum(run["每次更新总样本"] == 128 for run in runs) == 3
    chosen = set(re.findall(r'<tr data-key="([^"]+)"[^>]*data-best="1"', section))
    named = dict(zip(snapshot["rows"], runs, strict=True))
    assert chosen == {
        max(group, key=lambda k: named[k][field])
        for model in {run["模型"] for run in runs}
        for backend in ("FSDP2", "Megatron")
        for field in ("BF16_样本每秒", "FP8_样本每秒")
        if (group := [
            k for k, run in named.items()
            if run["模型"] == model and run["后端"] == backend and run["每次更新总样本"] == 32 and run[field]
        ])
    }
    for model in ("Qwen3.5-9B", "Qwen3.8-27B", "Qwen4-35B-A3B"):
        assert {run["后端"] for run in runs if run["模型"] == model} >= {"FSDP2", "Megatron"}
    for run in runs:
        assert run["单卡批量"] * run["DP"] == run["全机单次去重样本"]
        assert run["全机单次去重样本"] * run["梯度累积步数"] == run["每次更新总样本"]
        for precision in ("BF16", "FP8"):
            speed = run[f"{precision}_样本每秒"]
            if run[f"{precision}_状态"] != "ok":
                assert speed == ""
                continue
            times = [float(x) for x in run[f"{precision}_已完成逐步耗时"].split()]
            assert len(times) == run["计划步数"] == run[f"{precision}_完成步数"]
            measured = (len(times) - 2) * run["每次更新总样本"]
            assert speed == pytest.approx(measured / sum(times[2:]), abs=0.001)


@pytest.fixture
def recipe(monkeypatch, tmp_path):
    for key in ("DATA_DIR", "CODE_DIR"):
        monkeypatch.setenv(key, str(tmp_path))
    return yaml.load(CONFIG.read_text(), Loader=UniqueKeyLoader)


def test_native_sft_contract_and_cli_overrides(recipe):
    before = deepcopy(recipe)
    train, weights = sampling(recipe)
    assert weights == pytest.approx([.122561, .030733, .086479, .050897, .70933])
    control, rotation, idm, future = [create_dataset_source(s, validate=False) for s in train[:-1]]
    assert control.view == rotation.view == "control" and not control.rotation and rotation.rotation
    assert idm.view == "idm" and future.view == "future_action" and future.horizon == 3
    assert len(idm.interleave_shards) == 5 and control.interleave_shards == idm.interleave_shards
    assert train[-1].reader == "honey_vqa"
    name = train[2].name
    edited, _, _ = parse_datasets_config(
        recipe["datasets"], {"DATA_DIR": "/frames", "CODE_DIR": "/compiled"},
        path_overrides={name: "/other"}, sample_overrides={name: 120},
    )
    assert edited[2].path == "/other" and edited[2].samples == 120
    assert edited[0].path == "/frames/SPAR-SFT-RoboDesk/shards"
    assert edited[2].options["shards_root"] == "/frames/SPAR-CPT-RoboDesk/shards"
    assert recipe == before


def test_add_remove_and_reweight_sources_and_tasks(recipe):
    entries = recipe["datasets"]["train"]
    other = deepcopy(entries[0])
    other.update(name="other_state", weight=1)
    other["options"].update(view="next_state", interleave_shards=["chunk_0011_other"])
    entries[0]["weight"] = 3
    entries[-1]["weight"] = 6
    entries[1:-1] = [other]
    train, weights = sampling(recipe)
    assert weights == pytest.approx([.3, .1, .6])
    assert train[1].options["view"] == "next_state"
    assert len(train[0].options["interleave_shards"]) == 5
    del entries[1:]
    assert sampling(recipe)[1] is None
    entries[0]["weight"] = 0
    with pytest.raises(ValueError, match="positive"):
        sampling(recipe)


def test_plan_uses_frozen_manifests_and_sample_limits(recipe):
    entries = recipe["datasets"]["train"]
    del entries[1:4]
    entries[0]["weight"] = entries[1]["weight"] = 1
    entries[0]["samples"] = 7
    spec = sampling(recipe)[0][0]
    source = create_dataset_source(spec, validate=False)
    for name in source.interleave_shards:
        folder = source.path / name
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps({
            "format": "spar-fast-v1", "shard": name, "total_rows": 1, "stats": {"rows": 1},
            "segments": {"control": 1}, "views_at_4_turns_horizon_3": {"control/control": 2},
        }))
        (folder / "control.jsonl").touch()
        images = source.root / name
        images.mkdir(parents=True)
        (images / "part-0000_frames.bin").touch()
    row = plan(recipe)[spec.swift_id]
    assert row["windows"] == 10 and row["draws_to_exhaustion"] == 14 and "warning" in row
    entries[0]["options"]["max_turns"] = 8
    assert "windows" not in plan(recipe)[spec.swift_id]
    entries[0]["options"]["interleave_shards"].append("chunk_missing")
    with pytest.raises(FileNotFoundError):
        plan(recipe)


def test_calibration_accounts_for_skipped_examples(recipe):
    entries = recipe["datasets"]["train"]
    entries[:] = [{"name": name, "path": "/x", "type": "honey_vqa", "weight": 1} for name in ("a", "b")]
    data = {
        "a": {"draws": 10, "accepted": 5, "tokens": 500, "supervised": 200},
        "b": {"draws": 10, "accepted": 10, "tokens": 1000, "supervised": 200},
    }
    row = plan(recipe, data)["a"]
    assert row["draw_pct"] == 50 and row["tokens_pct"] == 33.33 and row["supervised_pct"] == 50
    with pytest.raises(ValueError, match="calibration"):
        plan(recipe, {"a": data["a"]})
    with pytest.raises(ValueError, match="overrides"):
        plan(dict(recipe, interleave_prob=[.2, .8]))

@pytest.mark.parametrize(("suffix", "prefix"), [(["END"], ""), ([[69, 79, 83], "\n"], "EMPTY\n")])
def test_template_specific_supervision_boundaries(suffix, prefix):
    tokenizer = SimpleNamespace(decode=lambda ids: "".join(chr(i) for i in ids))
    meta = SimpleNamespace(suffix=suffix, non_thinking_prefix=prefix)
    expected = prefix + "action" + ("EOS\n" if prefix else "END")
    labels = [-100, *map(ord, expected)]
    encoded = {"input_ids": list(range(len(labels))), "labels": labels, "image_grid_thw": [1]}
    template = SimpleNamespace(tokenizer=tokenizer, template_meta=meta, add_non_thinking_prefix=True,
                               encode=lambda _: encoded)
    row = {"messages": [{"role": "assistant", "content": "history", "loss": False},
                        {"role": "user", "content": "<image>state"},
                        {"role": "assistant", "content": "action", "loss": None}], "images": ["test"]}
    _, spans = checked_spans(template, row)
    assert spans == [{"start": 1, "stop": len(labels), "text": expected}]
    assert checked_spans(template, row, encoded=encoded)[1] == spans
    for wrong in ("action", "history" + expected, "state" + expected, expected + "next user"):
        encoded["labels"] = list(map(ord, wrong))
        with pytest.raises(ValueError, match="Supervised tokens"):
            checked_spans(template, row)


def test_batch_check_requires_padded_recipe(recipe):
    with pytest.raises(ValueError, match="padding_free"):
        check(dict(recipe, padding_free=True), 2, batch_size=2)


def test_collator_preserves_images_labels_and_padding():
    torch = pytest.importorskip("torch")
    rows = [
        {"input_ids": [8, 9], "labels": [-100, 9], "image_grid_thw": torch.tensor([[1, 1, 2]]),
         "pixel_values": torch.tensor([[3], [4]])},
        {"input_ids": [7], "labels": [7]},
    ]
    batch = {"input_ids": torch.tensor([[8, 9], [7, 0]]), "labels": torch.tensor([[-100, 9], [7, -100]]),
             "attention_mask": torch.tensor([[1, 1], [1, 0]]), "image_grid_thw": rows[0]["image_grid_thw"],
             "pixel_values": rows[0]["pixel_values"]}
    template = SimpleNamespace(data_collator=lambda _: batch)
    check_batch(template, rows)
    batch["labels"][1, 1] = 0
    with pytest.raises(ValueError, match="padding"):
        check_batch(template, rows)
    batch["labels"][1, 1] = -100
    batch["labels"][0, 0] = 8
    with pytest.raises(ValueError, match="labels"):
        check_batch(template, rows)
    batch["labels"][0, 0] = -100
    batch["pixel_values"] = batch["pixel_values"].flip(0)
    with pytest.raises(ValueError, match="pixel_values"):
        check_batch(template, rows)
