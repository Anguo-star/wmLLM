"""Exercise the SPAR recipe through the standard SFT parser and sources."""

import json
import re
from collections import Counter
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

MOE_PARALLEL = {"ep": 16, "sp_size": 1, "tp": 1, "pp": 1, "vpp": 1, "cp": 1, "etp": 1}
CONFIG = Path(__file__).resolve().parents[1] / "configs/training/sft/spar/local_test_debug.yaml"


def test_offline_sft_links_and_recipe():
    from tools.data.export_spar_review import PROMPT_FILES, prompt_files

    docs = Path(__file__).resolve().parents[1] / "docs"
    html = (docs / "sft.html").read_text()
    static = html.split('<script type="application/json"', 1)[0]
    ids = re.findall(r'\bid="([^"]+)"', static)
    assert len(ids) == len(set(ids))
    for link in re.findall(r'href="([^"]+)"', static):
        if link.startswith("#"):
            assert link[1:] in ids
        elif not link.startswith("https://"):
            page, sep, anchor = link.partition("#")
            assert "/" not in link and (docs / page).is_file()
            if sep:
                assert anchor and anchor in re.findall(r'\bid="([^"]+)"', (docs / page).read_text())
    yaml_text = static.split('<pre id="recipe-yaml">', 1)[1].split('</pre>', 1)[0]
    assert unescape(yaml_text) == CONFIG.read_text()
    assert "a.download='local_test_debug.yaml'" in html
    assert "<noscript>" in html
    assert not re.search(r'(qwen4_35b(_full)?|qwen3_5_9b_full)\.yaml', html)
    assert prompt_files() in static
    assert PROMPT_FILES["全本体"] == "configs/protocols/robots/spar.yaml"


def test_sft_loss_mask_diagram():
    from tools.data.export_spar_review import overview_masks

    html = (CONFIG.parents[4] / "docs/sft.html").read_text()
    snapshot = json.loads(html.split('<script type="application/json" id="data">', 1)[1].split('</script>', 1)[0])
    masks = html.split("<!-- spar-masks -->", 1)[1].split("<!-- /spar-masks -->", 1)[0].strip()
    assert overview_masks(snapshot) == masks
    rows = re.findall(r'<a class="mask-row" href="#sample-01-([^"]+)">(.*?)</a>', masks)
    assert [name for name, _ in rows] == ["control", "future_action", "next_state", "transition_idm"]
    for name, row in rows:
        sample = snapshot["cases"][0]["samples"][name][0]
        counts = [s["stop"] - s["start"] for s in sample["spans"]]
        assert f' / {sample["tokens"]:,}</small>' in row
        assert row.count('class="mask-cell assistant') == len(counts)
        assert row.count('<b>0</b>') == len(counts) + 1
        if name == "control":
            assert len(counts) == 4
            assert f'class="mask-on">{sum(counts)}</span>' in row
            assert f'class="mask-off">{sum(counts) - counts[1]}</span>' in row
            assert 'class="mask-cell assistant mask-t1"><span>t1 动作</span>' in row
            assert '<span class="mask-on">1</span><span class="mask-off">0</span>' in row
        else:
            assert len(counts) == 1 and f'<small>{counts[0]} / ' in row
            assert row.count("<b>1</b>") == 1 and "mask-t1" not in row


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


FULL = {
    "v1_qwen3_5_9b_fsdp2_bf16_spar_honey_vqa.yaml": ("Qwen3.5-9B", 1),
    "v1_qwen3_8_27b_fsdp2_bf16_spar_honey_vqa.yaml": ("Qwen3.8-27B", 4),
    "v1_qwen4_35b_a3b_fsdp2_ep_bf16_spar_honey_vqa.yaml": ("Qwen4-35B-A3B", 4),
}
# Measured expanded tokens per 64 draws in task order, dense and MoE templates respectively.
TOKENS = {
    "agibotworld-beta/dualarm3cam_agibot": ((200355, 200501, 104803, 85221), (200687, 200833, 105507, 85925)),
    "droid/oxe_droid": ((170328, 166226, 99877, 79133, 52684), (170700, 166612, 100581, 79837, 53388)),
    "galaxea-open-world/dualarm3cam_galaxea": ((185705, 178310, 106796, 86056), (186093, 178720, 107500, 86760)),
    "let-base/dualarm3cam_let": ((176975, 175104, 107818, 89939), (177395, 175534, 108522, 90643)),
    "robocoin/dualarm3cam_agibot": ((172314, 166243, 106523, 88129), (172740, 166687, 107227, 88833)),
    "robocoin/dualarm3cam_galaxea": ((177521, 176673, 105578, 86496), (177927, 177083, 106282, 87200)),
    "robocoin/dualarm3cam_robomind_agilex": ((176800, 176775, 105596, 87930), (177214, 177185, 106300, 88634)),
    "robocoin/robocoin_piper": ((175125, 184541, 107024, 87596), (175545, 184935, 107728, 88300)),
    "robocoin/robocoin_realman": ((178750, 179315, 105756, 88910), (179160, 179721, 106460, 89614)),
    "robomind-v1.2/robomind_agilex": ((174800, 174699, 106288, 89954), (175226, 175119, 106992, 90658)),
    "robomind-v1.2/robomind_franka_1rgb": ((90311, 88450, 58450, 56415), (90743, 88894, 59154, 57119)),
    "robomind-v1.2/robomind_franka_3rgb": ((161117, 149745, 97382, 76403), (161509, 150177, 98086, 77107)),
    "robomind-v1.2/robomind_franka_dual": ((201744, 198972, 123150, 94672), (202162, 199392, 123854, 95376)),
}
TASKS = ("control", "rotation", "idm", "future_action", "grounding_2d3d")


@pytest.mark.parametrize("filename", FULL)
def test_full_spar_recipe(recipe, tmp_path, filename):
    model, _ = FULL[filename]
    path = CONFIG.with_name(filename)
    full = yaml.load(path.read_text(), Loader=UniqueKeyLoader)
    assert str(path.relative_to(CONFIG.parents[4])) in (CONFIG.parents[4] / "docs/sft.html").read_text()
    assert full["model"] == "${MODELS_DIR}/Qwen/" + model
    assert full["output_dir"] == "${RUNTIME_DIR}/outputs/" + path.stem
    assert full["run_name"] == full["swanlab_exp_name"] == path.stem
    assert full["resume"] == "auto" and full["report_to"] == ["swanlab"] and full["swanlab_project"] == "wmLLM"
    assert (full["max_global_batch_size"], full["max_steps"], full["save_interval"]) == (192, 3000, 500)
    assert full["warmup_steps"] == 100 and full["save_total_limit"] == 3
    assert not {"global_batch_size", "warmup_ratio", "gradient_accumulation_steps"}.intersection(full)
    assert full["fsdp"] == recipe["fsdp"] and full["bf16"] is True
    assert full["accelerator_config"]["gradient_accumulation_kwargs"]["sync_each_batch"]
    assert full["loss"] == "default" and full["stopping_strategy"] == "first_exhausted"
    moe = model == "Qwen4-35B-A3B"
    keys = {"router_aux_loss_coef", "freeze_parameters_regex"}
    assert full["parallel"] == (MOE_PARALLEL if moe else {"sp_size": 1})
    assert {"external_plugins", "experts_impl"}.isdisjoint(full)
    assert full["ENV"]["WM_SGLANG_START_TIMEOUT"] == (1800 if model in {"Qwen4-35B-A3B", "Qwen3.8-27B"} else 1200)
    if moe:
        assert full["attn_impl"] == "sdpa" and full["ENV"]["NGRAM_EMBEDDING_CPU_OFFLOAD"] == 1
        assert all(full[key] == recipe[key] for key in keys)
    else:
        assert full["attn_impl"] == "flash_attn" and keys.isdisjoint(full)
        assert "NGRAM_EMBEDDING_CPU_OFFLOAD" not in full["ENV"]

    (robot, honey), (outer, other) = sampling(full)
    assert robot.type == robot.name == "spar" and honey.type == honey.name == "honey_vqa"
    assert robot.samples is honey.samples is None and honey.options == {"global_shuffle": True}
    assert robot.path == str(tmp_path / "SPAR-SFT-RoboDesk/shards")
    assert robot.options["shards_root"] == str(tmp_path / "SPAR-CPT-RoboDesk/shards")
    assert (robot.weight, honey.weight) == (30.4, 69.6)
    assert tuple(robot.options["tasks"]) == TASKS
    assert list(robot.options["tasks"].values()) == [41.4, 10.4, 29.1, 17.1, 2.0]
    assert sum(robot.options["tasks"].values()) == pytest.approx(100)
    weights = [w for tags in robot.options["sources"].values() for w in tags.values()]
    assert len(weights) == 13 and sum(weights) == pytest.approx(100)
    assert all(round(w, 1) == w for w in weights)
    streams = create_dataset_source(robot, validate=False).substreams()
    assert len(streams) == len({s.id for s in streams}) == 53
    assert sum(s.probability for s in streams) == 1.0
    sources, groups, tasks = Counter(), Counter(), Counter()
    for stream in streams:
        group, task = stream.id.rsplit("/", 1)
        reader = stream.reader
        assert group == f"{reader.source}/{reader.embodiment}"
        assert reader.view == ("control" if task == "rotation" else task)
        assert reader.rotation == (task == "rotation")
        assert reader.max_turns == 4 and reader.horizon == 3
        assert stream.probability > 0
        sources[reader.source] += outer * stream.probability * TOKENS[group][int(moe)][TASKS.index(task)] / 64
        groups[group] += 100 * stream.probability
        tasks[task] += 100 * stream.probability
    assert tasks == pytest.approx(robot.options["tasks"], abs=1e-10)
    assert groups == pytest.approx({
        f"{source}/{tag}": weight
        for source, tags in robot.options["sources"].items() for tag, weight in tags.items()
    }, abs=1e-10)
    total = sum(sources.values())
    honey_tokens = other * (1812501 if moe else 1803909) / 1024
    # The shared one-decimal recipe should reach the token targets within 0.1 percentage point.
    assert 100 * total / (total + honey_tokens) == pytest.approx(35, abs=0.1)
    assert 100 * honey_tokens / (total + honey_tokens) == pytest.approx(65, abs=0.1)
    assert {k: 100 * v / total for k, v in sources.items()} == pytest.approx({
        "agibotworld-beta": 30, "robocoin": 20, "droid": 18,
        "galaxea-open-world": 12, "robomind-v1.2": 12, "let-base": 8,
    }, abs=0.1)
    # Only DROID supports grounding. Check the resulting global mix against the public document counts.
    counts = dict(zip(TASKS, (1_109_387, 278_182, 782_776, 460_707, 53_886), strict=True))
    assert tasks == pytest.approx({k: 100 * v / sum(counts.values()) for k, v in counts.items()}, abs=0.1)


@pytest.mark.parametrize("filename", FULL)
def test_spar_v2_changes_only_sampling_and_run_identity(recipe, filename):
    v1 = CONFIG.with_name(filename)
    v2 = CONFIG.with_name(filename.replace("v1_", "v2_", 1))
    expected = yaml.load(v1.read_bytes(), Loader=UniqueKeyLoader)
    expected["output_dir"] = "${RUNTIME_DIR}/outputs/" + v2.stem
    expected["swanlab_exp_name"] = expected["run_name"] = v2.stem
    robot, honey = expected["datasets"]["train"]
    robot["weight"], honey["weight"] = 90, 10
    actual = yaml.load(v2.read_bytes(), Loader=UniqueKeyLoader)
    assert actual == expected
    assert sampling(actual)[1] == pytest.approx([0.9, 0.1])
    assert str(v2.relative_to(CONFIG.parents[4])) in (CONFIG.parents[4] / "docs/sft.html").read_text()


@pytest.mark.parametrize("filename", [*FULL, *(n.replace("v1_", "v2_", 1) for n in FULL), CONFIG.name])
def test_training_evaluation_plan(filename, capsys):
    from wmllm.trainer import eval_benchmarks, sft

    path = CONFIG.with_name(filename)
    env = {"TRAIN_CONFIG": str(path), "NPROC_PER_NODE": "8"}
    _, _, native, _, _ = sft.read_recipe(env, CONFIG.parents[4])
    assert native["eval_strategy"] == "no"
    if path == CONFIG:
        assert "WM_TRAIN_BENCHMARKS" not in env
        assert yaml.safe_load(path.read_text())["evaluation"] == {"enabled": False}
        return
    # read_recipe runs build_plan through the same resolver as the real launcher.
    schedule = json.loads(env["WM_TRAIN_BENCHMARKS"])
    assert not schedule["before_train"] and not schedule["periodic"]
    assert env["EVALUATION_INTERVAL"] == "0" and env["EVALUATION_AFTER_TRAIN"] == "true"
    post = schedule["after_train"]
    assert post["purpose"] == "experiment" and post["on_unavailable"] == "fail"
    assert post["recording"] == {"save_trajectories": True, "save_videos": False, "save_logs": True}
    assert schedule["round_timeout"] == (43200 if "27b" in filename else 7200)
    assert post["ENV"]["WM_SGLANG_START_TIMEOUT"] == (
        1800 if ("27b" in filename or "qwen4" in filename) else 1200
    )
    assert post["distributed"] == {
        "stagger_seconds": 1,
        "min_free_gpu_mb": 8192,
        "node_timeout": 1800 if "27b" in filename else 600,
        "poll_interval": 1,
    }
    serving = post["serving"]
    assert serving["tp"] == FULL[filename.replace("v2_", "v1_", 1)][1] and serving["mem_fraction"] == 0.60
    assert serving["backend"] == "sglang" and serving["serve_mode"] == "tp_pool"
    assert serving["gpus"] == "auto" and serving["enable_thinking"] is False
    backend = serving["backend_args"]["sglang"]
    common = {"dtype": "bfloat16", "context_length": 16384, "max_running_requests": 8}
    if "qwen4" in filename:
        common.update(trust_remote_code=True, reasoning_parser="qwen4", default_chat_template_kwargs={"reasoning_effort": "off"},
                      ple_offload_embedding=False, disable_decode_cuda_graph=True, disable_prefill_cuda_graph=True)
    assert backend == common
    before_env = {"TRAIN_CONFIG": str(path), "NPROC_PER_NODE": "8", "RESUME": "auto", "evaluation_before_train": "true"}
    _, extra = sft.read_options([], before_env)
    assert not extra
    sft.read_recipe(before_env, CONFIG.parents[4])
    both = json.loads(before_env["WM_TRAIN_BENCHMARKS"])
    assert len(eval_benchmarks.due_tasks(both, 0, 3000, baseline=True)) == 8
    assert not eval_benchmarks.due_tasks(both, 500, 3000)
    assert both["after_train"] == post
    flags = json.loads(before_env["WM_EVAL_BACKEND_ARGS"])["sglang"]
    assert flags[flags.index("--tp-size") + 1] == str(serving["tp"])
    assert flags[flags.index("--mem-fraction-static") + 1] == "0.6"
    robotwin = post["tasks"][0]
    assert robotwin["all"] and robotwin["episodes"] == 10 and robotwin["config"] == "paused"
    assert all(t["episodes"] == 50 and t["all"] and t["budget_profile"] == "openvla-oft" and t["seed"] == 42
               for t in post["tasks"][1:5])
    eval_benchmarks.configure(schedule, env)
    assert re.findall(r"\[wm-eval\] (\S+) .*count=(\d+ [局题]) when=after_train", capsys.readouterr().out) == [
        ("robotwin/nanoastra", "500 局"), ("libero/libero_spatial", "500 局"), ("libero/libero_object", "500 局"),
        ("libero/libero_goal", "500 局"), ("libero/libero_10", "500 局"), ("erqa/official", "400 题"),
        ("cv-bench/test", "2638 题"), ("mmmu/validation", "900 题"),
    ]


@pytest.mark.parametrize("filename", [CONFIG.name, next(name for name in FULL if "qwen4" in name)])
@pytest.mark.parametrize(("nodes", "override", "expected"), [
    (2, None, 16), (4, None, 16), (6, None, 16), (1, 8, 8), (1, 1, 1),
    (1, None, None), (3, 3, None), (6, 32, None), (1, 0, None),
])
def test_moe_layout(filename, nodes, override, expected):
    from wmllm.trainer import sft

    env = {"TRAIN_CONFIG": str(CONFIG.with_name(filename)), "NNODES": str(nodes), "NPROC_PER_NODE": "8"}
    _, args = sft.read_options([] if override is None else [f"--EXPERT_MODEL_PARALLEL_SIZE={override}"], env)
    _, _, native, recipe_env, _ = sft.read_recipe(env, CONFIG.parents[4])
    assert native["parallel"] == MOE_PARALLEL
    model = {"model_type": "qwen4_moe", "text_config": {"num_experts": 256}}
    if expected is None:
        with pytest.raises(ValueError):
            sft.configure_parallelism("swift", native, env, recipe_env, model, "bf16", sft.native_flags(args))
        return
    sft.configure_parallelism("swift", native, env, recipe_env, model, "bf16", sft.native_flags(args))
    assert int(env.get("WM_FSDP2_EP_SIZE", 1)) == expected
    assert native["experts_impl"] == ("fsdp2_ep" if expected > 1 else "padded_grouped_mm")


def test_native_sft_contract_and_cli_overrides(recipe):
    before = deepcopy(recipe)
    train, weights = sampling(recipe)
    assert weights == pytest.approx([.291, .709])
    robot, honey = train
    assert robot.name == robot.type == "spar" and honey.name == honey.type == "honey_vqa"
    assert robot.options["tasks"] == {"control": 42.2, "rotation": 10.6, "idm": 29.7, "future_action": 17.5}
    assert [name.split("_")[1] for name in robot.options["interleave_shards"]] == ["0000", "0006", "0013", "0020", "0027"]
    assert recipe["resume"] is False and recipe["report_to"] == ["tensorboard"]
    assert [recipe[k] for k in ("max_global_batch_size", "max_steps", "warmup_steps", "save_interval",
                                 "save_total_limit")] == [32, 20, 2, 10, 2]
    edited, _, _ = parse_datasets_config(
        recipe["datasets"], {"DATA_DIR": "/frames", "CODE_DIR": "/compiled"},
        path_overrides={"spar": "/other"}, sample_overrides={"spar": 120},
    )
    assert edited[0].path == "/other" and edited[0].samples == 120
    assert edited[0].options["shards_root"] == "/frames/SPAR-CPT-RoboDesk/shards"
    assert recipe == before


def test_add_remove_and_reweight_sources_and_tasks(recipe):
    entries = recipe["datasets"]["train"]
    other = deepcopy(entries[0])
    other.update(name="other_state", weight=1)
    other["options"].pop("tasks")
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
    entries[0]["type"] = "wmllm.dataset.spar:SparSource"
    del entries[0]["options"]["tasks"]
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
    with pytest.raises(ValueError, match="calibration"):
        plan(recipe, {**data, "a": dict(data["a"], skipped=1)})
    del recipe["max_global_batch_size"]
    with pytest.raises(ValueError, match="global_batch_size"):
        plan(recipe)
    assert plan(recipe, global_batch_size=8)["a"]["draw_pct"] == 50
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


def test_three_layer_weight_calibration():
    from tools.data.check_spar_mix import solve_weights

    targets = {
        "robot": {"weight": 35, "sources": {
            "a": {"weight": 3, "streams": {"control": 3, "idm": 1}},
            "b": {"weight": 2, "streams": {"point": 1}},
        }},
        "vqa": {"weight": 65, "sources": {"v": {"weight": 1, "streams": {"honey": 1}}}},
    }
    lengths = {"control": 100, "idm": 300, "point": 250, "honey": 150}
    calibration = {k: {"draws": 10, "tokens": v * 10, "accepted": 5 if k == "honey" else 10}
                   for k, v in lengths.items()}
    weights = solve_weights(calibration, targets)
    assert sum(weights.values()) == pytest.approx(1)
    assert weights["control"] / weights["idm"] == pytest.approx(3)
    tokens = {k: v * lengths[k] for k, v in weights.items()}
    assert tokens["honey"] / sum(tokens.values()) == pytest.approx(.65)
    assert tokens["point"] / sum(tokens.values()) == pytest.approx(.35 * .4)
    with pytest.raises(ValueError, match="calibration"):
        solve_weights({}, targets)
    targets["robot"]["sources"]["b"]["streams"]["control"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        solve_weights(calibration, targets)


def test_plan_detects_tail_risk_before_mean_exhaustion(recipe):
    recipe.update(max_steps=10, global_batch_size=10)
    recipe["datasets"]["train"] = [
        {"name": name, "type": "honey_vqa", "path": "/x", "weight": 1, "samples": limit}
        for name, limit in (("early", 60), ("late", 95))
    ]
    report = plan(recipe)
    early = report["early"]
    assert early["draws_to_exhaustion"] == 120 and early["first_exhausted"]
    assert early["draws_p99"] == 62 and "warning" in early
    assert early["exhaustion_probability"] == pytest.approx(.02844396682)
    assert "warning" not in report["late"] and "first_exhausted" not in report["late"]


def test_template_filter_uses_supported_views(tmp_path):
    from tools.data.check_spar_template import template_specs
    from wmllm.dataset.spar import VIEWS

    entries = [{"source": src, "embodiment_tag": tag, "chunk_id": f"chunk_{i}_{src}__{tag}"}
               for i, (src, tag) in enumerate([("droid", "oxe_droid"), ("robocoin", "robocoin_realman")])]
    (tmp_path / "all_full").mkdir()
    (tmp_path / "all_full/row_sources.json").write_text(json.dumps({"total_chunks": 2, "shards": entries}))
    specs = list(template_specs(tmp_path, tmp_path / "shards", source="droid"))
    assert {spec.name for spec in specs} == {*VIEWS, "rotation"}
    assert all(s.type == "spar" and s.options["embodiment"] == "oxe_droid" for s in specs)
    specs = list(template_specs(tmp_path, tmp_path / "shards", embodiment="robocoin_realman"))
    assert all(s.options["source"] == "robocoin" and s.name != "grounding_2d3d" for s in specs)


def test_interleave_plan_and_calibration(recipe):
    entry = recipe["datasets"]["train"][0]
    spar = create_dataset_source(sampling(recipe)[0][0], validate=False)
    for name in spar.interleave_shards:
        folder, images = spar.path / name, spar.root / name
        folder.mkdir(parents=True)
        images.mkdir(parents=True)
        (images / "part-0000_frames.bin").touch()
        for kind in ("control", "rotation", "idm"):
            (folder / f"{kind}.jsonl").touch()
        (folder / "summary.json").write_text(json.dumps({
            "format": "spar-fast-v1", "shard": name, "total_rows": 1, "stats": {"rows": 1},
            "segments": {"control": 1, "rotation": 1, "idm": 1},
            "views_at_4_turns_horizon_3": {"control/control": 2, "rotation/control": 2,
                                          "idm/idm": 1, "control/future_action": 4},
        }))
    data = {f"interleave/{task}": {"draws": 10, "accepted": 10, "tokens": 100, "supervised": 5}
            for task in entry["options"]["tasks"]}
    data["honey_vqa"] = {"draws": 10, "accepted": 5, "skipped": 5, "tokens": 100, "supervised": 5}
    report = plan(recipe, data)
    assert list(report) == list(data)
    assert [v["draw_pct"] for v in report.values()] == pytest.approx([12.2802, 3.0846, 8.6427, 5.0925, 70.9])
    assert report["interleave/rotation"]["windows"] == 10
    assert report["interleave/idm"]["first_exhausted"]
    assert report["honey_vqa"]["tokens_pct"] == pytest.approx(70.9)
    assert sum(r["supervised_pct"] for r in report.values()) == pytest.approx(100)
    entry["samples"] = 2
    assert plan(recipe)["spar"]["first_exhausted"]
    del data["interleave/control"]
    with pytest.raises(ValueError, match="interleave/control"):
        plan(recipe, data)
    (spar.path / spar.interleave_shards[0] / "idm.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        plan(recipe)


def test_duplicate_task_key_rejected():
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        yaml.load("tasks: {control: 1, control: 2}", Loader=UniqueKeyLoader)
