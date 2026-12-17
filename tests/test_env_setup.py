"""A clone can resolve the training and evaluation environments without any assets."""

import pytest
import yaml

from scripts.env import setup

FAST = setup.ROOT / "configs/training/sft/fast_action"


@pytest.mark.parametrize("pattern,backend,expected", [
    ("v8_qwen4_*_fsdp2_*.yaml", "sglang", ["fp8", "vqa", "sglang-qwen4"]),
    ("v8_qwen4_*_megatron_*.yaml", "vllm", ["fp8", "vqa", "vllm-qwen4"]),
    ("v8_qwen3_5_*_fsdp2_*.yaml", "sglang", ["fp8", "vqa", "areal"]),
    ("v8_qwen3_5_*_fsdp2_*.yaml", "vllm", ["fp8", "vqa", "vllm"]),
])
def test_recipe_environments(monkeypatch, tmp_path, pattern, backend, expected):
    monkeypatch.setenv("EVAL_BACKEND", backend)
    monkeypatch.setenv("NNODES", "1")
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "absent"))
    monkeypatch.delenv("WM_SWIFT_PROFILE", raising=False)
    recipe = next(FAST.glob(pattern))
    assert setup.profiles(str(recipe)) == expected
    monkeypatch.setenv("NNODES", "6")
    assert setup.profiles(str(recipe)) == expected
    config = yaml.safe_load(recipe.read_text())
    config["evaluation"]["enabled"] = False
    local = tmp_path / "train.yaml"
    local.write_text(yaml.safe_dump(config))
    assert setup.profiles(str(local)) == ["fp8"]
    assert not (tmp_path / "absent").exists()


def test_plan_reuses_environments_without_installing(monkeypatch, tmp_path, capsys):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("RUNTIME_DIR", str(runtime))
    monkeypatch.setattr("sys.argv", ["setup.py", "--plan", "fp8", "vqa", "fp8", "areal"])
    setup.main()
    assert capsys.readouterr().out.split() == [str(runtime), "fp8", "vqa", "areal"]
    assert not runtime.exists()


def test_public_sources_include_router_without_duplicate_packages(tmp_path):
    lock = setup.LOCKS / "vqa_eval/requirements.lock"
    sources = lock.with_name("sources.lock")
    base = setup.public_requirements(lock, sources, tmp_path)

    def packages(path):
        return [s.split()[0].split("==")[0] for s in path.read_text().splitlines() if s and not s.startswith("#")]

    merged = packages(base) + packages(sources)
    assert len(set(merged)) == len(merged)
    assert set(packages(lock)) | {"litellm"} <= set(merged)
    for name, _, filename, _, _ in setup.PROFILES.values():
        assert name and (setup.LOCKS / filename).is_file()
        assert "file:///" not in (setup.LOCKS / filename).read_text()


@pytest.mark.parametrize("backend", ["swift", "areal"])
def test_rl_uses_selected_backend(tmp_path, monkeypatch, backend):
    monkeypatch.delenv("RL_BACKEND", raising=False)
    recipe = tmp_path / "rl.yaml"
    recipe.write_text(f"rl_backend: {backend}\n")
    assert setup.profiles(str(recipe)) == [backend]


def test_setup_does_not_overwrite_offline_runtime(tmp_path):
    ready = tmp_path / "envs/swift-fp8-py312/.wm-ready"
    ready.parent.mkdir(parents=True)
    ready.write_text("offline")
    with pytest.raises(SystemExit, match="Different runtime"):
        setup.setup("fp8", tmp_path, check=False)
    assert ready.read_text() == "offline"
