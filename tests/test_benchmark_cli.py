"""The copy button must produce a command with exactly the HTTP semantics."""

import json
import shlex

import pytest

from apps.console.benchmark_api import BenchmarkAPI
from wmllm.eval import __main__
from wmllm.eval.benchmarks.cli import dispatch, parser
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.types import wire


@pytest.mark.parametrize(
    "data",
    [
        {"benchmark": "erqa", "question_id": "ERQA_116"},
        {"benchmark": "erqa", "question_type": "Spatial Reasoning", "protocol": "lmms_eval_0_7_4"},
        {"benchmark": "erqa", "purpose": "official", "all": True, "model": "local:Test Model"},
        {"benchmark": "inspatio", "case": "obj_000010-left", "policy": "empty"},
        {"benchmark": "inspatio", "all": True, "purpose": "experiment"},
        {"benchmark": "robotwin", "protocol": "nanoastra", "all": True, "config": "streaming"},
        {
            "benchmark": "robotwin",
            "config": "demo_randomized",
            "task": "click_bell",
            "seed": 200000,
            "episodes": 2,
        },
    ],
)
def test_round_trip(data, tmp_path, monkeypatch):
    monkeypatch.setenv("WM_BENCHMARK_MODELS", "local:Test Model")
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path / "with spaces' test"))
    service = BenchmarkService()
    if service.check(data["benchmark"], data.get("protocol")).installation != "installed":
        pytest.skip("requires local benchmark manifest")
    result, status = BenchmarkAPI(service).post("/benchmark/plan", data)
    assert status == 200
    args = shlex.split(result["command"])
    assert args[:4] == ["python", "-m", "wmllm.eval", "benchmark"]
    parsed = vars(parser().parse_args(args[4:] + ["--dry-run"]))
    parsed.pop("json")
    assert dispatch(service, parsed.pop("operation"), parsed) == result["plan"]
    assert not list(tmp_path.iterdir())


def test_cli_json(capsys):
    assert __main__.main(["benchmark", "list", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 11
    assert __main__.main(["benchmark", "tasks", "libero-max", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 8
    assert __main__.main(["benchmark", "check", "--all", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 26
    assert __main__.main(["benchmark", "run", "erqa", "--seed", "0", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["code"] == "INVALID_REQUEST"
    assert wire(BenchmarkService().results("libero-max")) is not None


def test_storage_entrypoints(tmp_path, monkeypatch, capsys):
    from scripts.env.setup_benchmarks import main

    for key in ("WM_AG_DATA", "WM_DOWNLOAD_DIR", "DATA_DIR", "WM_RUNTIME", "RUNTIME_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WM_CONFIG_FILE", str(tmp_path / "config.json"))
    target = tmp_path / "storage with spaces"
    assert main(["--set-download-dir", str(target), "--json"]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["source"] == "config" and saved["download_dir"] == str(target)
    assert __main__.main(["benchmark", "paths", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == saved
    assert main(["--show-paths", "--download-dir", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["source"] == "argument"
    args = ["--asset", "robotwin-runtime", "--asset", "track-b-v1", "--json"]
    assert __main__.main(["benchmark", "setup", "--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [f["status"] for f in plan["items"]] == ["manual_required", "pending_publish"]
    assert main(["--plan", *args]) == 0
    assert json.loads(capsys.readouterr().out) == plan
    assert main(["--check", *args]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]
    assert main(["--offline", *args]) == 1
    assert not target.exists()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--plan"],
        ["--group", "all", "--asset", "vqa"],
        ["--plan", "--check", "--asset", "vqa"],
        ["--smoke", "--plan", "--asset", "vqa"],
        ["--smoke", "--check", "--group", "open-lite"],
        ["--set-download-dir", "/tmp/x", "--asset", "vqa"],
    ],
)
def test_setup_guardrails(args):
    from scripts.env.setup_benchmarks import main

    try:
        code = main(args)
    except SystemExit as exc:
        code = exc.code
    assert code in (1, 2)


def test_download_dir_shell(tmp_path, monkeypatch):
    import subprocess

    for key in ("DATA_DIR", "WM_VQA_DATA_DIR", "WM_RUNTIME", "RUNTIME_DIR", "WM_TRACK_B_BUNDLE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WM_DOWNLOAD_DIR", str(tmp_path / "shadowed"))
    path = tmp_path / "path with spaces=$(false)"
    output = subprocess.check_output(
        [
            "bash",
            "scripts/eval/run_eval.sh",
            f"--DOWNLOAD_DIR={path}",
            "--dry-run",
            "--MODEL_DIR=/demo",
            "--",
            "suite",
            "open-lite",
        ],
        text=True,
    )
    assert f"WM_DOWNLOAD_DIR={path}\n" in output and f"DATA_DIR={path}/data\n" in output
    assert f"WM_RUNTIME={path}/wm_runtime\n" in output and not path.exists()
