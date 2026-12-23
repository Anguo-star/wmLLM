import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from wmllm import paths
from wmllm.eval.benchmarks import assets, execution


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    for key in (
        *paths.path_environment(paths.resolve_paths(tmp_path)),
        "WM_AG_DATA",
        "WM_CONFIG_FILE",
        "HF_TOKEN",
        "HF_ENDPOINT",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "LOCALAPPDATA",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("WM_DOWNLOAD_DIR", str(tmp_path / "downloads"))
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path / "results"))


def manifest(tmp_path, monkeypatch, spec):
    source = tmp_path / "assets.json"
    source.write_text(json.dumps({"version": 1, "assets": {"test": spec}}))
    monkeypatch.setattr(assets, "MANIFEST", source)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("dest", "/tmp/file"),
        ("dest", "python/x"),
        ("dest", "vqa/../outside"),
        ("dest", "vqa/C:/path"),
        ("dest", "vqa/\\escape"),
        ("dest", "vqa/.wm-assets/test"),
        ("file", "/x"),
        ("repo_id", "foo/../../a"),
        ("sha256", "0" * 64),
        ("sha256", "todo"),
        ("sha256", None),
        ("revision", "main"),
        ("bytes", -1),
        ("extract", "exe"),
        ("kind", "python"),
        ("command", "echo test"),
        ("installer", "vqa"),
        ("status", "other"),
        ("module", "wmllm.paths"),
    ],
)
def test_manifest_rejects(tmp_path, monkeypatch, field, invalid):
    f = assets.load_manifest()["assets"]["vqa"]["files"][0]
    manifest(tmp_path, monkeypatch, {"kind": "hf", **f, field: invalid})
    with pytest.raises(ValueError):
        assets.load_manifest()


def test_bad_installer(tmp_path, monkeypatch):
    manifest(tmp_path, monkeypatch, {"kind": "installer", "installer": "cmd"})
    with pytest.raises(ValueError):
        assets.load_manifest()


def test_groups():
    lite = {
        "libero-original",
        "libero-plus",
        "vqa",
        "vqa-runtime",
        "robotwin-assets",
        "robotwin-runtime",
    }
    assert (
        set(assets.select_assets(group="open-lite"))
        == set(assets.select_assets(group="open-full"))
        == lite
    )
    own = assets.select_assets(group="own-suite")
    assert set(own) == {
        "inspatio",
        "robotwin-assets",
        "robotwin-runtime",
        "track-b-v1",
        "inspatio-isaac62",
    }
    assert own["inspatio-isaac62"]["status"] == "manual_required"
    more = assets.select_assets(group="open-extensions")
    assert {
        "libero-max",
        "mail-bench",
        "roboquiz-vqa",
        "roboquiz-isaac51",
        "simpler",
    } <= more.keys()
    assert more["libero-max"]["status"] == "unsupported"
    assert set(assets.select_assets(group="all")) == lite | set(own) | set(more)


def test_read_only(tmp_path, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("unexpected write or worker")

    monkeypatch.setattr(subprocess, "Popen", forbid)
    monkeypatch.setattr(execution, "file_lock", forbid)
    monkeypatch.setattr(assets.io, "download_file", forbid)
    monkeypatch.setattr(assets.io.urllib.request, "build_opener", forbid)
    for action in (assets.plan_assets, assets.check_assets):
        items = {i["id"]: i for i in action(group="all")}
        assert items["robotwin-runtime"]["status"] == "manual_required"
        assert items["track-b-v1"]["status"] == "pending_publish"
        assert sum(f["bytes"] for f in items["vqa"]["files"]) == 823451802
        zips = items["robotwin-assets"]["files"]
        assert len(zips) == 3 and all(
            f["url"].startswith("https://huggingface.co/datasets/") for f in zips
        )
    assert not list(tmp_path.iterdir())


def test_offline(tmp_path, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("unexpected download")

    monkeypatch.setattr(assets.io, "download_file", forbid)
    monkeypatch.setattr(subprocess, "Popen", forbid)
    result = assets.install_assets(
        assets=["vqa", "inspatio", "robotwin-assets", "robotwin-runtime"], offline=True
    )
    assert [i["status"] for i in result] == [
        "failed",
        "manual_required",
        "failed",
        "manual_required",
    ]
    assert not list(tmp_path.iterdir())


def test_fresh_clone(tmp_path, monkeypatch):
    monkeypatch.delenv("WM_DOWNLOAD_DIR")
    import shutil

    root = tmp_path / "src/wmLLM"
    for sub in ("wmllm", "configs/eval"):
        shutil.copytree(assets.ROOT / sub, root / sub, ignore=shutil.ignore_patterns("__pycache__"))
    target = root / "scripts/env/setup_benchmarks.py"
    target.parent.mkdir(parents=True)
    shutil.copy(assets.ROOT / "scripts/env/setup_benchmarks.py", target)
    first = subprocess.check_output(
        [sys.executable, "-S", "-m", "wmllm.eval", "benchmark", "paths", "--json"], cwd=root
    )
    fallback = tmp_path / ("AppData/Local" if os.name == "nt" else ".local/share") / "wmllm"
    assert json.loads(first)["download_dir"] == str(fallback)
    plan = json.loads(
        subprocess.check_output(
            [sys.executable, "-S", target, "--asset", "vqa", "--plan", "--json"], cwd=root
        )
    )
    assert plan["items"][0]["files"][0]["path"] == str(
        fallback / "data/vqa_benchmarks/erqa/test.parquet"
    )
    assert not fallback.exists()


def test_bind_paths(tmp_path):
    folder = tmp_path / "assets/robotwin/embodiments"
    robot = folder / "test"
    robot.mkdir(parents=True)
    tmp = robot / "curobo_left_tmp.yml"
    tmp.write_text("urdf_path: ${ASSETS_PATH}/assets/embodiments/test/model.urdf")
    other = robot / "curobo.yml"
    other.write_text("cluster")
    (robot / "curobo_tmp.yml").write_text("unchanged template")
    assets.bind_robotwin_paths(folder)
    assert other.read_text() == "cluster"
    assert (robot / "curobo_left.yml").read_text() == f"urdf_path: {robot}/model.urdf"
    assert "${ASSETS_PATH}" in tmp.read_text()


def test_scene_pack(tmp_path, monkeypatch):
    p = paths.current_paths()
    archive = p.runtime / "offline/test/scene.zip"
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("scene/model.xml", "test")
    f = {
        "kind": "hf",
        "repo_id": "org/name",
        "file": "scene.zip",
        "revision": "ab" * 20,
        "sha256": assets.digest(archive),
        "dest": "eval/track_b/v1",
        "extract": "zip",
        "strip_prefix": "scene",
    }
    manifest(tmp_path, monkeypatch, f)
    assert assets.install_assets(assets=["test"], offline=True)[0]["status"] == "verified"
    assert list(p.track_b_bundle.iterdir()) == [p.track_b_bundle / "model.xml"]
    marker = p.track_b_bundle.parent / ".wm-assets/test.json"
    assert json.loads(marker.read_text())["sha256"] == f["sha256"]
    marker.write_text("{}")
    assert assets.check_assets(assets=["test"])[0]["status"] == "invalid"


def test_plain_local_hash(tmp_path, monkeypatch):
    erqa = tmp_path / "my erqa"
    monkeypatch.setenv("WM_BENCHMARK_ERQA_DIR", str(erqa))
    erqa.mkdir()
    target = erqa / "test.parquet"
    target.write_text("test")
    manifest(
        tmp_path,
        monkeypatch,
        {
            "kind": "hf",
            "repo_id": "org/name",
            "revision": "ab" * 20,
            "file": "test",
            "dest": "vqa/erqa/test.parquet",
            "sha256": assets.digest(target),
        },
    )
    assert assets.plan_assets(assets=["test"])[0]["status"] == "present"
    assert assets.check_assets(assets=["test"])[0]["status"] == "verified"
    target.write_text("evil")
    assert assets.check_assets(assets=["test"])[0]["status"] == "invalid"


def test_windows_vqa_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "os", SimpleNamespace(name="nt"))
    lock = assets.ROOT / "environments/vqa_eval/requirements.lock"
    (tmp_path / ".wm-ready").write_bytes(lock.read_bytes())
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/python").touch()
    assert assets._vqa_ready(tmp_path) == "invalid"
    (tmp_path / "Scripts").mkdir()
    (tmp_path / "Scripts/python.exe").touch()
    assert assets._vqa_ready(tmp_path) == "verified"


@pytest.mark.parametrize("online", [True, False])
def test_vqa_marker(online, monkeypatch):
    base = paths.current_paths().runtime / "envs/vqa-eval-py312"
    python = base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    lock = assets.ROOT / "environments/vqa_eval/requirements.lock"
    stamp = hashlib.sha256(
        b"3.12.14" + lock.read_bytes() + lock.with_name("sources.lock").read_bytes()
    ).hexdigest()
    marker = base / ".wm-ready"
    data = ("uv-" + stamp + "\n").encode() if online else lock.read_bytes()
    marker.write_bytes(data)
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("clobbered existing install")
    )
    assert assets.install_assets(assets=["vqa-runtime"], offline=online)[0]["status"] == "verified"
    assert marker.read_bytes() == data
    marker.write_text("stale")
    assert assets.check_assets(assets=["vqa-runtime"])[0]["status"] == "invalid"


@pytest.mark.parametrize(
    "asset,offline,expected",
    [
        ("vqa-runtime", True, ["setup_vqa_eval_env.sh", "vqa-eval"]),
        ("vqa-runtime", False, ["setup.py", "vqa"]),
        ("libero-plus", True, ["setup_libero_env.py", "--target", "plus", "--offline"]),
        ("libero-original", False, ["setup_libero_env.py", "--target", "original"]),
        ("simpler", True, ["setup_simpler_env.py", "--offline"]),
        ("inspatio", False, ["setup_inspatio_env.py", "--extra"]),
        ("robotwin-runtime", True, ["setup_robotwin_env.sh"]),
    ],
)
def test_delegate(asset, offline, expected, monkeypatch):
    p = paths.current_paths()
    if asset == "robotwin-runtime":
        archive = Path(assets.plan_assets(assets=[asset])[0]["archive"])
        archive.parent.mkdir(parents=True)
        archive.touch()
        pins = (assets.ROOT / "environments/sim/pins.env").read_text()
        sha = next(
            line.split("=")[1]
            for line in pins.splitlines()
            if line.startswith("ROBOTWIN_ARCHIVE_SHA256=")
        )
        monkeypatch.setattr(assets, "digest", lambda _: sha)
    calls = []

    def capture(cmd, *, env, **kwargs):
        assert kwargs["check"] and kwargs["cwd"] == assets.ROOT
        assert paths.path_environment(p).items() <= env.items()
        assert env["WM_EVAL_OUTPUT"] == os.environ["WM_EVAL_OUTPUT"]
        if offline:
            assert env["UV_OFFLINE"] == "1"
        calls.append([Path(cmd[-len(expected)]).name, *cmd[len(cmd) - len(expected) + 1 :]])
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", capture)
    assert assets.install_assets(assets=[asset], offline=offline)[0]["status"] == "failed"
    assert calls == [expected]
