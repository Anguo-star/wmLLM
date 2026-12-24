"""Exercise real extraction and manifests without touching a user's environments."""

import json
import stat
import sys
import zipfile
from types import SimpleNamespace

import pytest

from scripts.env import setup_libero_env as setup
from scripts.env import setup_simpler_env
from wmllm.eval.benchmarks import libero_runtime as lib
from wmllm.eval.benchmarks.adapters import simpler
from wmllm.eval.benchmarks.availability import digest
from wmllm.eval.benchmarks.types import BenchmarkError


@pytest.mark.parametrize(
    "unsafe",
    [
        "a/assets/../escape",
        "/root/assets/image",
        "../assets/a",
        "a/assets/foo\\..\\..",
        "assets/C:/escape",
        "badprefix/a",
    ],
)
def test_zip_escape(tmp_path, unsafe):
    archive = tmp_path / "assets.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("library/assets/ok.txt", "ok")
        z.writestr(unsafe, "secret")
    with pytest.raises(BenchmarkError):
        setup.extract_assets(archive, tmp_path / "final", digest(archive))
    assert not (tmp_path / "final").exists() and not (tmp_path / "escape").exists()


def test_no_symlinks(tmp_path):
    path = tmp_path / "assets.zip"
    item = zipfile.ZipInfo("prefix/assets/link")
    item.external_attr = stat.S_IFLNK << 16
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(item, "../escape")
    with pytest.raises(BenchmarkError):
        setup.extract_assets(path, tmp_path / "final", digest(path))


def test_digest_and_idempotence(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    path = tmp_path / "assets.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("several/dirs/assets/scenes/table.xml", "table")
    out = lib.locations("plus").assets
    with pytest.raises(BenchmarkError):
        setup.extract_assets(path, out, "wrong")
    sha = digest(path)
    setup.extract_assets(path, out, sha)
    table = out / "scenes/table.xml"
    ino = table.stat().st_ino
    setup.extract_assets(path, out, sha)
    assert table.read_text() == "table" and table.stat().st_ino == ino
    for target in ("original", "plus"):
        p = lib.locations(target)
        setup.configure(p, {})
        setup.configure(p, {})
        assert json.loads((p.config / "config.yaml").read_text())["assets"] == str(p.assets)
    assert not (tmp_path / ".libero").exists()


def test_only_verified_state_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    paths = lib.locations("original")
    state = paths.lib / "init_files/test.pruned_init"
    state.parent.mkdir(parents=True)
    state.write_bytes(b"verified")
    manifest = {"init_files/test.pruned_init": digest(state)}
    paths.info = {"states": lib.manifest_hash(manifest)}
    setup.configure(paths, manifest)
    calls = []

    def load(buf, **kw):
        calls.append((buf.read(), kw))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=load))
    lib.load_state(paths, state)
    state.write_bytes(b"changed")
    with pytest.raises(BenchmarkError):
        lib.load_state(paths, state)
    outside = tmp_path / "untrusted.pruned_init"
    outside.write_bytes(b"verified")
    with pytest.raises(BenchmarkError):
        lib.load_state(paths, outside)
    assert calls == [(b"verified", {"map_location": "cpu", "weights_only": False})]


def test_simpler_grid_no_inference(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    simpler.root().mkdir(parents=True)
    script = simpler.root() / "launch.sh"
    script.write_text(
        'for ckpt in a b; do\n CUDA_VISIBLE_DEVICES=0 python simpler_env/main_inference.py --ckpt-path "$ckpt" --env-name A\ndone\n'
    )
    assert list(setup_simpler_env.launches(script)) == [["--ckpt-path", "unused", "--env-name", "A"]]


@pytest.mark.parametrize("probe_ok", [False, True])
def test_nfs_asset_publication(monkeypatch, tmp_path, probe_ok):
    from pathlib import Path

    archive = tmp_path / "assets.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("library/assets/scenes/table.xml", "table")
    out = tmp_path / "final"
    rename = Path.rename

    def deny_move(path, target):
        if target == out or not probe_ok:
            raise PermissionError
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", deny_move)
    setup.extract_assets(archive, out, digest(archive))
    assert (out / "scenes/table.xml").read_text() == "table"
    assert (out / ".archive-sha256").read_text() == digest(archive)


def test_nfs_stage_and_git_scope(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.delenv("WM_SIMPLER_DIR", raising=False)
    paths = lib.locations("plus")
    paths.local = tmp_path / "missing"
    calls = []

    def git(args, check):
        assert check and args[:3] == ["git", "-c", "safe.directory=*"]
        calls.append(args[3:])
        if args[3] == "clone":
            (args[-1] / ".git").mkdir(parents=True)
            (args[-1] / "libero/libero").mkdir(parents=True)
            (args[-1] / "ManiSkill2_real2sim/mani_skill2_real2sim").mkdir(parents=True)
            (args[-1] / "ManiSkill2_real2sim/.git").touch()

    def deny_move(*args):
        raise PermissionError

    monkeypatch.setattr(setup.subprocess, "run", git)
    monkeypatch.setattr(Path, "rename", deny_move)
    monkeypatch.setattr(setup, "verify", lambda *a: {"state": "verified"})
    with pytest.raises(BenchmarkError, match="offline"):
        setup.stage(paths, offline=True)
    assert not calls
    assert setup.stage(paths, offline=False) == {"state": "verified"}
    link = paths.lib / "assets"
    assert not link.readlink().is_absolute() and link.resolve() == paths.assets.resolve()
    assert (paths.root / "REVISION").read_text() == paths.info["revision"]
    setup_simpler_env.checkout(offline=False)
    assert [args[0] for args in calls] == ["clone", "-C", "clone", "-C", "-C", "-C"]
    info = lib.SOURCES["simpler"]
    assert calls[3][2:] == ["checkout", "--detach", info["revision"]]
    assert calls[4][2:5] == ["submodule", "update", "--init"]
    assert calls[5][1:] == [simpler.root() / info["submodule"], "checkout", "--detach", info["submodule_revision"]]


def test_uv_local_cache_and_python(monkeypatch, tmp_path):
    from scripts.env import benchmark_setup

    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "shared"))
    monkeypatch.delenv("WM_UV_CACHE_DIR", raising=False)
    monkeypatch.setattr(benchmark_setup.shutil, "which", lambda cmd: "/usr/bin/" + cmd)
    calls = []

    def capture(args, *, env, check=True):
        calls.append(args)
        assert check and env["UV_OFFLINE"] == "1" and env["UV_LINK_MODE"] == "copy"
        assert env["UV_CACHE_DIR"].startswith("/tmp/wm-uv-cache-")
        return b"setuptools==80.10.2"

    monkeypatch.setattr(benchmark_setup.subprocess, "run", capture)
    monkeypatch.setattr(benchmark_setup.subprocess, "check_output", capture)
    base = tmp_path / "venv"
    base.mkdir()
    benchmark_setup.install(base, "requirements-simpler.in", [], offline=True)
    assert calls[0][1:] == ["venv", "--python", "/usr/bin/python3.10", base]
    assert "setuptools<81" in calls[1][-1].read_text().splitlines()
    assert (base / "installed.lock").read_bytes() == b"setuptools==80.10.2"
