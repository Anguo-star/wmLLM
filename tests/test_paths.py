import json
import os
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from wmllm import paths
from wmllm.eval.benchmarks import availability, execution
from wmllm.eval.benchmarks.types import RunRequest
from wmllm.real2sim import dataset_dir, inspatio_runtime


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for key in (
        *paths.path_environment(paths.resolve_paths(tmp_path)),
        "WM_CONFIG_FILE",
        "WM_AG_DATA",
        "LOCALAPPDATA",
        "XDG_DATA_HOME",
        "XDG_CONFIG_HOME",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(paths, "ROOT", tmp_path / "src/wmLLM")


def test_precedence(tmp_path, monkeypatch):
    p = paths.current_paths()
    data = "AppData/Local" if os.name == "nt" else ".local/share"
    config = "AppData/Local" if os.name == "nt" else ".config"
    assert p.download_dir == tmp_path / data / "wmllm"
    assert p.config_file == tmp_path / config / "wmllm/paths.json"
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "local"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert paths.current_paths().download_dir == tmp_path / "local/wmllm"
    base = tmp_path / ("local" if os.name == "nt" else "config")
    assert paths.current_paths().config_file == base / "wmllm/paths.json"
    workspace = tmp_path / "ag_data"
    monkeypatch.setattr(paths, "ROOT", workspace / "code/wmLLM")
    assert paths.current_paths().source == "default"
    (workspace / "wm_runtime").mkdir(parents=True)
    assert paths.current_paths().download_dir == workspace
    (workspace / "wm_runtime").rmdir()
    (workspace / "data").mkdir()
    assert paths.current_paths().download_dir == workspace
    monkeypatch.setattr(paths, "ROOT", workspace / "src/wmLLM")
    assert paths.current_paths().source == "default"
    cfg = tmp_path / "custom.json"
    monkeypatch.setenv("WM_CONFIG_FILE", str(cfg))
    saved = paths.set_download_dir(tmp_path / "saved")
    assert saved.config_file == cfg and saved.source == "config"
    assert json.loads(cfg.read_text()) == {"download_dir": str(saved.download_dir)}
    for key in ("WM_AG_DATA", "WM_DOWNLOAD_DIR"):
        monkeypatch.setenv(key, str(tmp_path / key))
        assert paths.current_paths().download_dir == tmp_path / key
        assert paths.set_download_dir(tmp_path / "new").overridden_by_env == (key,)
    assert paths.resolve_paths(tmp_path).download_dir == tmp_path
    assert not (tmp_path / "new").exists()


def test_windows_config(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_config_file", partial(paths._config_file, windows=True))
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert paths._config_file(None) == tmp_path / "AppData/Local/wmllm/paths.json"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    canonical = tmp_path / "local/wmllm/paths.json"
    legacy = tmp_path / ".config/wmllm/paths.json"
    legacy.parent.mkdir(parents=True)
    original = json.dumps({"download_dir": str(tmp_path / "old")})
    legacy.write_text(original)
    assert paths.current_paths().download_dir == tmp_path / "old"
    assert not canonical.exists()
    assert paths.set_download_dir(tmp_path / "new").config_file == canonical
    assert paths.current_paths().download_dir == tmp_path / "new"
    assert legacy.read_text() == original
    canonical.write_text("{")
    with pytest.raises(ValueError, match="Invalid download_dir config"):
        paths.current_paths()
    monkeypatch.setenv("WM_CONFIG_FILE", str(tmp_path / "env.json"))
    assert paths.set_download_dir(tmp_path).config_file == tmp_path / "env.json"
    explicit = tmp_path / "explicit.json"
    assert paths.set_download_dir(tmp_path / "other", config_file=explicit).config_file == explicit
    assert paths.current_paths().download_dir == tmp_path


def test_atomic_corrupt(tmp_path, monkeypatch):
    config = paths.set_download_dir(tmp_path).config_file

    def fail(*args):
        raise PermissionError

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(PermissionError):
        paths.set_download_dir(tmp_path / "other")
    assert paths.current_paths().download_dir == tmp_path and list(config.parent.iterdir()) == [
        config
    ]
    for content in ("{", "[]", "{}", '{"download_dir":3}', '{"download_dir":"relative"}'):
        config.write_text(content)
        with pytest.raises(ValueError, match="config"):
            paths.current_paths()


def test_strict(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    file = tmp_path / "file"
    file.touch()
    for value in (
        1,
        None,
        "",
        " ",
        "/a\0b",
        "/a\tb",
        "/a\nb",
        "/a\x7fb",
        "../a",
        "/a/../b",
        str(link),
        str(link / "dir"),
        str(file),
        str(file / "x"),
    ):
        with pytest.raises(ValueError):
            paths.validate_download_dir(value)


@pytest.mark.parametrize("raw", [
    "D:\\", "D:/", r"C:\wmllm", "D:/a b/目录", r"z:/mix\it/up", r"C:\com10\auxiliary",
])
def test_windows_syntax(raw):
    assert paths.validate_download_dir_syntax(raw, windows=True) == PureWindowsPath(raw)


@pytest.mark.parametrize("raw", [
    None, 1, "", "  ", "C:/a\x1f", "C:/a\x7f", "C:/a\x9f", "É:/a", "1:/b",
    r"\\server\share", "//server/share", r"\\?\C:\a", r"\\.\pipe\x", "C:relative",
    r"\no_drive", "/posix", r"C:\a\..\b", r"C:\a:stream", r"C:\a*b", r"C:\a|b",
    r'C:\a"b', "C:/a?b", "C:/a<b", "C:/a>b", r"C:\CON", r"C:\con.bar",
    r"C:\dir\nul.txt", r"C:\dir\COM¹", r"C:\dir\LPT2.log", r"C:\dir \sub",
    r"C:\dir.\sub", "D:/dir ", "D:/dir.", "D:/./child", "D:/prn.aux", "D:/Aux .txt",
])
def test_windows_invalid(raw):
    with pytest.raises(ValueError):
        paths.validate_download_dir_syntax(raw, windows=True)


def test_device_names_and_posix_syntax():
    for device in ("cOm", "lpT"):
        for digit in "0123456789¹²³":
            with pytest.raises(ValueError):
                paths.validate_download_dir_syntax(f"D:/{device}{digit}.txt/a", windows=True)
    assert str(paths.validate_download_dir_syntax("/dir/CON:1", windows=False)) == "/dir/CON:1"
    for raw in ("C:/dir", "/a/../b", "/a\x80b"):
        with pytest.raises(ValueError):
            paths.validate_download_dir_syntax(raw, windows=False)


@pytest.mark.parametrize("metadata", [
    {"st_reparse_tag": 42}, {"st_file_attributes": stat.FILE_ATTRIBUTE_REPARSE_POINT}, {},
])
def test_reparse_ancestor(tmp_path, monkeypatch, metadata):
    folder = tmp_path / "folder"
    folder.mkdir()
    child = folder / "missing/leaf"
    assert paths.validate_download_dir(str(child)) == child
    lstat = Path.lstat

    def inspect(path):
        if path == folder:
            return SimpleNamespace(st_mode=stat.S_IFDIR, **metadata)
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", inspect)
    monkeypatch.setattr(os.path, "isjunction", lambda p: not metadata and p == folder, raising=False)
    with pytest.raises(ValueError, match="reparse"):
        paths.validate_download_dir(str(child))


def test_granular(tmp_path, monkeypatch):
    keys = [
        "DATA_DIR",
        "RUNTIME_DIR",
        "WM_VQA_DATA_DIR",
        "WM_BENCHMARK_ERQA_DIR",
        "WM_TRACK_B_BUNDLE",
    ]
    for key in keys:
        monkeypatch.setenv(key, str(tmp_path / key))
    p = paths.resolve_paths(tmp_path)
    assert list(p.overridden_by_env) == keys
    assert (p.data_dir, p.runtime, p.vqa_dir, p.erqa_dir, p.track_b_bundle) == tuple(
        tmp_path / k for k in keys
    )
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path / "runtime"))
    monkeypatch.setenv("WM_EVAL_OUTPUT", "keep")
    assert availability.worker_environment()["RUNTIME_DIR"] == str(tmp_path / "runtime")
    assert availability.worker_environment()["WM_EVAL_OUTPUT"] == "keep"
    assert inspatio_runtime() == tmp_path / "runtime"
    assert dataset_dir({"dataset": "test"}) == tmp_path / "DATA_DIR/test"


def test_track_b(tmp_path):
    p = paths.set_download_dir(tmp_path)
    new = p.eval_assets_dir / "track_b/v1"
    legacy = p.runtime / "eval/manifests/track_b/v1"
    assert p.track_b_bundle == new
    legacy.mkdir(parents=True)
    assert paths.current_paths().track_b_bundle == legacy
    new.parent.mkdir(parents=True)
    new.symlink_to(tmp_path / "absent")
    assert paths.current_paths().track_b_bundle == new
    new.unlink()
    new.symlink_to(legacy)
    assert paths.current_paths().track_b_bundle == new
    new.unlink()
    new.mkdir()
    assert paths.current_paths().track_b_bundle == new


def test_snapshot(tmp_path):
    first = paths.set_download_dir(tmp_path / "first")
    with paths.use_paths(first):
        second = paths.set_download_dir(tmp_path / "second")
        assert paths.current_paths() == first
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(paths.current_paths).result() == second
        with paths.use_paths(second):
            assert paths.current_paths() == second
        assert paths.current_paths() == first
    assert paths.current_paths() == second
    jobs = execution.JobManager()
    signal = threading.Event()

    def callback(job):
        assert signal.wait(5)
        return availability.worker_environment()["WM_RUNTIME"]

    job = jobs.submit("preview", RunRequest("erqa"), callback)
    paths.set_download_dir(tmp_path / "third")
    signal.set()
    assert jobs.wait(job) == str(second.runtime)


def test_distributed_worker_snapshot(monkeypatch, tmp_path):
    from wmllm.eval.benchmarks import distributed
    from wmllm.eval.benchmarks.types import BenchmarkRunPlan, ExecutionOptions

    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path / "results"))
    req = RunRequest("erqa", "official", model="mock")
    plan = BenchmarkRunPlan(req, "vqa", "v1", ("q1",), 1, False, (), "upstream", "frozen")
    before = paths.set_download_dir(tmp_path / "initial")
    supervisor = distributed._Supervisor(plan, ExecutionOptions(resume=False))
    paths.set_download_dir(tmp_path / "updated")
    workers = []
    monkeypatch.setattr(
        supervisor, "_execute", lambda *a: workers.append(availability.worker_environment())
    )
    monkeypatch.setattr(supervisor, "_beat", lambda: None)
    monkeypatch.setattr(supervisor, "_check", lambda: None)
    supervisor._work()
    assert len(workers) == 1
    assert paths.path_environment(before).items() <= workers[0].items()
    assert paths.current_paths() != before
