"""Real competing processes, plus fault injection between link and unlink."""

import json
import multiprocessing
import os
from pathlib import Path

import pytest

from wmllm.eval import catalog
from wmllm.eval.catalog import DEFAULT, CatalogError, EvalCatalog, read_yaml

SPEC = DEFAULT / "verifying/drawer_normal_001.yaml"


def _move(root, revision, gate, results):
    service = EvalCatalog(root)
    gate.wait(20)
    try:
        service.move(
            "drawer", source="verifying", target="disabled", expected_revision=revision
        )
        results.put("ok")
    except CatalogError as exc:
        results.put(exc.code)


def test_same_revision_single_commit(tmp_path):
    service = EvalCatalog(tmp_path)
    rev = service.add(read_yaml(SPEC), item_id="drawer")["revision"]
    context = multiprocessing.get_context("spawn")
    gate, results = context.Barrier(2), context.Queue()
    jobs = [
        context.Process(target=_move, args=(tmp_path, rev, gate, results))
        for _ in range(2)
    ]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join(30)
        assert job.exitcode == 0
    assert sorted(results.get(timeout=5) for _ in jobs) == ["REVISION_CONFLICT", "ok"]
    assert service.show("drawer")["state"] == "disabled"
    assert [
        json.loads(s)["to"] for s in service.audit_path.read_text().splitlines()
    ] == ["verifying", "disabled"]


def test_cannot_clobber_existing_destination(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.write_text("source")
    dst.write_text("preserve")
    with pytest.raises(CatalogError) as err:
        catalog._move_file(src, dst)
    assert err.value.code == "DESTINATION_EXISTS"
    assert dst.read_text() == "preserve" and src.read_text() == "source"


@pytest.mark.skipif(os.name == "nt", reason="POSIX two-step move")
def test_rollback_on_unlink_failure(tmp_path, monkeypatch):
    service = EvalCatalog(tmp_path)
    service.add(read_yaml(SPEC), item_id="drawer")
    src = tmp_path / "verifying/drawer.yaml"
    unlink = os.unlink

    def fail_source(path, *args, **kwargs):
        if Path(path) == src:
            raise PermissionError("cannot unlink")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", fail_source)
    with pytest.raises(CatalogError, match="cannot unlink"):
        service.move("drawer", source="verifying", target="disabled")
    assert src.is_file() and not (tmp_path / "disabled/drawer.yaml").exists()
    assert len(service.audit_path.read_text().splitlines()) == 1


def test_windows_uses_rename_and_locks_same_byte(tmp_path, monkeypatch):
    # Exercise the adapter on non-Windows CI without replacing the process-wide os.name.
    import sys
    from types import SimpleNamespace

    calls = []

    def locking(fd, mode, size):
        calls.append((mode, size, os.lseek(fd, 0, os.SEEK_CUR)))

    monkeypatch.setitem(
        sys.modules, "msvcrt", SimpleNamespace(LK_LOCK=1, LK_UNLCK=2, locking=locking)
    )
    monkeypatch.setattr(
        catalog,
        "os",
        SimpleNamespace(name="nt", rename=lambda a, b: calls.append((a, b))),
    )
    with catalog._lock(tmp_path / "catalog.lock"):
        catalog._move_file("src", "dst")
    assert calls == [(1, 1, 0), ("src", "dst"), (2, 1, 0)]


@pytest.mark.skipif(os.name == "nt", reason="POSIX two-step move")
def test_double_unlink_failure_leaves_detectable_duplicate(tmp_path, monkeypatch):
    service = EvalCatalog(tmp_path)
    service.add(read_yaml(SPEC), item_id="drawer")

    def fail(path):
        raise PermissionError("busy")

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", fail)
        with pytest.raises(CatalogError) as err:
            service.move("drawer", source="verifying", target="disabled")
        assert err.value.code == "ROLLBACK_FAILED"
    with pytest.raises(CatalogError) as err:
        service.validate()
    assert err.value.code == "DUPLICATE_ID"
