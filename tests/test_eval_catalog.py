"""Catalog semantics, release evidence and standalone command-line usage."""

import itertools
import json
import os
import subprocess
import sys

import pytest
import yaml

from wmllm.eval import __main__
from wmllm.eval.catalog import DEFAULT, CatalogError, EvalCatalog, read_yaml

ID = "drawer_normal_001"
SOURCE = DEFAULT / "verifying" / f"{ID}.yaml"


@pytest.fixture
def spec():
    return read_yaml(SOURCE)


def test_first_item(spec):
    assert spec["scene"] == "bimanual_code/hold_and_pull"
    assert spec["condition"] == "normal" and spec["pair_group"] == "drawer_001"
    assert spec["start"] == {"type": "reset", "seed": 51001}
    assert spec["execution"]["end_policy"] == "explicit_stop"
    assert spec["execution"]["max_rounds"] == 12
    assert spec["judge"]["ref"] == "drawer_terminal@v1"
    assert spec["verification"]["checks"] == "hold_and_pull@v1"
    assert spec["observation"]["views"] == [
        "cam_high",
        "cam_low",
        "cam_left_wrist",
        "cam_right_wrist",
    ]


def test_full_lifecycle_and_audit(tmp_path, spec):
    reports = {}
    service = EvalCatalog(tmp_path, report_lookup=reports.get, actor="reviewer")
    before = service.snapshot()["revision"]
    result = service.add(spec, item_id=ID, expected_revision=before)
    assert result["revision"] != before
    item = result["item"]
    assert item == service.show(ID)
    assert item["allowed_moves"] == ["disabled"]
    reports[ID] = {
        "passed": True,
        "item_id": ID,
        "verification_fingerprint": item["verification_fingerprint"],
    }
    assert service.list(state="verifying")[0]["allowed_moves"] == [
        "released",
        "disabled",
    ]
    states = [
        "verifying",
        "released",
        "verifying",
        "disabled",
        "verifying",
        "released",
        "disabled",
    ]
    for source, target in itertools.pairwise(states):
        previous = result["revision"]
        result = service.move(
            ID,
            source=source,
            target=target,
            expected_revision=previous,
            reason="复核\n通过",
        )
        assert result["revision"] != previous
        assert result["item"]["item_digest"] == item["item_digest"]
        assert (
            result["item"]["verification_fingerprint"]
            == item["verification_fingerprint"]
        )
        assert service.validate()["total"] == 1
        assert not (tmp_path / source / SOURCE.name).exists()
        assert (tmp_path / target / SOURCE.name).is_file()
    entries = [json.loads(line) for line in service.audit_path.read_text().splitlines()]
    assert [e["to"] for e in entries] == states
    assert entries[0]["from"] == "unlisted"
    assert entries[-1] == {
        "time": entries[-1]["time"],
        "actor": "reviewer",
        "item_id": ID,
        "from": "released",
        "to": "disabled",
        "revision": result["revision"],
        "reason": "复核\n通过",
        "item_digest": item["item_digest"],
    }
    for source, target in [
        ("disabled", "released"),
        ("verifying", "verifying"),
        ("released", "released"),
    ]:
        with pytest.raises(CatalogError) as err:
            service.move(ID, source=source, target=target)
        assert err.value.code == "INVALID_TRANSITION"


def test_missing_invalid_and_stale_reports(tmp_path, spec):
    reports = {}
    service = EvalCatalog(tmp_path, report_lookup=reports.get)
    item = service.add(spec, item_id=ID)["item"]
    fingerprint = item["verification_fingerprint"]
    for report in (
        None,
        True,
        {"verification_fingerprint": fingerprint, "passed": 1},
        {"item_id": "other", "verification_fingerprint": fingerprint, "passed": True},
    ):
        reports[ID] = report
        with pytest.raises(CatalogError) as err:
            service.move(ID, source="verifying", target="released", dry_run=True)
        assert err.value.code == "VERIFICATION_REQUIRED"
    reports[ID] = {"verification_fingerprint": fingerprint, "passed": True}
    path = tmp_path / "verifying" / SOURCE.name
    spec["start"]["seed"] += 1
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(CatalogError) as err:
        service.move(ID, source="verifying", target="released")
    assert err.value.code == "VERIFICATION_STALE"
    path.rename(tmp_path / "released" / path.name)
    assert service.show(ID)["verification"] == "stale"
    with pytest.raises(CatalogError) as err:
        service.validate()
    assert err.value.code == "VERIFICATION_STALE"
    service.move(ID, source="released", target="verifying")


@pytest.mark.parametrize(
    "location,value",
    [
        ("version", True),
        ("state", "released"),
        ("scene", "../bad"),
        ("condition", "all"),
        ("start.seed", True),
        ("start.seed", -1),
        ("start.seed", 2**32),
        ("start.seed", float("inf")),
        ("start.action", 1),
        ("instruction", ""),
        ("observation.views", ["foo", "foo"]),
        ("observation.views", ["../path"]),
        ("observation.history", float("nan")),
        ("execution.max_rounds", False),
        ("execution.max_waypoints_per_round", 9),
        ("execution.end_policy", "timeout"),
        ("judge.ref", "bad"),
        ("verification.passed", True),
        ("capability", [float("-inf")]),
    ],
)
def test_strict_schema(tmp_path, spec, location, value):
    parent, _, name = location.rpartition(".")
    (spec[parent] if parent else spec)[name] = value
    service = EvalCatalog(tmp_path)
    with pytest.raises(CatalogError):
        service.add(spec, item_id=ID)
    assert not service.list() and not service.audit_path.exists()


@pytest.mark.parametrize(
    "item_id",
    ["", ".hidden", "../x", "bad/dir", r"..\x", "bad.yaml", "nul", "x.", "a\n", None],
)
def test_ids_are_not_paths(tmp_path, spec, item_id):
    with pytest.raises(CatalogError) as err:
        EvalCatalog(tmp_path).add(spec, item_id=item_id)
    assert err.value.code == "INVALID_ITEM_ID"


def test_ambiguous_paths_and_duplicate_keys(tmp_path):
    service = EvalCatalog(tmp_path)
    service.validate()
    root = tmp_path / "verifying"
    (root / ".gitkeep").touch()
    (root / "ignored.yml").write_text("bad")
    assert not service.list()
    path = root / "item.yaml"
    path.write_text(SOURCE.read_text().replace("seed: 51001", "seed: 51001, seed: 1"))
    with pytest.raises(CatalogError, match="Duplicate YAML"):
        service.validate()
    path.write_bytes(SOURCE.read_bytes())
    other = tmp_path / "released" / path.name
    other.write_bytes(path.read_bytes())
    with pytest.raises(CatalogError) as err:
        service.validate()
    assert err.value.code == "DUPLICATE_ID"
    other.rename(root / ".hidden.yaml")
    with pytest.raises(CatalogError):
        service.list()
    with pytest.raises(CatalogError):
        EvalCatalog(tmp_path / ".." / "elsewhere")


@pytest.mark.parametrize("name", ["verifying", "verifying/item.yaml", ".catalog.lock"])
def test_reject_links(tmp_path, name):
    link = tmp_path / name
    link.parent.mkdir(exist_ok=True)
    try:
        link.symlink_to(
            SOURCE.parent if name == "verifying" else SOURCE,
            target_is_directory=name == "verifying",
        )
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(CatalogError) as err:
        EvalCatalog(tmp_path).validate()
    assert err.value.code == "INVALID_PATH"


def test_cli_dry_runs_and_instance_isolation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WM_EVAL_CATALOG", str(tmp_path / "env"))
    root = tmp_path / "explicit"

    def cli(*args, rc=0):
        assert __main__.main(["catalog", *args, "--catalog", str(root), "--json"]) == rc
        return json.loads(capsys.readouterr().out)

    before = cli("list")["revision"]
    add = (
        "add",
        "--id",
        ID,
        "--scene",
        "bimanual_code/hold_and_pull",
        "--seed",
        "52002",
    )
    assert cli(*add, "--dry-run")["dry_run"]
    assert cli("validate")["total"] == 0
    after = cli(*add, "--if-revision", before)["revision"]
    assert cli("show", ID)["spec"]["start"]["seed"] == 52002
    move = ("move", ID, "--from", "verifying", "--to", "disabled")
    assert cli(*move, "--if-revision", before, rc=1)["code"] == "REVISION_CONFLICT"
    assert cli(*move, "--dry-run")["revision"] == after
    assert cli(*move, "--if-revision", after)["item"]["state"] == "disabled"
    assert not cli("list", "--state", "verifying")["items"]
    assert cli("add", "--file", str(SOURCE), "--id", "from_file")["ok"]
    assert not EvalCatalog().list()
    assert EvalCatalog().root == tmp_path / "env"
    assert EvalCatalog(root).lock_path.parent == root
    assert EvalCatalog(root).audit_path.parent == root


def test_import_boundary_even_with_no_assets(tmp_path):
    code = """
import sys
from wmllm.eval import catalog
assert not any(m.startswith('wmllm.env') for m in sys.modules)
assert catalog.main(['validate','--json']) == 0
assert catalog.main(['list','--coverage','--json']) == 0
for name in sys.modules:
    assert not name.startswith(('torch','wmllm.reward','mujoco')), name
    assert not (name.startswith('wmllm.env.') and name.endswith('.worker')), name
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "WM_RUNTIME": str(tmp_path),
            "WM_EVAL_CATALOG": str(tmp_path / "catalog"),
        },
    )


def test_audit_warning_does_not_invite_retry(tmp_path, spec, monkeypatch):
    service = EvalCatalog(tmp_path)
    service.add(spec, item_id=ID)

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(service, "_audit", fail)
    result = service.move(ID, source="verifying", target="disabled")
    assert result["ok"] and result["code"] == "AUDIT_FAILED"
    assert "移动成功但审计写入失败" in result["warning"]
    assert service.show(ID)["state"] == "disabled"
    assert service.snapshot()["revision"] == result["revision"]
