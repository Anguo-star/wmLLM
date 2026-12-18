import json
from hashlib import sha256

import pytest

from examples.real2sim.console import retail
from scripts.env import setup_inspatio_env as setup


def test_optional_layouts_are_verified_and_dev_only(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    assert retail.extra_tasks() == []
    cfg = retail.scene_config(retail.EXTRA_SCENE)
    root = retail.task_dir(cfg)
    assets = root / "assets"
    assets.mkdir(parents=True)
    (root.parent / "public.sha256").touch()
    (assets / "public_objects.zip").touch()
    (assets / "workcell.xml").touch()
    (root / "backend.py").touch()
    cases = [
        {
            "case_id": f"obj_{i:06d}-{side}",
            "side": side,
            "regime": f"public_{side}",
            "item_xy_m": [x, -0.13125],
        }
        for i in (2, 9, 17)
        for side, x in (("left", -0.25375), ("right", 0.25375))
    ]
    raw = json.dumps({"cases": cases}).encode()
    contract = f"evaluation:\n  dev_case_sha256: {sha256(raw).hexdigest()}\n".encode()
    (assets / "cases_public_dev.json").write_bytes(raw)
    (root / "task_contract.yaml").write_bytes(contract)
    cfg.update(
        contract_sha256=sha256(contract).hexdigest(),
        backend_sha256=sha256(b"").hexdigest(),
    )
    monkeypatch.setattr(retail, "scene_config", lambda _: cfg)

    retail.install()
    tasks = retail.extra_tasks()
    assert [t.task_id for t in tasks] == [c["case_id"] for c in cases]
    assert [t.seed for t in tasks] == list(range(42127, 42133))
    assert all(t.init_kwargs["scene_ref"] == "piper_extra@v1" for t in tasks)
    assert all(
        t.init_kwargs["split"] == "dev" and t.init_kwargs["views"] == [] for t in tasks
    )
    (key,) = {t.init_kwargs["batch"] for t in tasks}
    path = retail.batch_path(key)
    batch = json.loads(path.read_bytes())
    assert batch["step_ms"] == 1 and all(
        c["contact_time_ms"] == 2.5 for c in batch["cases"]
    )
    assert [c["item_xy_m"][0] for c in batch["cases"]] == [-0.26575, 0.26575] * 3
    assert (assets / "cases_public_dev.json").read_bytes() == raw
    path.write_bytes(b"{}")
    with pytest.warns(UserWarning, match="batch"):
        assert retail.extra_tasks() == []
    (root / "backend.py").write_bytes(b"unverified")
    with pytest.warns(UserWarning, match="backend"):
        assert retail.extra_tasks() == []


def test_extra_verification_is_relative_to_its_own_package(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ASSETS", tmp_path)
    (tmp_path / "extra").mkdir()
    (tmp_path / "foo").write_bytes(b"base")
    (tmp_path / "extra/foo").write_bytes(b"extra")
    manifest = tmp_path / "extra/public.sha256"
    manifest.write_text(f"{sha256(b'extra').hexdigest()}  foo\n")
    setup.verify_manifest(manifest)
    (tmp_path / "extra/foo").write_bytes(b"base")
    with pytest.raises(SystemExit, match="checksum"):
        setup.verify_manifest(manifest)
