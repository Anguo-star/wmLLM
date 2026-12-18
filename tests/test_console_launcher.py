import hashlib
import threading

import pytest

import console
from examples.real2sim.console import lab, server
from scripts.env import setup_inspatio_env as setup


def test_management_preserves_busy_and_hands_off_finished(tmp_path):
    session = server.Session(None)
    catalog = {"models": {}, "views": {}, "scenes": {}}
    path = tmp_path / "session.json"
    with server.create_server(0, catalog, session, None, None, handoff=path) as backend:
        thread = threading.Thread(target=backend.serve_forever, args=(0.01,))
        thread.start()
        port = backend.server_port
        try:
            assert console.manage(port, "start")
            stale = {"workspace": str(lab.HERE), "action": "stop", "console_id": "old"}
            assert "error" in lab.request(port, "/_sync", stale)
            session.state = "paused"
            with pytest.raises(RuntimeError, match="保留"):
                console.manage(port, "restart")
            assert not backend.restarting
            session.state, session.id = "finished", 4
            stale["console_id"] = catalog["console_id"]
            assert lab.request(port, "/_sync", stale)["state"] == "stopping"
        finally:
            backend.shutdown()
            thread.join(timeout=2)
    assert backend.exit_for_launcher
    restored = server.Session(None)
    restored.restore(path)
    assert restored.id == 4 and restored.state == "finished"


def test_legacy_server_not_stopped(monkeypatch):
    monkeypatch.setattr(lab, "config", lambda port: {"console_id": "legacy"})
    with pytest.raises(RuntimeError, match="旧版"):
        console.manage(8768, "stop")


def test_windows_cases_must_match_pinned_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    cases = tmp_path / "assets/cases_public_dev.json"
    cases.parent.mkdir()
    cases.write_bytes(b"[]\r\n")
    contract = tmp_path / "task_contract.yaml"
    contract.write_bytes(f"dev_case_sha256: {setup.digest(cases)}\r\n".encode())
    config = tmp_path / "configs/real2sim/scenes/inspatio/piper_retail.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("contract_sha256: invalid")
    with pytest.raises(ValueError, match="does not match"):
        setup.normalize_cases(tmp_path)
    assert cases.read_bytes() == b"[]\r\n"
    expected = "dev_case_sha256: " + hashlib.sha256(b"[]\n").hexdigest() + "\n"
    config.write_text("contract_sha256: " + hashlib.sha256(expected.encode()).hexdigest())
    setup.normalize_cases(tmp_path)
    assert contract.read_bytes() == expected.encode()
    assert cases.read_bytes() == b"[]\n"
