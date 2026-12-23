"""Loopback adapter, Jupyter bridge and offline page without a physics engine."""

import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import pytest

from apps.console import lab, server
from wmllm.eval import catalog_views
from wmllm.eval.catalog import EvalCatalog

SCENE = catalog_views.DRAWER


@pytest.fixture
def console(tmp_path):
    service = EvalCatalog(tmp_path, actor="console")
    config = {
        "models": {"local": "demo"},
        "views": {},
        "efforts": {},
        "scenes": {SCENE: "拉开"},
    }
    runs = []
    session = server.Session(lambda *args: None)

    def control(command, data):
        if command != "run":
            return server.Session.control(session, command, data)
        runs.append((command, data))
        session.selection = data
        session.state = "running"

    session.control = control
    with server.create_server(
        0, config, session, None, None, eval_catalog=service
    ) as backend:
        thread = threading.Thread(target=backend.serve_forever, args=(0.01,))
        thread.start()

        def call(path, body=None, status=200):
            conn = HTTPConnection("127.0.0.1", backend.server_port, timeout=10)
            try:
                if body is None:
                    conn.request("GET", path)
                else:
                    conn.request(
                        "POST",
                        path,
                        json.dumps(body),
                        {"Content-Type": "application/json"},
                    )
                response = conn.getresponse()
                data = json.load(response)
                assert response.status == status, data
                if status != 200:
                    assert data["code"] and data["error"]
                return data
            finally:
                conn.close()

        try:
            yield call, service, backend, runs
        finally:
            backend.shutdown()
            thread.join(timeout=5)


def test_catalog_http_and_revision_conflicts(console):
    call, service, backend, _ = console
    config = call("/config")
    initial = call("/catalog")
    assert config["scenes"] == {SCENE: "拉开"}
    request = {
        "item_id": "my_item",
        "scene": SCENE,
        "seed": 52001,
        "revision": initial["revision"],
    }
    assert (
        call("/catalog/add", {**request, "seed": True}, 400)["code"] == "INVALID_CONFIG"
    )
    assert (
        call("/catalog/add", {**request, "path": "/tmp"}, 400)["code"]
        == "INVALID_CONFIG"
    )
    call("/catalog/add", [], 400)
    call("/catalog/add", {"item_id": "x"}, 400)
    call("/catalog/add", {**request, "dry_run": True})
    assert not service.list()
    added = call("/catalog/add", request)
    assert added["item"] == service.show("my_item")
    assert call("/catalog/add", request, 409)["code"] == "REVISION_CONFLICT"
    move = {
        "item_id": "my_item",
        "from": "verifying",
        "to": "released",
        "revision": added["revision"],
    }
    assert call("/catalog/move", move, 422)["code"] == "VERIFICATION_REQUIRED"
    move["to"] = "disabled"
    call("/catalog/move", {**move, "item_id": "missing"}, 404)
    call("/catalog/move", {**move, "item_id": "../x"}, 400)
    # A CLI write committed after the picker opened must not be lost.
    cli = EvalCatalog(service.root)
    cli.add(service.show("my_item")["spec"], item_id="another")
    assert call("/catalog/move", move, 409)["code"] == "REVISION_CONFLICT"
    move["revision"] = call("/catalog")["revision"]
    result = call("/catalog/move", move)
    assert result["revision"] == cli.snapshot()["revision"]
    assert cli.show("my_item")["state"] == "disabled"
    assert call("/config") == config
    assert (
        lab.request(backend.server_port, "/catalog")["revision"] == result["revision"]
    )
    backend.restarting = True
    call("/catalog/move", move, 503)
    call("/catalog", status=503)


def test_coverage_is_independent(console, monkeypatch):
    call, _, _, _ = console
    data = {
        "tasks": [{"task": "hold_and_pull", "target": 12, "collected": 3}],
        "skipped": 0,
    }
    monkeypatch.setattr(catalog_views, "coverage", lambda root: data)
    assert call("/catalog/coverage") == data

    def fail(root):
        raise OSError("unavailable")

    monkeypatch.setattr(catalog_views, "coverage", fail)
    call("/catalog/coverage", status=503)
    assert call("/catalog")["version"] == 1


def test_controlled_request_never_runs_as_debug(console):
    call, _, _, runs = console
    debug = {"model": "local", "scene": SCENE, "instruction": "拉开"}
    for data in ({}, debug):
        assert (
            call("/run", {**data, "evaluation": {"item_id": "drawer_normal_001"}}, 422)[
                "code"
            ]
            == "EVALUATION_UNAVAILABLE"
        )
    assert not runs
    assert call("/run", debug)["ok"]
    assert runs == [("run", debug)]


def test_inline_notebook_and_offline_page(console):
    _, _, backend, _ = console
    assert {"/catalog", "/catalog/coverage"} <= lab.READ
    assert {"/catalog/add", "/catalog/move"} <= lab.WRITE
    page = lab.request(backend.server_port, "/")
    assert page == server.load_page().decode()
    assert "/*__SCENE_PICKER" not in page
    for name in server.PICKER:
        assert server.PAGE.with_name(name).read_text() in page
    assert 'src="/scene_picker' not in page and 'href="/scene_picker' not in page
    assert 'id="scene"' in page and 'id="bankScene"' in page
    assert "if(!archive)setupScenePickers()" in page
    assert "['platform','按平台']" in page and "['distribution','按数据分布']" in page
    assert "views.push(['benchmark', '评测基准'])" in page
    assert "管理已停用题目 →" not in page
    assert "if (view === 'benchmark') return benchmarks.refreshLocal()" in page
    assert '<script id="record" type="application/json"></script>' in page


def test_revision_only_tracks_sources(monkeypatch):
    paths = []
    original = Path.read_bytes

    def read(path):
        paths.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    server.revision()
    names = {p.name for p in paths}
    assert {
        "scene_profiles.yaml",
        "robotwin_nanoastra_v1.json",
        "libero_plus_v1.json",
        "scene_picker.js",
        "scene_picker.css",
        "catalog.py",
        "catalog_cli.py",
        "catalog_views.py",
        "runner.py",
        "verification.py",
        "judges.py",
    } <= names
    assert not any("configs/eval/catalog/" in p.as_posix() for p in paths)


def test_evaluation_whitelist_and_frozen_selection(console):
    call, service, _, runs = console
    added = call(
        "/catalog/add",
        {
            "scene": SCENE,
            "item_id": "drawer",
            "seed": 51001,
            "revision": call("/catalog")["revision"],
        },
    )
    evaluation = {
        "item_id": "drawer",
        "purpose": "trial",
        "revision": added["revision"],
    }
    body = {"model": "local", "evaluation": evaluation}
    for key in (
        "instruction",
        "scene",
        "seed",
        "views",
        "rounds",
        "marks",
        "calibration",
        "programming",
        "policy",
        "execution",
        "actions",
        "purpose",
        "hint",
    ):
        call("/run", {**body, key: None}, 400)
        call("/run", {**body, "evaluation": {**evaluation, key: None}}, 400)
    call("/run", {**body, "model": "script"}, 400)
    call("/run", {**body, "evaluation": {**evaluation, "purpose": "verify"}}, 400)
    call("/run", {**body, "evaluation": {**evaluation, "purpose": "official"}}, 409)
    call("/run", {**body, "evaluation": {**evaluation, "revision": "old"}}, 409)
    assert not runs
    assert call("/run", body)["ok"]
    command, selection = runs.pop()
    assert command == "run"
    assert selection["purpose"] == "trial"
    assert selection["execution"] == "serial"
    assert selection["seed"] == 51001
    assert (
        selection["evaluation"]["item_digest"] == service.show("drawer")["item_digest"]
    )
    assert selection["instruction"] == service.show("drawer")["spec"]["instruction"]
    for path in ("/hint", "/retry", "/marks"):
        result = call(path, {"id": 0, "hint": "取消锁定"}, 400)
        assert "受控评测" in result["error"]
    for path in ("/pause", "/resume"):
        result = call(path, {"id": 0}, 400)
        assert result["code"] == "INVALID_REQUEST"
        assert "受控评测" in result["error"]
    assert call("/stop", {"id": 0})["ok"]


@pytest.mark.parametrize(
    "selection",
    [
        {"evaluation": {}},
        {"purpose": "trial"},
        {"purpose": "verify"},
        {"purpose": "official"},
    ],
)
@pytest.mark.parametrize("state, command", [("running", "pause"), ("paused", "resume")])
def test_session_rejects_plain_evaluation_pause_resume(selection, state, command):
    session = server.Session(lambda *args: None)
    session.selection = selection
    session.state = state
    version = session.version()
    with pytest.raises(ValueError, match="受控评测"):
        session.control(command, {"id": session.id})
    assert session.state == state
    assert session.version() == version


def test_session_rejects_evaluation_interventions():
    session = server.Session(lambda *args: None)
    session.selection = {"model": "local", "evaluation": {}, "purpose": "official"}
    for state in ("paused", "running", "finished"):
        session.state = state
        for command in ("hint", "retry", "marks", "resume"):
            with pytest.raises(ValueError, match="受控评测"):
                session.control(
                    command, {"id": session.id, "hint": "插入", "marks": {}}
                )
    assert not session.events


def test_verify_job_unlocks_release(console, monkeypatch, tmp_path):
    from wmllm.eval import verification
    from wmllm.eval.runner import write_json

    call, service, _, runs = console
    service.verification_root = tmp_path / "reports"
    added = call(
        "/catalog/add",
        {
            "scene": SCENE,
            "item_id": "drawer",
            "seed": 51001,
            "revision": call("/catalog")["revision"],
        },
    )
    ready = threading.Event()

    def verify(plan, *, catalog, emit, native_root):
        emit("positive")
        folder = (
            catalog.verification_root / plan.item_id / plan.verification_fingerprint
        )
        folder.mkdir(parents=True)
        report = {**plan.to_dict(), "passed": True}
        write_json(folder / "report.json", report)
        ready.set()
        return report

    monkeypatch.setattr(verification, "verify_item", verify)
    request = {"item_id": "drawer", "revision": added["revision"]}
    call("/catalog/verify", {**request, "passed": True}, 400)
    call("/catalog/verification?job=unknown", status=404)
    job = call("/catalog/verify", request)
    assert ready.wait(3)
    for _ in range(50):
        status = call("/catalog/verification?job=" + job["job"])
        if status["status"] != "running":
            break
    assert status["passed"]
    assert "released" in call("/catalog")["items"][0]["allowed_moves"]
    moved = call("/catalog/move", {**request, "from": "verifying", "to": "released"})
    call(
        "/run",
        {
            "model": "local",
            "evaluation": {
                **request,
                "revision": moved["revision"],
                "purpose": "official",
            },
        },
    )
    assert runs[0][1]["purpose"] == "official"
    assert "/catalog/verify" in lab.WRITE and "/catalog/verification" in lab.READ
