import json
import threading
from urllib.parse import urlencode

import pytest
from PIL import Image

from apps.console import lab, server
from apps.console.production import Production


@pytest.fixture
def backend(tmp_path):
    folder = tmp_path / "demo/source"
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(folder / "frame.png")
    (folder / "online.jsonl").write_text(
        json.dumps(
            {
                "episode_id": "ep",
                "turn": 1,
                "task": "try",
                "before": {"images": {"main": "frame.png"}},
                "after": {"images": {"main": "frame.png"}},
                "feedback": {"error": "failure"},
            }
        )
    )
    (folder / "blind_gate.json").write_text('{"status":"pass"}')
    manifest = {"status": "completed", "steps": [{"id": "source", "status": "completed", "op": "collect"}]}
    (folder.parent / "run.json").write_text(json.dumps(manifest))
    production = Production(tmp_path, {}, {"bank": {"items": []}})
    with server.create_server(
        0, {}, server.Session(lambda *args: None), None, None, production=production
    ) as http:
        thread = threading.Thread(target=http.serve_forever, args=(0.01,))
        thread.start()

        def read(mode, batch="demo", **kwargs):
            return lab.request(
                http.server_port, "/production?" + urlencode(dict(timeline=mode, batch=batch, **kwargs))
            )

        try:
            yield read
        finally:
            http.shutdown()
            thread.join(timeout=5)


def test_notebook_json_endpoints(backend):
    assert "/production" in lab.READ
    assert backend("batches")["batches"] == ["demo"]
    assert backend("episodes")["episodes"][0]["parent_id"] == "ep"
    episode = backend("episode", parent="ep")
    assert episode["blind_gate"]["status"] == "pass"
    turn = backend("turn", parent="ep", branch="ep", turn=1)
    assert turn == episode["turns"][0]
    assert "base64" not in str(turn)
    (frame_id,) = turn["model_visible"]["images_before"]
    frame = backend("frame", frame=frame_id)
    assert frame["frame_id"] == frame_id and frame["mime_type"] == "image/png"
    assert frame["data_url"].startswith("data:image/png;base64,")


def test_reject_unsafe_or_incomplete_steps(backend, tmp_path):
    (tmp_path / "link").symlink_to(tmp_path / "demo", target_is_directory=True)
    for batch in ("..", ".", "../demo", str(tmp_path / "demo"), "link"):
        assert "error" in backend("episodes", batch=batch)
    for path in ("../outside.jpg", "source/../source/frame.png", "source/online.jsonl", "/etc/passwd"):
        assert "error" in backend("frame", frame=path)
    run = tmp_path / "demo/run.json"
    run.write_text('{"steps":[{"id":"source","status":"running"}]}')
    assert "error" in backend("episodes")
    assert "error" in backend("frame", frame="source/frame.png")


def test_inline_assets_no_external_dependencies():
    page = server.load_page().decode()
    assert "轨迹审核" in page
    for name in ("episode_timeline.js", "episode_timeline.css"):
        assert name in server.PICKER
        body = server.PAGE.with_name(name).read_text()
        assert body in page
        assert "https://" not in body and "http://" not in body
    assert "/*__EPISODE_TIMELINE" not in page
