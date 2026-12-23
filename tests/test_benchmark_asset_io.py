import hashlib
import io
import stat
import tarfile
import threading
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from wmllm.eval.benchmarks import asset_io as aio
from wmllm.eval.benchmarks.types import BenchmarkError

DATA = b"bytes from local hub"
SHA = hashlib.sha256(DATA).hexdigest()


@pytest.fixture
def hub(monkeypatch):
    calls = []
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    monkeypatch.setattr(aio.time, "sleep", lambda _: None)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.path, self.headers))
            data = DATA
            span = self.headers.get("Range")
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_port}/file")
                self.end_headers()
                return
            if self.path == "/forbidden":
                self.send_error(403, "secret-token")
                return
            if self.path == "/retry" and len(calls) == 1:
                self.send_error(429)
                return
            if self.path == "/bad":
                data = b"?" * len(DATA)
            if self.path == "/short":
                data = DATA[:5]
            if span and self.path != "/restart":
                start = int(span.split("=")[1][:-1])
                if self.path == "/416" or start >= len(DATA):
                    self.send_error(416)
                    return
                self.send_response(206)
                data = data[start:]
                total = len(DATA) + int(self.path == "/total")
                start += int(self.path == "/offset")
                self.send_header("Content-Range", f"bytes {start}-{len(DATA) - 1}/{total}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("HF_ENDPOINT", origin)
        try:
            yield origin, calls
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    "route,offset,count",
    [
        ("file", 0, 1),
        ("file", 3, 1),
        ("restart", 3, 1),
        ("416", len(DATA), 1),
        ("416", 3, 2),
        ("retry", 0, 2),
    ],
)
def test_download(tmp_path, hub, route, offset, count):
    origin, calls = hub
    dest = tmp_path / "file"
    if offset:
        (tmp_path / "file.part").write_bytes(DATA[:offset])
    for _ in range(2):
        assert (
            aio.download_file(origin + "/" + route, dest, sha256=SHA, expected_bytes=len(DATA))
            == "verified"
        )
    assert dest.read_bytes() == DATA and len(calls) == count
    assert calls[0][1]["Accept-Encoding"] == "identity"
    if offset:
        assert calls[0][1]["Range"] == f"bytes={offset}-"
    assert not dest.with_suffix(".part").exists()


@pytest.mark.parametrize("route", ["bad", "short", "offset", "total", "forbidden"])
def test_reject(tmp_path, hub, route):
    origin, _ = hub
    dest = tmp_path / "file"
    dest.write_bytes(b"old version")
    if route in ("offset", "total"):
        dest.with_suffix(".part").write_bytes(DATA[:3])
    with pytest.raises(ValueError) as exc:
        aio.download_file(origin + "/" + route, dest, sha256=SHA, expected_bytes=len(DATA))
    assert dest.read_bytes() == b"old version" and "secret-token" not in str(exc.value)
    if route == "forbidden":
        assert "403" in str(exc.value)


def test_redirect(tmp_path, hub):
    origin, calls = hub
    assert aio.hf_url("foo/bar", "rev", "a b") == origin + "/datasets/foo/bar/resolve/rev/a%20b"
    aio.download_file(origin + "/redirect", tmp_path / "file", sha256=SHA)
    assert calls[0][1]["Authorization"] == "Bearer secret-token"
    assert "Authorization" not in calls[1][1]


def test_downgrade(tmp_path):
    with pytest.raises(ValueError):
        aio.download_file("http://example.org/foo", tmp_path / "never", sha256=SHA)
    request = urllib.request.Request("https://example.org/file")
    with pytest.raises(ValueError, match="downgrade"):
        aio.SafeRedirect().redirect_request(request, None, 302, "", {}, "http://127.0.0.1/x")
    assert not list(tmp_path.iterdir())


def test_lock(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(DATA)
    with aio.asset_lock(path):
        with pytest.raises(BenchmarkError) as exc:
            aio.download_file("http://localhost/file", path, sha256=SHA)
        assert exc.value.code == "RESOURCE_BUSY"


@pytest.mark.parametrize("name", [
    "CON", "NUL.txt", "Com1", "lpt³.jpg", "AUX", "prn.dat", "com²", "LPT9",
    "x*", "a?b", "x|y", "x<y", "x>y", 'x"y', "x:stream", "x.", "x ", "x\x80",
])
def test_windows_archive_names(name):
    with pytest.raises(BenchmarkError, match="Unsafe relative"):
        aio.relative_parts(f"pack/{name}/file")


def test_asset_reparse_ancestor(tmp_path, monkeypatch):
    folder = tmp_path / "folder"
    folder.mkdir()
    lstat = Path.lstat

    def inspect(path):
        if path == folder:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=1)
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", inspect)
    with pytest.raises(BenchmarkError, match="reparse"):
        aio.safe_path(folder / "new/asset")


def archive(root, kind, files, mode=None):
    path = root / ("sample." + kind)
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as z:
            for name in files:
                entry = zipfile.ZipInfo(name)
                if mode:
                    entry.external_attr = mode << 16
                z.writestr(entry, DATA)
    else:
        with tarfile.open(path, "w:gz") as tar:
            for name in files:
                entry = tarfile.TarInfo(name)
                if mode:
                    entry.type = mode
                    entry.linkname = "../target"
                else:
                    entry.size = len(DATA)
                tar.addfile(entry, io.BytesIO(DATA))
    return path


@pytest.mark.parametrize("kind", ["zip", "tar"])
@pytest.mark.parametrize("fallback", [False, True])
def test_extract(monkeypatch, tmp_path, kind, fallback):
    src = archive(tmp_path, kind, ["pack/sub/item"])
    if fallback:

        def deny(*args):
            raise PermissionError

        monkeypatch.setattr(Path, "rename", deny)
    dest = tmp_path / "v1"
    aio.extract_archive(src, dest, kind, strip_prefix="pack")
    assert (dest / "sub/item").read_bytes() == DATA
    assert (tmp_path / ".wm-assets/v1.json").is_file()
    assert [p.name for p in dest.iterdir()] == ["sub"]


@pytest.mark.parametrize("kind", ["zip", "tar"])
@pytest.mark.parametrize(
    "name", ["../bad", "/root", "C:/x", "a\\..\\bad", "//server/x", "a/../b", "item/x", "item"]
)
def test_escapes(tmp_path, kind, name):
    if name == "item" and kind == "zip":
        with pytest.warns(UserWarning):
            src = archive(tmp_path, kind, ["item", name])
    else:
        src = archive(tmp_path, kind, ["item", name])
    with pytest.raises(ValueError):
        aio.extract_archive(src, tmp_path / "dest", kind)
    assert not (tmp_path / "dest").exists()


@pytest.mark.parametrize(
    "kind,mode",
    [
        ("zip", stat.S_IFLNK),
        ("zip", stat.S_IFIFO),
        ("tar", tarfile.SYMTYPE),
        ("tar", tarfile.LNKTYPE),
        ("tar", tarfile.FIFOTYPE),
        ("tar", tarfile.CHRTYPE),
    ],
)
def test_links(tmp_path, kind, mode):
    src = archive(tmp_path, kind, ["file"], mode)
    with pytest.raises(ValueError):
        aio.extract_archive(src, tmp_path / "dest", kind)


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_limits(tmp_path, kind):
    src = archive(tmp_path, kind, ["a", "b"])
    for kwargs in ({"max_bytes": 1}, {"max_entries": 1}, {"strip_prefix": "other"}):
        with pytest.raises(ValueError):
            aio.extract_archive(src, tmp_path / "dest", kind, **kwargs)
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        aio.extract_archive(src, link / "dest", kind)
    assert not (tmp_path / ".wm-assets/dest.json").exists()


def test_in_memory_http(monkeypatch, tmp_path):
    """Also exercise urllib's redirect handler when the sandbox cannot bind sockets."""
    from email.message import Message
    from urllib.error import HTTPError
    from urllib.response import addinfourl

    calls = []
    monkeypatch.setenv("HF_TOKEN", "token-string")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(aio.time, "sleep", lambda _: None)

    def respond(_, request):
        calls.append(request)
        headers = Message()
        code, body = 200, DATA
        if request.selector == "/start":
            code, body = 302, b""
            headers["Location"] = "http://localhost/end"
        elif request.selector == "/end":
            code, body = 206, DATA[3:]
            headers["Content-Range"] = f"bytes 3-{len(DATA) - 1}/{len(DATA)}"
        elif request.selector == "/bad":
            body = b"x" * len(DATA)
        elif request.selector == "/retry" and request.has_header("Range"):
            raise HTTPError(request.full_url, 416, "range", headers, None)
        elif request.selector == "/auth":
            raise HTTPError(request.full_url, 401, "token-string", headers, None)
        elif request.selector == "/throttle" and len(calls) == 1:
            raise HTTPError(request.full_url, 503, "busy", headers, None)
        headers["Content-Length"] = str(len(body))
        reply = addinfourl(io.BytesIO(body), headers, request.full_url, code)
        reply.msg = "local"
        return reply

    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", respond)
    dest = tmp_path / "file"
    part = tmp_path / "file.part"

    def download(route):
        return aio.download_file(
            "http://127.0.0.1/" + route, dest, sha256=SHA, expected_bytes=len(DATA)
        )

    part.write_bytes(DATA[:3])
    assert download("start") == "verified"
    assert calls[0].get_header("Authorization") == "Bearer token-string"
    assert not calls[1].has_header("Authorization") and calls[1].get_header("Range") == "bytes=3-"
    assert download("bad") == "verified" and len(calls) == 2
    for route, offset, total in (
        ("retry", 3, 2),
        ("retry", len(DATA), 1),
        ("restart", 3, 1),
        ("throttle", 0, 2),
    ):
        calls.clear()
        dest.unlink()
        part.write_bytes(DATA[:offset])
        assert download(route) == "verified"
        assert len(calls) == total and dest.read_bytes() == DATA
    dest.write_bytes(b"previous")
    with pytest.raises(ValueError, match="SHA256"):
        download("bad")
    with pytest.raises(ValueError, match="401") as exc:
        download("auth")
    assert "token-string" not in str(exc.value)
    assert dest.read_bytes() == b"previous"


@pytest.mark.parametrize(
    "value", ["bytes 3-7/9", "bytes 4-8/10", "bytes 4-8/*", "bytes 4-8/8", "bogus"]
)
def test_range_headers(tmp_path, value):
    from types import SimpleNamespace

    part = tmp_path / "sample.part"
    part.write_bytes(DATA[:4])
    response = SimpleNamespace(status=206, headers={"Content-Range": value, "Content-Length": "5"})
    with pytest.raises(ValueError, match="Content-Range"):
        aio._transfer(response, part, 4, 9)
    assert part.read_bytes() == DATA[:4]


def test_interrupted_fallback(tmp_path, monkeypatch):
    src = archive(tmp_path, "zip", ["a/b"])

    def deny(*args):
        raise PermissionError

    def interrupt(*args, **kwargs):
        raise OSError("incomplete")

    monkeypatch.setattr(Path, "rename", deny)
    monkeypatch.setattr(aio.shutil, "copytree", interrupt)
    with pytest.raises(OSError, match="incomplete"):
        aio.extract_archive(src, tmp_path / "v1", "zip")
    assert not (tmp_path / "v1").exists() and not (tmp_path / ".wm-assets/v1.json").exists()
