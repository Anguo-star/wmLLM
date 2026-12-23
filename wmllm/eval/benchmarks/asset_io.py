"""Verified downloads and staged archive publication. No external dependencies."""

import errno
import http.client
import os
import re
import shutil
import stat
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import quote, urlsplit

from wmllm.paths import is_reparse_or_link, valid_windows_component

from . import execution, results
from .availability import digest
from .types import require

CHUNK = 1024 * 1024


def _safe_url(url):
    parts = urlsplit(url)
    local = re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]+)?", parts.netloc.lower())
    require(
        parts.hostname
        and parts.username is None
        and not any(c.isspace() or ord(c) < 32 for c in url)
        and (parts.scheme == "https" or (local and parts.scheme == "http")),
        "Expected HTTPS or loopback HTTP",
    )
    return url


def hf_url(repo_id, revision, file):
    base = (os.getenv("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    require(not urlsplit(base).query and not urlsplit(base).fragment, "Invalid HF_ENDPOINT")
    return _safe_url(f"{base}/datasets/{quote(repo_id)}/resolve/{quote(revision)}/{quote(file)}")


def hf_archive_url(url):
    """Apply the selected mirror to the existing LIBERO source pin."""
    repo, remote = url.removeprefix("https://huggingface.co/datasets/").split("/resolve/")
    revision, file = remote.split("/", 1)
    return hf_url(repo, revision, file)


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require(req.type != "https" or urlsplit(newurl).scheme == "https", "HTTPS downgrade")
        return super().redirect_request(req, fp, code, msg, headers, _safe_url(newurl))


def safe_path(path):
    path = Path(path).absolute()
    require(".." not in path.parts, "Parent traversal in asset path")
    for part in (*reversed(path.parents), path):
        try:
            require(not is_reparse_or_link(part), f"Symlink or reparse point in asset path: {part}")
        except FileNotFoundError:
            break
    return path


def asset_lock(dest):
    lock = safe_path(dest.parent / ".wm-assets" / (dest.name + ".lock"))
    lock.parent.mkdir(parents=True, exist_ok=True)
    return execution.file_lock(lock)


def verified(path, sha256, size=None):
    return (
        path.is_file() and (size is None or path.stat().st_size == size) and digest(path) == sha256
    )


def _transfer(response, part, start, expected):
    require(response.headers.get("Content-Encoding", "identity") == "identity", "Encoded download")
    length = response.headers.get("Content-Length")
    if response.status == 206:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        require(match, "Invalid Content-Range")
        first, end, total = map(int, match.groups())
        require(
            first == start
            and first <= end < total
            and expected in (None, total)
            and (length is None or int(length) == end - first + 1),
            "Inconsistent Content-Range",
        )
        expected = total
    else:
        require(response.status == 200, f"Unexpected HTTP {response.status}")
        start = 0
        if length is not None:
            require(expected in (None, int(length)), "Incorrect Content-Length")
            expected = int(length)
    with part.open("ab" if start else "wb") as stream:
        while block := response.read(CHUNK):
            stream.write(block)
            if expected is not None and stream.tell() > expected:
                raise ValueError("Download exceeds declared size")
        if expected is not None and stream.tell() != expected:
            raise http.client.IncompleteRead(b"")


def download_file(url, dest, *, sha256, expected_bytes=None, retries=3, timeout=60):
    """Publish only verified bytes. Keep interrupted transfers resumable across invocations."""
    _safe_url(url)
    dest = safe_path(dest)
    part = safe_path(dest.with_name(dest.name + ".part"))
    with asset_lock(dest):
        if verified(dest, sha256, expected_bytes):
            return "verified"
        if part.exists():
            require(part.is_file() and part.stat().st_nlink == 1, "Unsafe partial download")
        opener = urllib.request.build_opener(SafeRedirect())
        token = os.getenv("HF_TOKEN")
        if token:
            require(token.isascii() and token.isprintable(), "Invalid HF_TOKEN")
        failure = "HTTP 416"
        for attempt in range(retries + 1):
            start = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
            if token:
                req.add_unredirected_header("Authorization", "Bearer " + token)
            if start:
                req.add_header("Range", f"bytes={start}-")
            try:
                with opener.open(req, timeout=timeout) as response:
                    _transfer(response, part, start, expected_bytes)
            except urllib.error.HTTPError as exc:
                exc.close()
                if exc.code == 416 and start:
                    if verified(part, sha256, expected_bytes):
                        break
                    part.unlink()
                    continue
                if exc.code not in (408, 429) and not 500 <= exc.code < 600:
                    raise ValueError(f"HTTP {exc.code} downloading {dest.name}") from None
                failure = f"HTTP {exc.code}"
            except (
                urllib.error.URLError,
                ConnectionError,
                TimeoutError,
                http.client.HTTPException,
            ):
                failure = "Interrupted download"
            else:
                if not verified(part, sha256, expected_bytes):
                    part.unlink()
                    raise ValueError(f"SHA256 or size mismatch: {dest.name}")
                break
            if attempt < retries:
                time.sleep(min(2**attempt, 8))
        else:
            raise ValueError(f"{failure}: {dest.name}")
        os.replace(part, dest)
        return "verified"


def relative_parts(name):
    require(isinstance(name, str) and name, "Unsafe relative asset path")
    parts = name.split("/")
    require(all(map(valid_windows_component, parts)), f"Unsafe relative asset path: {name}")
    return parts


def _members(reader, kind, prefix, max_entries, max_bytes):
    seen, dirs, entries = set(), set(), []
    total = 0
    for index, member in enumerate(reader.infolist() if kind == "zip" else reader):
        require(index < max_entries, "Too many archive entries")
        if kind == "zip":
            name, size, folder = member.orig_filename, member.file_size, member.is_dir()
            mode = stat.S_IFMT(member.external_attr >> 16)
            require(mode in (0, stat.S_IFDIR if folder else stat.S_IFREG), "Unsafe ZIP member")
        else:
            name, size, folder = member.name, member.size, member.isdir()
            require(folder or member.isreg(), "Unsafe TAR member")
        if folder and name in (".", "./"):
            continue
        name = name.removeprefix("./")
        parts = relative_parts(name.removesuffix("/") if folder else name)
        if folder and len(parts) < len(prefix) and parts == prefix[: len(parts)]:
            continue
        require(parts[: len(prefix)] == prefix, "Unexpected archive prefix")
        parts = parts[len(prefix) :]
        require(parts or folder, "Empty archive target")
        total += size
        require(size >= 0 and (max_bytes is None or total <= max_bytes), "Archive size limit")
        key = os.path.normcase("/".join(parts))
        require(key not in seen and (folder or key not in dirs), "Duplicate or conflicting target")
        for i in range(1, len(parts)):
            parent = os.path.normcase("/".join(parts[:i]))
            require(parent not in seen or parent in dirs, "File used as a directory")
            dirs.add(parent)
        if folder:
            dirs.add(key)
        seen.add(key)
        entries.append((member, parts, folder))
    require(any(not folder for _, _, folder in entries), "No files in archive")
    return entries


def _publish(stage, dest):
    try:
        stage.rename(dest)
    except OSError as exc:
        if not isinstance(exc, PermissionError) and exc.errno not in (errno.EXDEV, errno.ENOTSUP):
            raise
        # SFSTurbo can deny directory rename. Never remove a pre-existing tree.
        dest.mkdir()
        try:
            shutil.copytree(stage, dest, dirs_exist_ok=True)
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise


def extract_archive(
    archive,
    dest,
    kind,
    *,
    strip_prefix=None,
    max_entries=1_000_000,
    max_bytes=None,
    asset_id=None,
    sha256=None,
    prepare=None,
):
    """Validate the entire inventory before writing. Mark success outside the payload."""
    require(kind in ("zip", "tar"), "Unknown archive kind")
    prefix = relative_parts(strip_prefix.rstrip("/")) if strip_prefix is not None else []
    dest = safe_path(dest)
    archive = Path(archive)
    key = asset_id or dest.name
    require(len(relative_parts(key)) == 1, "Invalid asset ID")
    marker = safe_path(dest.parent / ".wm-assets" / (key + ".json"))
    with asset_lock(dest):
        require(not dest.exists(), f"Refusing to replace existing tree: {dest}")
        checksum = sha256 or digest(archive)
        marker.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "payload"
            stage.mkdir()
            with zipfile.ZipFile(archive) if kind == "zip" else tarfile.open(archive) as reader:
                entries = _members(reader, kind, prefix, max_entries, max_bytes)
                directories = {stage}
                for member, parts, folder in entries:
                    target = stage.joinpath(*parts)
                    directory = target if folder else target.parent
                    if directory not in directories:
                        directory.mkdir(parents=True, exist_ok=True)
                        directories.add(directory)
                    if folder:
                        continue
                    source = reader.open(member) if kind == "zip" else reader.extractfile(member)
                    with source, target.open("xb") as output:
                        shutil.copyfileobj(source, output, CHUNK)
            if prepare:
                prepare(stage)
            _publish(stage, dest)
        results.atomic(marker, {"sha256": checksum, "entries": len(entries), "dest": dest.name})
    return "verified"
