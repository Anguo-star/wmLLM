"""Declarative benchmark assets. Only install_assets may write or start processes."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from functools import partial
from pathlib import Path

from wmllm.paths import current_paths, path_environment, use_paths

from . import asset_io as io
from . import collections, registry
from .availability import ROOT, digest
from .types import require

MANIFEST = ROOT / "configs/eval/assets.json"
GROUPS = (*(node.id for node in collections.COLLECTIONS), "open-extensions", "all")
INSTALLERS = ("vqa", "libero", "inspatio", "robotwin", "simpler")
FILE_FIELDS = {"repo_id", "revision", "file", "dest", "bytes", "sha256", "extract", "strip_prefix"}
COMMON = {"kind", "env_ids", "env_id", "benchmark"}


def _files(spec):
    if "files" not in spec:
        yield {k: spec[k] for k in FILE_FIELDS if k in spec}
    else:
        defaults = {k: spec[k] for k in ("repo_id", "revision") if k in spec}
        for item in spec["files"]:
            require(
                type(item) is dict
                and item.keys() <= FILE_FIELDS
                and not item.keys() & defaults.keys(),
                "Invalid file fields",
            )
            yield {**defaults, **item}


def _pin(value, length):
    return (
        isinstance(value, str)
        and len(value) == length
        and len(set(value)) > 1
        and re.fullmatch("[a-f0-9]+", value)
    )


def _dest_parts(value):
    parts = io.relative_parts(value)
    require(
        len(parts) > 1
        and parts[0] in ("vqa", "eval", "assets", "offline")
        and ".wm-assets" not in parts,
        "Invalid destination",
    )
    return parts


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate manifest key")
    return result


def load_manifest(path=None):
    doc = json.loads(Path(path or MANIFEST).read_text(encoding="utf8"), object_pairs_hook=_unique)
    require(
        type(doc) is dict
        and doc.keys() == {"version", "assets"}
        and type(doc["version"]) is int
        and doc["version"] == 1
        and type(doc["assets"]) is dict
        and doc["assets"],
        "Invalid asset manifest",
    )
    destinations = set()
    for name, spec in doc["assets"].items():
        require(re.fullmatch("[a-z0-9][a-z0-9_-]*", name) and type(spec) is dict, "Invalid asset")
        ids = spec.get("env_ids", [])
        require(
            isinstance(ids, list)
            and all(isinstance(k, str) and k in registry.ENV_INDEX for k in ids),
            "Unknown asset environments",
        )
        if "env_id" in spec:
            require(
                isinstance(spec["env_id"], str) and spec["env_id"] in registry.ENV_INDEX,
                "Unknown environment",
            )
        if "benchmark" in spec:
            require(
                isinstance(spec["benchmark"], str) and spec["benchmark"] in registry.INDEX,
                "Unknown benchmark",
            )
        if spec.get("kind") == "installer":
            installer = spec.get("installer")
            require(
                spec.keys() <= COMMON | {"installer", "target"} and installer in INSTALLERS,
                "Unknown installer or field",
            )
            require(
                spec.get("target") in ("original", "plus")
                if installer == "libero"
                else "target" not in spec,
                "Invalid installer target",
            )
            continue
        require(spec.get("kind") == "hf", "Unknown asset kind")
        pending = spec.get("status") == "pending_publish"
        if pending:
            require(spec.keys() <= COMMON | {"status", "dest"}, "Pending asset needs only dest")
        elif "files" in spec:
            require(
                spec.keys() <= COMMON | {"files", "repo_id", "revision"}
                and isinstance(spec["files"], list)
                and spec["files"],
                "Invalid file group",
            )
        else:
            require(spec.keys() <= COMMON | FILE_FIELDS, "Unknown HF asset field")
        for f in _files(spec):
            dest = f.get("dest")
            _dest_parts(dest)
            require(dest not in destinations, "Duplicate destination")
            destinations.add(dest)
            if pending:
                continue
            repo = f.get("repo_id")
            require(
                isinstance(repo, str) and re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo),
                "Invalid repo_id",
            )
            require(
                _pin(f.get("revision"), 40) and _pin(f.get("sha256"), 64),
                "Invalid revision or SHA256",
            )
            io.relative_parts(f.get("file"))
            if "bytes" in f:
                require(type(f["bytes"]) is int and f["bytes"] > 0, "Invalid byte count")
            if "extract" in f:
                require(f["extract"] in ("zip", "tar"), "Invalid archive kind")
            if "strip_prefix" in f:
                require("extract" in f, "strip_prefix requires an archive")
                io.relative_parts(f["strip_prefix"])
    return doc


def vqa_hashes(name):
    files = load_manifest()["assets"]["vqa"]["files"]
    return {
        f["dest"].split("/")[-1]: f["sha256"] for f in files if f["dest"].startswith(f"vqa/{name}/")
    }


def select_assets(*, group=None, assets=()):
    require(group or assets, "Specify --group or --asset")
    available = load_manifest()["assets"]
    require(not (group and assets), "Choose either --group or --asset")
    if assets:
        require(all(name in available for name in assets), "Unknown asset ID")
        return {name: available[name] for name in assets}
    require(group in GROUPS, "Unknown group")
    requests = [
        req
        for key in (GROUPS[:-1] if group == "all" else [group])
        for req in collections.collection_requests(key)
    ]
    benchmarks = {req["benchmark"] for req in requests}
    needed = {
        env
        for req in requests
        for env in registry.protocol(req["benchmark"], req["protocol"]).env_ids
    }
    selected = {}
    covered = set()
    for key, spec in available.items():
        ids = {spec.get("env_id"), *spec.get("env_ids", [])}
        if group == "all" or ids & needed or spec.get("benchmark") in benchmarks:
            selected[key] = spec
            covered.update(ids)
    for key in sorted(needed - covered):
        env = registry.ENV_INDEX[key]
        selected[key] = {
            "kind": "external",
            "status": "manual_required" if "Isaac" in env.engine else "unsupported",
            "guidance": f"{env.name} · {env.engine} · {env.assets_note}，暂无自动安装器。",
        }
    return selected


def destination(dest):
    paths = current_paths()
    if dest == "eval/track_b/v1":
        return paths.track_b_bundle
    prefix, *tail = _dest_parts(dest)
    if prefix == "vqa" and tail[0] == "erqa":
        return paths.erqa_dir.joinpath(*tail[1:])
    base = {
        "vqa": paths.vqa_dir,
        "eval": paths.eval_assets_dir,
        "assets": paths.runtime / "assets",
        "offline": paths.runtime / "offline",
    }
    return base[prefix].joinpath(*tail)


def bind_robotwin_paths(embodiments, asset_root=None):
    """Generate missing configs from upstream templates in a fresh staging tree."""
    folder = io.safe_path(embodiments)
    root = asset_root or folder.parent
    for template in folder.rglob("curobo*_tmp.yml"):
        target = template.with_name(template.name.removesuffix("_tmp.yml") + ".yml")
        if target.exists() or target.is_symlink():
            continue
        text = io.safe_path(template).read_text(encoding="utf8")
        text = text.replace("${ASSETS_PATH}/assets/", str(root) + "/")
        with target.open("x", encoding="utf8") as output:
            output.write(text)


def _file_status(file, verify):
    path = io.safe_path(file["path"])
    if not path.exists():
        return "missing"
    if "extract" not in file:
        if not path.is_file() or file.get("bytes") not in (None, path.stat().st_size):
            return "invalid"
        if not verify:
            return "present"
        return "verified" if digest(path) == file["sha256"] else "invalid"
    if not path.is_dir() or not any(path.iterdir()):
        return "invalid"
    marker = io.safe_path(path.parent / ".wm-assets" / (file["key"] + ".json"))
    if marker.is_file():
        record = json.loads(marker.read_text())
        return (
            "verified"
            if (
                isinstance(record, dict)
                and type(record.get("entries")) is int
                and record["entries"] > 0
                and record.get("sha256") == file["sha256"]
                and record.get("dest") == path.name
            )
            else "invalid"
        )
    if file["dest"].startswith("assets/robotwin/") and (path.parent / ".wm-assets-ready").is_file():
        legacy = path.parent / "uv-assets-manifest.json"
        if legacy.is_file() and not legacy.is_symlink():
            for entry in json.loads(legacy.read_text()):
                if entry["path"] == file["file"] and entry["lfs"]["oid"] == file["sha256"]:
                    return "verified"
    return "invalid" if verify else "present"


def _hf_item(name, spec, verify):
    item = {"id": name, "kind": "hf", "files": []}
    if spec.get("status") == "pending_publish":
        target = destination(spec["dest"])
        item.update(path=str(target), status="pending_publish", guidance="等待发布冻结包。")
        if spec.get("benchmark") == "track-b":
            io.safe_path(target)
            item["guidance"] = "设置 WM_TRACK_B_BUNDLE 指向本地冻结的 v1 包，或等待 HF 发布。"
            if target.exists():
                from .track_b.replay import FrozenBundle

                FrozenBundle(target, version="v1")
                item.update(status="verified", guidance="")
        return item
    for f in _files(spec):
        path = destination(f["dest"])
        f.update(path=str(path), url=io.hf_url(f["repo_id"], f["revision"], f["file"]))
        if "extract" in f:
            f["key"] = name if len(spec.get("files", [])) <= 1 else f"{name}-{path.name}"
            f["archive"] = str(current_paths().runtime / "offline" / name / f["file"])
        f["status"] = _file_status(f, verify)
        item["files"].append(f)
    item["status"] = next(
        status
        for status in ("invalid", "missing", "present", "verified")
        if any(f["status"] == status for f in item["files"])
    )
    return item


def _vqa_ready(base):
    ready = base / ".wm-ready"
    if not ready.is_file():
        return "missing"
    lock = ROOT / "environments/vqa_eval/requirements.lock"
    # setup_vqa_eval_env.sh copies the lock. setup.py stamps the two inputs.
    stamp = hashlib.sha256(
        b"3.12.14" + lock.read_bytes() + lock.with_name("sources.lock").read_bytes()
    )
    data = ready.read_bytes()
    valid = data == lock.read_bytes() or data.strip() == ("uv-" + stamp.hexdigest()).encode()
    python = base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return "verified" if valid and python.is_file() else "invalid"


def _inspatio_ready(base, verify):
    from wmllm.real2sim import inspatio_python

    if not inspatio_python().is_file():
        return "missing"
    for folder in (base, base / "extra"):
        manifest = folder / "public.sha256"
        if not manifest.is_file():
            return "missing"
        if verify:
            lines = manifest.read_text().splitlines()
            require(lines, "Empty InSpatio checksum file")
            for line in lines:
                expected, name = line.split("  ", 1)
                require(
                    digest(io.safe_path(folder.joinpath(*io.relative_parts(name)))) == expected,
                    "InSpatio checksum mismatch",
                )
    return "verified" if verify else "present"


def _libero_status(p, verify):
    from . import libero_runtime as lib
    from .adapters import libero

    checks = libero.environment_checks("libero-" + p.target)
    if not all(i.ok for i in checks):
        return "missing"
    if not verify:
        return "present"
    require(
        (p.root / "REVISION").read_text().strip() == p.info["revision"], "Wrong LIBERO revision"
    )
    states = json.loads((p.config / "states.json").read_text())
    require(lib.manifest_hash(states) == p.info["states"], "Wrong LIBERO states")
    require(
        digest(p.lib / "benchmark/libero_suite_task_map.py") == p.info["tasks"],
        "Wrong LIBERO task map",
    )
    return "verified"


def _simpler_status(verify):
    from .adapters import simpler

    target = simpler.interpreter().parents[1]
    if not (
        simpler.interpreter().is_file()
        and (target / "installed.lock").is_file()
        and (simpler.root() / "ManiSkill2_real2sim/mani_skill2_real2sim").is_dir()
        and all(simpler.manifest(k).is_file() for k in simpler.PROTOCOLS)
    ):
        return target, "missing"
    if not verify:
        return target, "present"
    for k, tasks in simpler.PROTOCOLS.items():
        grid = json.loads(simpler.manifest(k).read_text())
        require(
            isinstance(grid, dict) and set(grid) == set(tasks) and all(grid.values()),
            "Invalid SIMPLER grid",
        )
    return target, "verified"


def _installer_item(name, spec, verify, offline, smoke):
    runtime = current_paths().runtime
    envs = runtime / "envs"
    scripts = ROOT / "scripts/env"
    installer = spec["installer"]
    item = {"id": name, "kind": "installer", "installer": installer}
    status = "missing"
    if installer == "vqa":
        target = envs / "vqa-eval-py312"
        status = _vqa_ready(target)
        cmd = (
            ["bash", scripts / "setup_vqa_eval_env.sh", "vqa-eval"]
            if offline
            else [sys.executable, scripts / "setup.py", "vqa"]
        )
    elif installer == "inspatio":
        target = runtime / "assets/inspatio"
        status = _inspatio_ready(target, verify)
        # InSpatio's builder uses hashlib.file_digest, unavailable on Python 3.10.
        python = [sys.executable]
        if not hasattr(hashlib, "file_digest"):
            uv = os.getenv("UV") or shutil.which("uv") or runtime / "bin/uv"
            python = [uv, "run", "--no-project", "--python", "3.12"]
        cmd = [*python, scripts / "setup_inspatio_env.py", "--extra"]
        if offline and status == "missing":
            status = "manual_required"
            item["guidance"] = "InSpatio requires online setup or a preinstalled verified runtime."
    elif installer in ("libero", "simpler"):
        cmd = [sys.executable, scripts / f"setup_{installer}_env.py"]
        if installer == "libero":
            from . import libero_runtime as lib

            p = lib.locations(spec["target"])
            target = p.base
            cmd.extend(["--target", p.target])
            if p.target == "plus":
                item.update(
                    archive=str(lib.discover_archive()),
                    sha256=p.info["sha256"],
                    url=io.hf_archive_url(p.info["archive"]),
                )
            status = _libero_status(p, verify)
        else:
            target, status = _simpler_status(verify)
        if offline:
            cmd.append("--offline")
        if smoke:
            if status == "verified":
                cmd.append("--check")
            cmd.append("--smoke")
    else:
        pins = dict(
            line.split("=", 1)
            for line in (ROOT / "environments/sim/pins.env").read_text().splitlines()
            if line.startswith("ROBOTWIN_")
        )
        target = runtime / pins["ROBOTWIN_ENV_WRAPPER_REL"]
        archive = runtime / pins["ROBOTWIN_OFFLINE_REL"] / pins["ROBOTWIN_ARCHIVE_NAME"]
        cmd = ["bash", scripts / "setup_robotwin_env.sh"]
        item.update(archive=str(archive), sha256=pins["ROBOTWIN_ARCHIVE_SHA256"])
        if not archive.is_file():
            status = "manual_required"
            item["guidance"] = (
                f"将可信离线包放入 {archive}，新机器还需同目录 robotwin-benchmark.tar.gz。"
            )
        elif verify and digest(archive) != pins["ROBOTWIN_ARCHIVE_SHA256"]:
            status = "invalid"
        elif target.is_file() and (target.parents[1] / ".wm-ready").is_file():
            status = "verified" if verify else "present"
    return dict(item, path=str(target), command=list(map(str, cmd)), status=status)


def _inspect(name, spec, verify, offline, smoke):
    if spec["kind"] == "external":
        return dict(spec, id=name)
    if spec["kind"] == "hf":
        return _hf_item(name, spec, verify)
    return _installer_item(name, spec, verify, offline, smoke)


def _install_file(f, offline):
    if f["status"] == "verified":
        return
    dest = Path(f["path"])
    archive = Path(f.get("archive", dest))
    if "extract" in f:
        require(not dest.exists(), f"Unverified existing asset directory: {dest}")
    if offline:
        require(
            io.verified(io.safe_path(archive), f["sha256"], f.get("bytes")),
            f"Missing or invalid offline file: {archive}",
        )
    else:
        io.download_file(f["url"], archive, sha256=f["sha256"], expected_bytes=f.get("bytes"))
    if "extract" in f:
        prepare = None
        if f["dest"] == "assets/robotwin/embodiments":
            prepare = partial(bind_robotwin_paths, asset_root=dest.parent)
        io.extract_archive(
            archive,
            dest,
            f["extract"],
            strip_prefix=f.get("strip_prefix"),
            asset_id=f["key"],
            sha256=f["sha256"],
            prepare=prepare,
        )


def _install(item, offline, smoke):
    if item["status"] in ("manual_required", "unsupported", "pending_publish"):
        return
    if item["kind"] == "hf":
        for f in item["files"]:
            _install_file(f, offline)
        return
    installer = item["installer"]
    if item["status"] != "verified" or smoke and installer in ("libero", "simpler"):
        require(item["status"] != "invalid", "Invalid existing installation, refusing to overwrite")
        env = dict(os.environ, **path_environment(current_paths()), WM_ROOT=str(ROOT))
        if offline:
            env.update(
                UV_OFFLINE="1", HF_HUB_OFFLINE="1", PIP_NO_INDEX="1", GIT_ALLOW_PROTOCOL="file"
            )
        env.setdefault("UV_PYTHON_INSTALL_DIR", str(current_paths().runtime / "python"))
        with io.asset_lock(Path(item["path"])):
            subprocess.run(item["command"], cwd=ROOT, env=env, check=True, stdout=sys.stderr)
    if smoke and installer in ("vqa", "inspatio", "robotwin"):
        from .service import BenchmarkService

        protocol = {
            "vqa": ("erqa", "official"),
            "inspatio": ("inspatio", "public-mujoco"),
            "robotwin": ("robotwin", "official"),
        }[installer]
        result = BenchmarkService().check(*protocol, level="smoke", refresh=True)
        require(result.status == "ready", f"Smoke check failed: {result.guidance}")


def _process(group, assets, offline, *, verify, install=False, smoke=False):
    items = []
    with use_paths(current_paths()):
        for name, spec in select_assets(group=group, assets=assets).items():
            item = {"id": name, "kind": spec["kind"]}
            try:
                item = _inspect(name, spec, verify, offline, smoke)
                if install:
                    _install(item, offline, smoke)
                    if item["status"] not in (
                        "verified",
                        "manual_required",
                        "unsupported",
                        "pending_publish",
                    ):
                        item = _inspect(name, spec, True, offline, smoke)
            except (
                ValueError,
                OSError,
                TypeError,
                KeyError,
                subprocess.CalledProcessError,
                tarfile.TarError,
                zipfile.BadZipFile,
                RuntimeError,
                OverflowError,
            ) as exc:
                item.update(status="failed" if install else "invalid", error=str(exc))
            items.append(item)
    return items


def plan_assets(*, group=None, assets=(), offline=False):
    return _process(group, assets, offline, verify=False)


def check_assets(*, group=None, assets=(), offline=False):
    return _process(group, assets, offline, verify=True)


def install_assets(*, group=None, assets=(), offline=False, smoke=False):
    return _process(group, assets, offline, verify=True, install=True, smoke=smoke)
