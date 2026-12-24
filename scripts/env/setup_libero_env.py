"""Stage verified LIBERO / LIBERO-Plus without modifying upstream checkouts."""

import os
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from . import benchmark_setup as setup
else:
    import benchmark_setup as setup
from wmllm.eval.benchmarks import asset_io
from wmllm.eval.benchmarks import libero_runtime as lib
from wmllm.eval.benchmarks.availability import digest
from wmllm.eval.benchmarks.results import atomic
from wmllm.eval.benchmarks.types import require


def extract_assets(archive, destination, sha):
    marker = asset_io.safe_path(destination / ".archive-sha256")
    if marker.is_file() and marker.read_text() == sha:
        return
    require(not destination.exists(), "unverified asset directory already exists")
    require(digest(archive) == sha, "assets.zip SHA256 mismatch")
    with zipfile.ZipFile(archive) as z:
        first = next((i for i in z.infolist() if not i.is_dir()), None)
        require(first, "empty assets.zip")
        parts = asset_io.relative_parts(first.filename)
        require("assets" in parts, "unsafe asset prefix")
        prefix = "/".join(parts[: parts.index("assets") + 1])
    asset_io.extract_archive(archive, destination, "zip", strip_prefix=prefix, sha256=sha)
    marker.write_text(sha)


def verify(paths, root):
    folder = root / "libero/libero"
    require(
        digest(folder / "benchmark/libero_suite_task_map.py") == paths.info["tasks"],
        "任务清单版本错误",
    )
    # Thousands of small files on shared storage. Never walk the assets tree.
    files = {".py": [], ".bddl": [], ".pruned_init": []}
    for directory in folder.iterdir():
        if directory.name in ("assets", "inspire", "__pycache__"):
            continue
        for file in directory.rglob("*") if directory.is_dir() else [directory]:
            if file.suffix in files:
                require(not file.is_symlink(), "unexpected link in source")
                files[file.suffix].append(file)

    def entry(file):
        return str(file.relative_to(folder)), digest(file)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for key, suffix in (("python", ".py"), ("bddl", ".bddl"), ("states", ".pruned_init")):
            hashes = dict(pool.map(entry, files[suffix]))
            require(lib.manifest_hash(hashes) == paths.info[key], f"LIBERO {key} integrity mismatch")
    return hashes


def stage(paths, offline):
    if paths.root.exists():
        return verify(paths, paths.root)
    paths.root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=paths.root.parent) as tmp:
        source = paths.local
        if not source.is_dir():
            require(not offline, "offline checkout unavailable")
            source = Path(tmp) / "checkout"
            subprocess.run(
                [*setup.GIT, "clone", "--no-checkout", paths.info["repository"], source], check=True
            )
            subprocess.run(
                [*setup.GIT, "-C", source, "checkout", "--detach", paths.info["revision"]],
                check=True,
            )
        staged = Path(tmp) / "staged"
        ignored = ["__pycache__", "*.pyc", "inspire"]
        if paths.target == "plus":
            ignored.append("assets")
        shutil.copytree(source / "libero", staged / "libero", ignore=shutil.ignore_patterns(*ignored))
        states = verify(paths, staged)
        if paths.target == "plus":
            rel_assets = os.path.relpath(paths.assets, paths.root / "libero/libero")
            (staged / "libero/libero/assets").symlink_to(rel_assets, target_is_directory=True)
        (staged / "REVISION").write_text(paths.info["revision"])
        try:
            staged.rename(paths.root)
        except PermissionError:
            paths.root.mkdir()
            try:
                shutil.copytree(staged, paths.root, symlinks=True, dirs_exist_ok=True)
            except BaseException:
                shutil.rmtree(paths.root, ignore_errors=True)
                raise
    return states


def configure(paths, states):
    paths.config.mkdir(parents=True, exist_ok=True)
    data = paths.base / "datasets"
    data.mkdir(exist_ok=True)
    config = {
        "benchmark_root": paths.lib,
        "bddl_files": paths.lib / "bddl_files",
        "init_states": paths.lib / "init_files",
        "assets": paths.assets,
        "datasets": data,
    }
    atomic(paths.config / "config.yaml", {k: str(v) for k, v in config.items()})
    atomic(paths.config / "states.json", states)
    # Disable robosuite's hard-coded shared /tmp log in this venv only.
    macros = paths.base / "lib/python3.10/site-packages/robosuite/macros_private.py"
    if macros.parent.is_dir() and not macros.exists():
        macros.write_text("import robosuite.macros as macros\nmacros.FILE_LOGGING_LEVEL = None\n")


def main():
    args = setup.arguments(libero=True)
    paths = lib.locations(args.target)
    plus = args.target == "plus"
    if not args.check:
        states = stage(paths, args.offline)
        if plus:
            archive = lib.discover_archive()
            if not archive.is_file() and not paths.assets.exists():
                require(not args.offline, "offline archive unavailable")
                archive = setup.runtime() / "offline/libero-plus/assets.zip"
                asset_io.download_file(
                    asset_io.hf_archive_url(paths.info["archive"]),
                    archive,
                    sha256=paths.info["sha256"],
                )
            extract_assets(archive, paths.assets, paths.info["sha256"])
        setup.install(
            paths.base,
            "requirements-libero.in",
            ["wand", "scikit-image"] if plus else [],
            args.offline,
        )
        configure(paths, states)
    elif paths.root.is_dir():
        verify(paths, paths.root)
    setup.check("libero", "libero_plus" if plus else "libero_spatial", args.smoke)


if __name__ == "__main__":
    main()
