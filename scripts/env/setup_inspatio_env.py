"""Prepare the PiPER console on Windows or Linux. Keep simulator files outside the repo."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wmllm.real2sim import inspatio_python, inspatio_runtime, mujoco_environment

REVISION = "4a076bbc238db27791240d719d78ae33aec5048a"
RUNTIME = inspatio_runtime()
SRC = RUNTIME / "simulators/inspatio-r2s2r"
PYTHON = inspatio_python()
ASSETS = RUNTIME / "assets/inspatio"


def run(*args, cwd=ROOT, **env):
    subprocess.run(args, cwd=cwd, env={**os.environ, **env}, check=True)


def checkout():
    if not (SRC / ".git").is_dir():
        run(
            "git",
            "clone",
            "--no-checkout",
            "--depth",
            "1",
            "https://github.com/inspatio/InSpatio-R2S2R.git",
            SRC,
        )
    git = [
        "git",
        "-c",
        "core.autocrlf=false",
        f"--git-dir={SRC}/.git",
        f"--work-tree={SRC}",
    ]
    if not (SRC / ".git/index").exists():
        if subprocess.run([*git, "cat-file", "-e", REVISION], check=False).returncode:
            run(*git, "fetch", "--depth", "1", "origin", REVISION)
        run(*git, "checkout", "--detach", REVISION)
    if (
        subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        != REVISION
    ):
        raise SystemExit(f"Expected InSpatio {REVISION} in {SRC}")
    run(*git, "diff", "--quiet", "HEAD")


def normalize_cases(task, scene="piper_retail"):
    """The upstream builder hashes the JSON before our CRLF to LF conversion."""
    cases = task / "assets/cases_public_dev.json"
    contract = task / "task_contract.yaml"
    original = cases.read_bytes()
    canonical = original.replace(b"\r\n", b"\n")
    before = hashlib.sha256(original).hexdigest()
    after = hashlib.sha256(canonical).hexdigest()
    text = contract.read_text(encoding="utf-8")
    field = f"dev_case_sha256: {before}"
    if text.count(field) != 1:
        raise ValueError("Unexpected dev case digest from InSpatio")
    updated = text.replace(field, f"dev_case_sha256: {after}").encode()
    config = ROOT / f"configs/real2sim/scenes/inspatio/{scene}.yaml"
    expected = f"contract_sha256: {hashlib.sha256(updated).hexdigest()}"
    if expected not in config.read_text(encoding="utf-8").splitlines():
        raise ValueError(f"Generated task contract does not match {scene}.yaml")
    cases.write_bytes(canonical)
    contract.write_bytes(updated)


def assets(*, extra=False):
    cli = PYTHON.with_name("r2s2r.exe" if os.name == "nt" else "r2s2r")
    products = (2, 9, 17) if extra else (22, 10)
    ids = ["--ids", *(f"obj_{i:06d}" for i in products)]
    target = ASSETS / "extra" if extra else ASSETS
    manifest = target / "public.sha256"
    target.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        # The upstream builder uses rename, which some shared mounts do not support.
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            run(
                cli,
                "assets",
                "fetch",
                "--source",
                "ms",
                "--root",
                stage / "objects",
                *ids,
                cwd=SRC,
            )
            builder = (
                SRC
                / "examples/02_piper_workcell/code_policy_piper_retail/prepare_public.py"
            )
            run(
                PYTHON,
                builder,
                "--root",
                stage / "objects",
                *ids,
                "--out",
                stage / "piper_public",
                cwd=SRC,
            )
            normalize_cases(
                stage / "piper_public", "piper_extra" if extra else "piper_retail"
            )
            records = []
            for name in ("objects", "piper_public"):
                folder = stage / name
                for file in sorted(folder.rglob("*")):
                    if file.is_file():
                        if os.name == "nt" and file.suffix in {
                            ".py",
                            ".yaml",
                            ".json",
                            ".jsonl",
                        }:
                            file.write_bytes(file.read_bytes().replace(b"\r\n", b"\n"))
                        records.append(
                            f"{digest(file)}  {file.relative_to(stage).as_posix()}\n"
                        )
                shutil.copytree(folder, target / name, dirs_exist_ok=True)
            manifest.write_text("".join(records), encoding="utf-8")
    verify_manifest(manifest)
    run(cli, "assets", "verify", "--root", target / "objects", *ids, cwd=SRC)
    for command in ("validate", "audit-assets"):
        run(cli, "code-policy", command, target / "piper_public", cwd=SRC)
    if extra:
        run(PYTHON, "-m", "wmllm.env.inspatio.retail")


def verify_manifest(manifest):
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if digest(manifest.parent / name) != expected:
            raise SystemExit(f"Asset checksum mismatch: {name}")


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start", action="store_true", help="Launch the console after setup"
    )
    parser.add_argument(
        "--extra", action="store_true", help="Also install the six tested PiPER layouts"
    )
    args = parser.parse_args()
    uv = os.environ.get("UV") or shutil.which("uv") or str(RUNTIME / "bin/uv")
    os.environ.setdefault("UV_LINK_MODE", "copy")
    os.environ["PYTHONUTF8"] = "1"
    checkout()
    sync(uv)
    os.environ.update(mujoco_environment(str(PYTHON)))
    assets()
    if args.extra:
        assets(extra=True)
    if args.start:
        run(
            PYTHON,
            "-m",
            "apps.console.server",
            WM_CONSOLE_PYTHON=str(PYTHON),
        )


def relocate_venv(venv: Path, runtime_root: Path, src_root: Path):
    """Keep shared-disk venvs mount-prefix independent across explorer and cloud nodes."""
    if os.name == "posix":
        py = venv / "bin/python"
        if py.is_symlink():
            target = py.resolve()
            if target.is_file() and target.is_relative_to(runtime_root.resolve()):
                rel = os.path.relpath(target, py.parent.resolve())
                if os.readlink(py) != rel:
                    tmp_link = py.parent / f".python.relocate.{os.getpid()}"
                    tmp_link.unlink(missing_ok=True)
                    tmp_link.symlink_to(rel)
                    os.replace(tmp_link, py)
                cfg = venv / "pyvenv.cfg"
                if cfg.is_file():
                    lines = [
                        line
                        for line in cfg.read_text(encoding="utf-8").splitlines()
                        if not line.startswith("home = ")
                    ]
                    if not any(line.strip() == "relocatable = true" for line in lines):
                        lines.append("relocatable = true")
                    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
        shebang = (
            b"#!/bin/sh\n"
            b"'''exec' \"$(dirname -- \"$(realpath -- \"$0\")\")\"/'python' \"$0\" \"$@\"\n"
            b"' '''"
        )
        marker = f"/{venv.name}/bin/python".encode()
        bin_dir = venv / "bin"
        if bin_dir.is_dir():
            for script in bin_dir.iterdir():
                if not script.is_file() or script.is_symlink():
                    continue
                raw = script.read_bytes()
                if not raw.startswith(b"#!"):
                    continue
                first, sep, rest = raw.partition(b"\n")
                if marker in first:
                    script.write_bytes(shebang + sep + rest)
                elif first.strip() == b"#!/bin/sh" and rest.startswith(b"'''exec' "):
                    end = rest.find(b"' '''")
                    if end >= 0:
                        trampoline = rest[: end + len(b"' '''")]
                        if marker in trampoline:
                            script.write_bytes(shebang + rest[end + len(b"' '''") :])
    expected_src = (src_root / "src").resolve()
    for pth in venv.glob("lib*/python*/site-packages/_editable_impl_inspatio_r2s2r.pth"):
        if pth.is_file() and expected_src.is_dir():
            rel_src = Path(os.path.relpath(expected_src, pth.parent.resolve())).as_posix()
            if pth.read_text(encoding="utf-8").strip() != rel_src:
                pth.write_text(rel_src + "\n", encoding="utf-8")


def sync(uv):
    run(
        uv,
        "sync",
        "--project",
        ROOT / "environments/sim/console",
        "--frozen",
        "--inexact",
        UV_PROJECT_ENVIRONMENT=str(PYTHON.parent.parent),
    )
    installed = subprocess.run(
        [PYTHON, "-c", "import pathlib, r2s2r; print(pathlib.Path(r2s2r.__file__).resolve())"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if installed != str((SRC / "src/r2s2r/__init__.py").resolve()):
        run(uv, "pip", "install", "--python", PYTHON, "--no-deps", "-e", SRC)
    relocate_venv(PYTHON.parent.parent, RUNTIME, SRC)


if __name__ == "__main__":
    main()
