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


def assets():
    cli = PYTHON.with_name("r2s2r.exe" if os.name == "nt" else "r2s2r")
    ids = ["--ids", "obj_000022", "obj_000010"]
    manifest = ASSETS / "public.sha256"
    ASSETS.mkdir(parents=True, exist_ok=True)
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
                shutil.copytree(folder, ASSETS / name, dirs_exist_ok=True)
            manifest.write_text("".join(records), encoding="utf-8")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if digest(ASSETS / name) != expected:
            raise SystemExit(f"Asset checksum mismatch: {name}")
    run(cli, "assets", "verify", "--root", ASSETS / "objects", *ids, cwd=SRC)
    for command in ("validate", "audit-assets"):
        run(cli, "code-policy", command, ASSETS / "piper_public", cwd=SRC)


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start", action="store_true", help="Launch the console after setup"
    )
    args = parser.parse_args()
    uv = os.environ.get("UV") or shutil.which("uv") or str(RUNTIME / "bin/uv")
    os.environ.setdefault("UV_LINK_MODE", "copy")
    os.environ["PYTHONUTF8"] = "1"
    checkout()
    run(
        uv,
        "sync",
        "--project",
        ROOT / "environments/sim/console",
        "--frozen",
        "--inexact",
        UV_PROJECT_ENVIRONMENT=str(PYTHON.parent.parent),
    )
    run(uv, "pip", "install", "--python", PYTHON, "--no-deps", "-e", SRC)
    os.environ.update(mujoco_environment(str(PYTHON)))
    assets()
    if args.start:
        run(
            PYTHON,
            "-m",
            "examples.real2sim.console.server",
            WM_CONSOLE_PYTHON=str(PYTHON),
        )


if __name__ == "__main__":
    main()
