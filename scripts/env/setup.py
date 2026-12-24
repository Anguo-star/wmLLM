# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml==6.0.4"]
# ///
"""Install just the isolated runtimes selected by one or more training recipes."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wmllm.trainer.sft import read_recipe, training_mode  # noqa: E402

LOCKS = ROOT / "environments"
SWIFT_COMMITS = {
    "swift": "7bbbe488b19f303c92ae62f60777e1d02eb893bd",
    "fp8": "5a8c3850560b3b8507822c70222766739c9dc27b",
}
# Installed directory, Python, requirements lock, PyTorch index, import probe.
PROFILES = {
    "swift": ("swift-py311", "3.11.14", "swift/requirements.lock", "cu126", "from swift.pipelines import sft_main"),
    "fp8": ("swift-fp8-py312", "3.12.14", "swift/requirements-fp8.lock", "cu126",
            "import swift.megatron, mcore_bridge, transformer_engine.pytorch, flash_attn, tilelang"),
    "areal": ("areal-py312", "3.12.14", "areal/requirements.lock", None,
              "import areal, sglang, ray; from litellm import run_server"),
    "vqa": ("vqa-eval-py312", "3.12.14", "vqa_eval/requirements.lock", "cpu",
            "from lmms_eval.evaluator import simple_evaluate; from litellm import run_server"),
    "vllm": ("vllm-py312", "3.12.14", "vqa_eval/requirements-vllm.lock", None, "from vllm import LLM"),
    "sglang-qwen4": ("sglang-qwen4-py312", "3.12.14", "vqa_eval/requirements-sglang-qwen4.lock", None,
                     "from sglang.srt.server_args import ServerArgs"),
    "vllm-qwen4": ("vllm-qwen4-py312", "3.12.14", "vqa_eval/requirements-vllm-qwen4.lock", None, "from vllm import LLM"),
    "geometry": ("geometry-py311", "3.11.14", "geometry/requirements.lock", None, "import pinocchio"),
    "mujoco": ("fineart-mujoco-py310", "3.10.20", "sim/requirements-mujoco.lock", None, "import mujoco"),
}


def profiles(target):
    if target in PROFILES:
        return [target]
    recipe = yaml.safe_load(Path(target).read_text())
    if not isinstance(recipe, dict):
        raise SystemExit(f"Expected a training YAML mapping in {target}")
    if "rl_backend" in recipe:
        return [os.getenv("RL_BACKEND") or recipe["rl_backend"]]
    env = dict(os.environ, TRAIN_CONFIG=target)
    read_recipe(env, ROOT)
    backend, _ = training_mode(env)
    profile = env.get("WM_SWIFT_PROFILE") or ("fp8" if backend == "megatron" else "bf16")
    result = [{"bf16": "swift", "fp8": "fp8"}[profile]]
    if env.get("EVALUATION_ENABLED", "").lower() == "true":
        engine = env.get("EVAL_BACKEND", "sglang")
        qwen4 = "qwen4" in env.get("MODEL_DIR", "").lower()
        server = f"{engine}-qwen4" if qwen4 else {"sglang": "areal", "vllm": "vllm"}[engine]
        result.extend(["vqa", server])
    return result


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def public_requirements(lock, overrides, work):
    """Keep the offline wheel lock intact. Substitute public builds by package name."""
    packages = {s.split()[0].split("==")[0] for s in overrides.read_text().splitlines() if s and not s.startswith("#")}
    base = work / "base.txt"
    base.write_text("".join(s for s in lock.read_text().splitlines(True) if s.split("==")[0] not in packages))
    return base


def install_swift(profile, python, lock, pip, work):
    # The Hopper extensions need an installed PyTorch before they can be built.
    base = lock
    if profile == "fp8":
        base = public_requirements(lock, lock.with_name("extensions.lock"), work)
    pip("sync", "--torch-backend", "cu126", base)
    site = next(python.parents[1].glob("lib/python*/site-packages"))
    if profile == "fp8":
        pip("install", "--no-deps", "--no-build-isolation", "-r", lock.with_name("extensions.lock"))
    pip("install", "--no-deps", "--no-build-isolation",
        f"https://github.com/modelscope/ms-swift/archive/{SWIFT_COMMITS[profile]}.tar.gz")
    if profile == "fp8":
        run("patch", "-s", "-p1", "-d", site, "-i", lock.with_name("streaming_routing_features.patch"))
        gdn = lock.with_name("requirements-fp8-gdn.lock")
        overlay = work / "overlay"
        pip("install", "--target", overlay, "--no-deps", "--only-binary", ":all:", "-r", gdn)
        shutil.copyfile(gdn, overlay / "requirements.pinned")
        target = python.parents[3] / "overlays" / f"swift-fp8-gdn-{hashlib.sha256(gdn.read_bytes()).hexdigest()}.tar.gz"
        target.parent.mkdir(exist_ok=True)
        run("tar", "-czf", target, "-C", overlay, ".")
    run(python, ROOT / "scripts/env/fix_decord_wheel_tag.py")


def cuda_compat(venv, work):
    # Same userspace CUDA libraries as the cloud images. Never change the host driver.
    deb = work / "compat.deb"
    run("curl", "-fsSL", "--retry", "4", "--retry-all-errors", "-o", deb,
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-compat-13-2_595.112.13-1ubuntu1_amd64.deb")
    if hashlib.sha256(deb.read_bytes()).hexdigest() != "545c6c7f8df9fbb230f65f5d23521fbf344d0880f19ef843f09b4ccdab94e703":
        raise SystemExit("CUDA compatibility package SHA256 mismatch")
    run("dpkg-deb", "-x", deb, work)
    run("cp", "-a", work / "usr/local/cuda-13.2/compat", venv / "lib")
    link = venv / "lib/cuda-link/libcudart.so"
    link.parent.mkdir(exist_ok=True)
    if not link.is_symlink():
        link.symlink_to("../python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13")


def check_pins(venv, *locks):
    """AReaL deliberately overrides upstream package constraints in its uv.lock."""
    rows = subprocess.check_output(["uv", "pip", "list", "--python", venv / "bin/python", "--format", "freeze"],
                                   text=True)
    installed = dict(s.split("==", 1) for s in rows.splitlines() if "==" in s)
    expected = {s.split()[0].split("==")[0]: s.split()[0] for lock in locks
                for s in lock.read_text().splitlines() if s and not s.startswith((" ", "#"))}
    for name, pin in expected.items():
        version = pin.partition("==")[2]
        # These two wheel tags identify the build, not the public source version.
        if name in {"mcore-bridge", "flash-attn"}:
            version = version.split("+")[0]
        actual = installed.get(name)
        if not actual or (version and actual != version):
            raise SystemExit(f"{venv.name}: expected {pin}, found {actual}")


def setup(profile, runtime, check):
    name, version, filename, torch_index, probe = PROFILES[profile]
    venv = runtime / "envs" / name
    python = venv / "bin/python"
    lock = LOCKS / filename
    files = [lock]
    if profile == "fp8":
        files.extend(lock.with_name(f) for f in ("extensions.lock", "requirements-fp8-gdn.lock",
                                                "streaming_routing_features.patch"))
    sources = [lock.with_name("sources.lock")] if profile == "vqa" else []
    files.extend(sources)
    digest = hashlib.sha256((version + SWIFT_COMMITS.get(profile, "")).encode())
    for file in files:
        digest.update(file.read_bytes())
    stamp = "uv-" + digest.hexdigest()
    ready = venv / ".wm-ready"
    installed = python.is_file() and ready.is_file() and ready.read_text().strip() == stamp
    if check and not installed:
        raise SystemExit(f"Missing or stale runtime: {venv}. Run setup without --check.")
    if installed and not check:
        print(f"Ready: {venv}", flush=True)
        return
    if ready.exists() and not ready.read_text().startswith("uv-"):
        raise SystemExit(f"Different runtime already installed at {venv}. Use a separate WM_RUNTIME.")

    def pip(command, *args):
        run("uv", "pip", command, "--python", python, *args)

    if not installed:
        ready.unlink(missing_ok=True)
        run("uv", "python", "install", "--no-bin", version)
        if not python.is_file():
            run("uv", "venv", "--relocatable", "--python", version, venv)
        with tempfile.TemporaryDirectory() as tmp:
            if profile in SWIFT_COMMITS:
                install_swift(profile, python, lock, pip, Path(tmp))
            else:
                options = ["--torch-backend", torch_index] if torch_index else []
                if profile == "areal":
                    # --torch-backend cu129 also redirects torchcodec, which needs PyPI.
                    for package in ("torch", "torchvision", "torchaudio"):
                        options.extend(["--find-links", f"https://download.pytorch.org/whl/cu129/{package}/"])
                if profile in ("vqa", "vllm"):
                    options.append("--require-hashes")
                if profile == "sglang-qwen4":
                    # Build the Python server without pulling a second full PyTorch into a build venv.
                    pip("install", "setuptools==84.2.1", "setuptools-scm==10.3.4", "wheel==0.48.0")
                    options.append("--no-build-isolation")
                if sources:
                    lock = public_requirements(lock, sources[0], Path(tmp))
                    options.extend(sources)
                pip("sync", *options, lock)
                if profile.endswith("-qwen4"):
                    cuda_compat(venv, Path(tmp))
    check_pins(venv, LOCKS / filename, *sources)
    if profile != "areal":
        pip("check")
    env = dict(os.environ, WM_VENV=str(venv), WM_RUNTIME_PROFILE="areal", HF_HUB_OFFLINE="1",
               LITELLM_LOCAL_MODEL_COST_MAP="True")
    if profile == "fp8":
        env.pop("WM_VENV")
        env.update(WM_RUNTIME_PROFILE="swift", WM_SWIFT_PROFILE="fp8")
    run("bash", "-ec", 'source "$1"; wm_set_cuda_library_path; "$WM_VENV/bin/python" -c "$2"',
        "check", ROOT / "scripts/env/wm_env.sh", probe, env=env)
    if not installed:
        ready.write_text(stamp + "\n")
    print(f"Verified: {venv}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", help="Training YAML or " + ", ".join(PROFILES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Show selected environments without installing")
    mode.add_argument("--check", action="store_true", help="Verify existing dependencies and imports")
    args = parser.parse_args()
    config = os.getenv("RL_CONFIG") or os.getenv("TRAIN_CONFIG")
    targets = args.targets or ([config] if config else [])
    if not targets:
        parser.error("Pass a training YAML or set TRAIN_CONFIG / RL_CONFIG")
    selected = dict.fromkeys(p for t in targets for p in profiles(t))
    runtime = (ROOT / (os.getenv("RUNTIME_DIR") or os.getenv("WM_RUNTIME") or ".wm_runtime")).resolve()
    print(f"{runtime}  {'  '.join(selected)}", flush=True)
    if unknown := selected.keys() - PROFILES.keys():
        parser.error(f"Unsupported environment: {unknown}")
    if args.plan:
        return
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "WM_VENV", "SWIFT_DIR", "AREAL_DIR", "WM_SWIFT_OVERLAY"):
        os.environ.pop(key, None)
    os.environ.update(WM_RUNTIME=str(runtime), RUNTIME_DIR=str(runtime), UV_PYTHON_INSTALL_DIR=str(runtime / "python"),
                      UV_LINK_MODE="copy", DS_BUILD_OPS="0", SETUPTOOLS_USE_DISTUTILS="local",
                      SGLANG_BUILD_RUST_EXTS="none", SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="1.0.0.dev20261216+ge1eea10b")
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ.setdefault("UV_SYSTEM_CERTS", "true")
    os.environ.setdefault("UV_HTTP_TIMEOUT", "600")
    os.environ.setdefault("UV_LOCK_TIMEOUT", "900")
    for profile in selected:
        setup(profile, runtime, args.check)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
