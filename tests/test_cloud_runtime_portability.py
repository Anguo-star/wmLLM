"""Regression tests for cloud-node shared-runtime portability (disjoint from RoboTwin/LIBERO)."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from wmllm import real2sim
from wmllm.eval.benchmarks.adapters import inspatio, simpler

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_setup_inspatio():
    path = REPO_ROOT / "scripts/env/setup_inspatio_env.py"
    spec = importlib.util.spec_from_file_location("test_setup_inspatio_env", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_simpler_vulkan(
    tmp_path: Path,
    *,
    icd_library_path: str,
    bundled_so_name: str | None = "libGLX_nvidia.so.535.161.08",
    with_x11: bool = True,
) -> Path:
    native = tmp_path / "native/vulkan"
    (native / "lib").mkdir(parents=True)
    (native / "nvidia").mkdir(parents=True)
    if bundled_so_name:
        target = native / "nvidia" / bundled_so_name
        target.write_bytes(b"fake-so")
        # Mirror production layout where unversioned .so.0 symlink coexists with versioned .so.535.161.08.
        (native / "nvidia" / "libGLX_nvidia.so.0").symlink_to(bundled_so_name)
        (native / "nvidia" / "libEGL_nvidia.so.0").write_bytes(b"fake-egl")
    icd_payload = {
        "file_format_version": "1.0.0",
        "ICD": {"library_path": icd_library_path, "api_version": "1.3.242"},
    }
    (native / "nvidia_icd.json").write_text(json.dumps(icd_payload, indent=2), encoding="utf8")
    if with_x11:
        (tmp_path / "envs/x11-jammy/lib").mkdir(parents=True)
    return native


def test_host_driver_version_parsing_and_error_paths(monkeypatch):
    simpler._host_driver_version.cache_clear()
    try:
        monkeypatch.setattr(
            simpler.subprocess,
            "check_output",
            lambda *a, **kw: "535.161.08\n535.161.08\n",
        )
        assert simpler._host_driver_version() == "535.161.08"

        simpler._host_driver_version.cache_clear()

        def _raise_missing(*a, **kw):
            raise FileNotFoundError("nvidia-smi")

        monkeypatch.setattr(simpler.subprocess, "check_output", _raise_missing)
        assert simpler._host_driver_version() is None

        simpler._host_driver_version.cache_clear()

        def _raise_timeout(*a, **kw):
            raise subprocess.TimeoutExpired("nvidia-smi", 5)

        monkeypatch.setattr(simpler.subprocess, "check_output", _raise_timeout)
        assert simpler._host_driver_version() is None
    finally:
        simpler._host_driver_version.cache_clear()


def test_simpler_relocates_icd_and_egl_locally_ignoring_nfs_tmpdir(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "nonexistent-readonly-nfs-tmp"))
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.setattr(simpler, "_host_driver_version", lambda: "535.161.08")

    old_prefix = "/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/native/vulkan/nvidia/libGLX_nvidia.so.535.161.08"
    native = _make_simpler_vulkan(tmp_path, icd_library_path=old_prefix)
    shared_icd = native / "nvidia_icd.json"
    original_text = shared_icd.read_text(encoding="utf8")

    env = {"WM_ROOT": str(REPO_ROOT)}
    simpler.worker_env("visual_matching", env)

    rewritten = Path(env["VK_ICD_FILENAMES"])
    assert rewritten != shared_icd
    assert rewritten.is_file()
    if os.name == "posix":
        assert str(rewritten).startswith("/tmp/")
        assert env["MPLCONFIGDIR"].startswith("/tmp/")
    data = json.loads(rewritten.read_text(encoding="utf8"))
    assert data["ICD"]["library_path"] == str(native / "nvidia/libGLX_nvidia.so.535.161.08")
    # Shared NFS ICD file stays completely untouched.
    assert shared_icd.read_text(encoding="utf8") == original_text
    # Deterministic reuse across repeated calls.
    assert simpler._runtime_icd(native) == rewritten

    # Node-local EGL vendor manifest points to libEGL_nvidia.so.0 so Vulkan does not fall back to Mesa.
    egl_vendor = Path(env["__EGL_VENDOR_LIBRARY_FILENAMES"])
    assert egl_vendor.is_file()
    if os.name == "posix":
        assert str(egl_vendor).startswith("/tmp/")
    egl_data = json.loads(egl_vendor.read_text(encoding="utf8"))
    assert egl_data["ICD"]["library_path"] == str(native / "nvidia/libEGL_nvidia.so.0")

    # LD_LIBRARY_PATH includes native/lib, native/nvidia, native, and x11-jammy/lib.
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str(native / "lib"),
        str(native / "nvidia"),
        str(native),
        str(tmp_path / "envs/x11-jammy/lib"),
    ]
    checks = {c.name: c for c in simpler.environment_checks("simpler")}
    assert checks["Vulkan ICD"].ok
    assert checks["Vulkan ICD"].detail == str(rewritten)


def test_simpler_uses_shared_icd_directly_when_prefix_already_matches(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.setattr(simpler, "_host_driver_version", lambda: "535.161.08")

    expected_so = tmp_path / "native/vulkan/nvidia/libGLX_nvidia.so.535.161.08"
    native = _make_simpler_vulkan(tmp_path, icd_library_path=str(expected_so), with_x11=False)

    env = {"WM_ROOT": str(REPO_ROOT)}
    simpler.worker_env("visual_matching", env)
    assert env["VK_ICD_FILENAMES"] == str(native / "nvidia_icd.json")
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str(native / "lib"),
        str(native / "nvidia"),
        str(native),
    ]


def test_simpler_skips_bundled_nvidia_and_drops_mismatched_icd_on_driver_mismatch(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.setattr(simpler, "_host_driver_version", lambda: "550.90.07")

    old_prefix = "/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/native/vulkan/nvidia/libGLX_nvidia.so.535.161.08"
    native = _make_simpler_vulkan(tmp_path, icd_library_path=old_prefix)

    # Even if shell pre-exported the bundled mismatched ICD, worker_env drops it.
    env = {"WM_ROOT": str(REPO_ROOT), "VK_ICD_FILENAMES": str(native / "nvidia_icd.json")}
    simpler.worker_env("visual_matching", env)
    assert "VK_ICD_FILENAMES" not in env
    assert "__EGL_VENDOR_LIBRARY_FILENAMES" not in env
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str(native / "lib"),
        str(native),
        str(tmp_path / "envs/x11-jammy/lib"),
    ]


def test_simpler_sanitizes_stale_env_and_handles_malformed_or_soname_icd(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setattr(simpler, "_host_driver_version", lambda: "535.161.08")

    native = _make_simpler_vulkan(
        tmp_path,
        icd_library_path="/nonexistent/libGLX_nvidia.so.535.161.08",
        bundled_so_name="libGLX_nvidia.so.535.161.08",
    )
    custom_icd = tmp_path / "custom_icd.json"
    custom_icd.write_text("{}", encoding="utf8")

    # Valid existing VK_DRIVER_FILES preserved; nonexistent stale entries stripped.
    env = {
        "WM_ROOT": str(REPO_ROOT),
        "VK_DRIVER_FILES": os.pathsep.join(["/nonexistent/stale.json", str(custom_icd)]),
        "VK_ICD_FILENAMES": "/nonexistent/explorer-env/nvidia_icd.json",
    }
    simpler.worker_env("visual_matching", env)
    assert env["VK_DRIVER_FILES"] == str(custom_icd)
    assert "VK_ICD_FILENAMES" not in env

    # Stale nonexistent VK_ICD_FILENAMES alone is stripped and replaced by relocated ICD.
    env_stale = {"WM_ROOT": str(REPO_ROOT), "VK_ICD_FILENAMES": "/nonexistent/icd.json"}
    simpler.worker_env("visual_matching", env_stale)
    assert Path(env_stale["VK_ICD_FILENAMES"]).is_file()

    # Malformed {"ICD": null} does not raise AttributeError.
    (native / "nvidia_icd.json").write_text('{"ICD": null}', encoding="utf8")
    assert simpler._runtime_icd(native) == native / "nvidia_icd.json"

    # Bare SONAME when candidate absent returns shared icd cleanly.
    (native / "nvidia/libGLX_nvidia.so.535.161.08").unlink()
    (native / "nvidia/libGLX_nvidia.so.0").unlink()
    (native / "nvidia_icd.json").write_text(
        '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0"}}',
        encoding="utf8",
    )
    assert simpler._runtime_icd(native) == native / "nvidia_icd.json"

    # Missing absolute target .so in both library_path and native/nvidia -> returns None.
    (native / "nvidia_icd.json").write_text(
        '{"file_format_version":"1.0.0","ICD":{"library_path":"/nonexistent/libGLX_nvidia.so.535.161.08"}}',
        encoding="utf8",
    )
    assert simpler._runtime_icd(native) is None
    env2 = {
        "WM_ROOT": str(REPO_ROOT),
        "VK_DRIVER_FILES": "/tmp/robotwin/icd.json",
        "__EGL_VENDOR_LIBRARY_FILENAMES": "/tmp/robotwin/10_nvidia.json",
    }
    simpler.worker_env("visual_matching", env2)
    assert "VK_DRIVER_FILES" not in env2
    assert "VK_ICD_FILENAMES" not in env2
    assert "robotwin" not in env2.get("__EGL_VENDOR_LIBRARY_FILENAMES", "")


def test_simpler_relocates_overlay_path_across_mount_prefixes(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    overlay = tmp_path / "simulators/simpler/ManiSkill2_real2sim/data/real_inpainting/coke.png"
    overlay.parent.mkdir(parents=True)
    overlay.write_bytes(b"png")

    stale = "/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/simulators/simpler/ManiSkill2_real2sim/data/real_inpainting/coke.png"
    assert simpler._resolve_overlay_path(stale) == str(overlay)
    assert (
        simpler._resolve_overlay_path("ManiSkill2_real2sim/data/real_inpainting/coke.png")
        == str(overlay)
    )
    assert simpler._resolve_overlay_path(None) is None


def test_real2sim_and_inspatio_env_osmesa_egl_and_parent_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    osmesa_dir = tmp_path / "envs/fineart-mujoco-py310/native/usr/lib/x86_64-linux-gnu"
    x11_dir = tmp_path / "envs/x11-jammy/lib"
    osmesa_dir.mkdir(parents=True)
    x11_dir.mkdir(parents=True)
    monkeypatch.setenv("LD_LIBRARY_PATH", os.pathsep.join([str(x11_dir), "/parent/leaked"]))

    py = tmp_path / "envs/inspatio-py312/bin/python"
    env = real2sim.mujoco_environment(str(py))
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str(osmesa_dir),
        str(x11_dir),
        "/parent/leaked",
    ]
    assert env["MUJOCO_GL"] == ("glfw" if os.name == "nt" else "osmesa")

    # MUJOCO_GL=egl must not prepend OSMesa native libs ahead of EGL driver libs.
    egl_env = real2sim.mujoco_environment(str(py), base_env={"MUJOCO_GL": "egl"})
    assert egl_env["LD_LIBRARY_PATH"].split(os.pathsep) == [str(x11_dir)]

    # inspatio.worker_env passes its sanitized env instead of leaking parent os.environ LD_LIBRARY_PATH.
    worker = {}
    inspatio.worker_env("public-mujoco", worker)
    assert worker["LD_LIBRARY_PATH"].split(os.pathsep) == [str(osmesa_dir), str(x11_dir)]
    assert "/parent/leaked" not in worker["LD_LIBRARY_PATH"]


def test_relocate_venv_handles_symlinked_runtime_trampolines_and_post_rename_exec(tmp_path):
    mod = _load_setup_inspatio()
    real_rt = tmp_path / "real_mount/wm_runtime"
    alias_rt = tmp_path / "symlink_mount/wm_runtime"
    alias_rt.parent.mkdir(parents=True)
    real_rt.mkdir(parents=True)
    alias_rt.symlink_to(real_rt)

    # Use an executable file inside runtime/python (mirroring bundled cpython) so py.resolve()
    # stays under runtime_root and post-rename execution really invokes Python.
    base_py = real_rt / "python/cpython-test/bin/python3"
    base_py.parent.mkdir(parents=True)
    base_py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf8")
    base_py.chmod(base_py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    venv = alias_rt / "envs/inspatio-py312"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to(base_py)
    (venv / "pyvenv.cfg").write_text(
        f"home = {base_py.parent}\nimplementation = CPython\ninclude-system-site-packages = false\n",
        encoding="utf8",
    )
    cli = venv / "bin/r2s2r"
    cli.write_text(
        "#!/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/envs/inspatio-py312/bin/python\n"
        "import sys\nprint('EXEC_OK', sys.argv[1:])\n",
        encoding="utf8",
    )
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    long_cli = venv / "bin/r2s2r-long"
    long_cli.write_text(
        "#!/bin/sh\n"
        "'''exec' \"/very/long/explorer-env/path/wm_runtime/envs/inspatio-py312/bin/python\" \"$0\" \"$@\"\n"
        "' '''\n"
        "print('LONG_OK')\n",
        encoding="utf8",
    )
    long_cli.chmod(long_cli.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    unrelated = venv / "bin/activate"
    unrelated.write_text("#!/bin/sh\nexport FOO=1\n", encoding="utf8")
    binary = venv / "bin/rawbin"
    binary.write_bytes(b"\x7fELF\x02\x01\x01\x00")

    src = alias_rt / "simulators/inspatio-r2s2r"
    (src / "src/r2s2r").mkdir(parents=True)
    pth = venv / "lib/python3.12/site-packages/_editable_impl_inspatio_r2s2r.pth"
    pth.parent.mkdir(parents=True)
    pth.write_text(
        "/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/simulators/inspatio-r2s2r/src\n",
        encoding="utf8",
    )

    # Relocate via the symlinked alias_rt path — must NOT climb out to real_mount/symlink_mount!
    mod.relocate_venv(venv, alias_rt, src)
    expected_py_rel = "../../../python/cpython-test/bin/python3"
    expected_src_rel = "../../../../../simulators/inspatio-r2s2r/src"
    assert os.readlink(venv / "bin/python") == expected_py_rel
    assert pth.read_text(encoding="utf8").strip() == expected_src_rel
    cfg_lines = (venv / "pyvenv.cfg").read_text(encoding="utf8").splitlines()
    assert not any(line.startswith("home = ") for line in cfg_lines)
    assert "relocatable = true" in cfg_lines
    assert "explorer-env" not in cli.read_text(encoding="utf8")
    assert "explorer-env" not in long_cli.read_text(encoding="utf8")
    assert unrelated.read_text(encoding="utf8") == "#!/bin/sh\nexport FOO=1\n"
    assert binary.read_bytes() == b"\x7fELF\x02\x01\x01\x00"

    # Idempotent on second call.
    before = (
        os.readlink(venv / "bin/python"),
        (venv / "pyvenv.cfg").read_text(encoding="utf8"),
        pth.read_text(encoding="utf8"),
        cli.read_text(encoding="utf8"),
        long_cli.read_text(encoding="utf8"),
    )
    mod.relocate_venv(venv, alias_rt, src)
    after = (
        os.readlink(venv / "bin/python"),
        (venv / "pyvenv.cfg").read_text(encoding="utf8"),
        pth.read_text(encoding="utf8"),
        cli.read_text(encoding="utf8"),
        long_cli.read_text(encoding="utf8"),
    )
    assert after == before

    # Physically move wm_runtime to a brand-new prefix and execute both relocated CLI scripts!
    moved_rt = tmp_path / "cloud_mount/wm_runtime"
    moved_rt.parent.mkdir(parents=True)
    alias_rt.unlink()
    real_rt.rename(moved_rt)

    out1 = subprocess.check_output(
        [str(moved_rt / "envs/inspatio-py312/bin/r2s2r"), "--flag"],
        text=True,
    ).strip()
    assert out1 == "EXEC_OK ['--flag']"
    out2 = subprocess.check_output(
        [str(moved_rt / "envs/inspatio-py312/bin/r2s2r-long")],
        text=True,
    ).strip()
    assert out2 == "LONG_OK"


def test_setup_mujoco_env_bootstrap_pth_runs_under_clean_env(tmp_path):
    script = REPO_ROOT / "scripts/env/setup_mujoco_env.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    text = script.read_text(encoding="utf8")
    assert "libedit2-jammy-x86_64.tar.gz" in text
    assert "616f9bfa1b25236ff9bbf627e6f1cfe5fe83bd6f991213a98d2bc50b9b9f3580" in text
    assert "_wm_mujoco_bootstrap.pth" in text

    # Extract the exact bootstrap module embedded in setup_mujoco_env.sh and verify it actually
    # executes via .pth under `env -i` (not shadowed by /usr/lib/python3.*/sitecustomize.py).
    start = text.index("cat > \"$site_pkg/_wm_mujoco_bootstrap.py\" <<'PY'\n")
    body_start = text.index("\n", start) + 1
    body_end = text.index("\nPY\n", body_start)
    bootstrap_src = text[body_start:body_end] + "\n"

    venv = tmp_path / "test-mujoco-venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    site_pkg = Path(
        subprocess.check_output(
            [str(venv / "bin/python"), "-c", 'import sysconfig; print(sysconfig.get_paths()["purelib"])'],
            text=True,
        ).strip()
    )
    (site_pkg / "_wm_mujoco_bootstrap.py").write_text(bootstrap_src, encoding="utf8")
    (site_pkg / "_wm_mujoco_bootstrap.pth").write_text("import _wm_mujoco_bootstrap\n", encoding="utf8")

    out = subprocess.check_output(
        [
            str(venv / "bin/python"),
            "-c",
            "import os; print(os.environ.get('MUJOCO_GL'), os.environ.get('OMP_NUM_THREADS'))",
        ],
        env={"PATH": "/usr/bin:/bin"},
        text=True,
    ).strip()
    assert out == "osmesa 1"
