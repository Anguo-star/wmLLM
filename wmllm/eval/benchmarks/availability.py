"""Quick probes are strictly local. Only explicit checks may start workers."""

import hashlib
import json
import os
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from wmllm.paths import current_paths, path_environment, path_signature, use_paths

from . import registry
from .types import AvailabilityCheck, CheckItem, require

ROOT = Path(__file__).resolve().parents[3]


def runtime():
    return current_paths().runtime


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for part in iter(lambda: src.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def path_check(name, path, required=True):
    ok = path.exists()
    return CheckItem(name, ok, str(path), "" if ok else "MISSING_RUNTIME", required)


def devices():
    return Path("/dev/nvidiactl").exists() and any(Path("/dev").glob("nvidia[0-9]*"))


def isaac(version):
    env = runtime() / "envs" / ("isaac-" + version)
    packages = list(env.glob("lib/python*/site-packages"))
    rtx = devices() and any(
        "RTX" in info.read_text() for info in Path("/proc/driver/nvidia/gpus").glob("*/information")
    )
    return [
        CheckItem(
            "Isaac Sim " + version,
            any((p / "isaacsim").is_dir() for p in packages),
            str(env),
            "MISSING_RUNTIME",
        ),
        CheckItem(
            "Isaac Lab",
            any((p / "isaaclab").is_dir() for p in packages),
            str(env),
            "MISSING_RUNTIME",
        ),
        CheckItem(
            "RTX",
            rtx,
            "RTX" if rtx else "未确认可用 RTX，H800 不支持 Isaac 渲染",
            "" if rtx else "UNSUPPORTED_GPU",
        ),
    ]


def unavailable(benchmark, protocol, level, items, guidance, *, capabilities=("browse",)):
    files = [
        i.ok
        for i in items
        if i.required
        and i.code
        not in (
            "UNSUPPORTED_GPU",
            "MISSING_DEVICE",
            "MISSING_VULKAN",
            "NOT_IMPLEMENTED",
        )
    ]
    installation = "installed" if files and all(files) else "partial" if any(files) else "missing"
    return AvailabilityCheck(
        benchmark,
        protocol,
        level,
        installation,
        "unavailable",
        tuple(items),
        capabilities,
        guidance,
    )


def probe(benchmark, protocol, shared=None, *, config=None):
    try:
        module = registry.adapter(benchmark)
        if shared is not None and hasattr(module, "environment_checks"):
            items = tuple(
                item
                for env_id in registry.protocol(benchmark, protocol).env_ids
                for item in shared(env_id, module.environment_checks)
            )
            options = {"config": config} if benchmark == "track-b" else {}
            return replace(
                module.quick(protocol, shared=items, **options),
                environment_checks=items,
            )
        return module.quick(protocol)
    except Exception as exc:  # noqa: BLE001 - isolate broken optional adapters in list()
        return unavailable(
            benchmark,
            protocol,
            "quick",
            [CheckItem("adapter", False, str(exc), "MISSING_RUNTIME")],
            "检查安装目录与清单格式",
        )


def supported(benchmark, protocol, items, guidance):
    if any(not item.ok and item.required for item in items):
        return unavailable(benchmark, protocol, "quick", items, guidance)
    return AvailabilityCheck(
        benchmark,
        protocol,
        "quick",
        "installed",
        "unchecked",
        tuple(items),
        ("browse", "preview", "run"),
        guidance,
    )


def environment_signature():
    keys = (
        "CUDA_VISIBLE_DEVICES",
        "VK_ICD_FILENAMES",
        "VK_DRIVER_FILES",
        "WM_LOCAL_ENV_ROOT",
        "MUJOCO_GL",
        "NANOASTRA_ROOT",
        "WM_LIBERO_PLUS_DIR",
        "WM_LIBERO_DIR",
        "PATH",
        "TMPDIR",
    )
    return path_signature(current_paths()) + tuple(os.getenv(k) for k in keys)


def config_fingerprint(request):
    # Runtime identity and simulator options. Do not store secrets or model prompts.
    fields = (
        "config",
        "seed",
        "task",
        "case",
        "budget_profile",
        "tool_profile",
        "policy",
        "model_protocol",
        "model",
        "episodes",
        "question_type",
        "question_id",
        "all",
        "manifest",
        "event",
        "pairs",
    )
    values = {name: getattr(request, name, None) for name in fields}
    values["environment"] = environment_signature()
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


class CheckCache:
    def __init__(self):
        self.lock = threading.Lock()
        self.values = {}
        self.environments = {}
        self.env_locks = {key: threading.Lock() for key in registry.ENV_INDEX}

    def clear(self):
        with ExitStack() as locks:
            for env_id in sorted(self.env_locks):
                locks.enter_context(self.env_locks[env_id])
            with self.lock:
                self.values.clear()
                self.environments.clear()

    def _shared(self, env_id, refresh, inspect):
        key = (env_id, environment_signature())
        entry = self.environments.get(key)
        if entry and not refresh and time.monotonic() < entry[0]:
            return entry[1]
        try:
            items = tuple(replace(item, env_id=env_id) for item in inspect(env_id))
        except Exception:
            self.environments.pop(key, None)
            self._invalidate(env_id)
            raise
        if entry and entry[1] != items:
            self._invalidate(env_id)
        self.environments[key] = time.monotonic() + 10, items
        return items

    def _invalidate(self, env_id):
        with self.lock:
            for key in list(self.values):
                if env_id in registry.protocol(*key[:2]).env_ids:
                    del self.values[key]

    def get(self, benchmark, protocol, level, refresh=False, request=None):
        with use_paths(current_paths()):
            return self._get(benchmark, protocol, level, refresh, request)

    def _get(self, benchmark, protocol, level, refresh, request):
        require(level in ("quick", "runtime", "smoke"), "检查级别无效")
        mode = getattr(request, "execution_mode", "native")
        signature = config_fingerprint(request)
        key = (benchmark, protocol, level, mode, signature)
        spec = registry.protocol(benchmark, protocol)
        # Serialize only probes for the same assets. Never hold this lock during a worker check.
        with ExitStack() as locks:
            for env_id in sorted(set(spec.env_ids)):
                locks.enter_context(self.env_locks[env_id])
            with self.lock:
                entry = self.values.get(key)
                if entry and not refresh and time.monotonic() < entry[0]:
                    return entry[1]
            if level != "quick":
                return None
            config = getattr(request, "config", None)
            check = probe(
                benchmark,
                protocol,
                lambda env, fn: self._shared(env, refresh, fn),
                config=config,
            )
            return self.put(
                replace(
                    check,
                    execution_mode=mode,
                    config_fingerprint=signature,
                    render_ready=False if spec.render_required or config == "closed_loop" else None,
                )
            )

    def put(self, check, *, quick=None):
        with self.lock:
            key = (
                check.benchmark,
                check.protocol,
                check.level,
                check.execution_mode,
                check.config_fingerprint,
            )
            if quick is not None:
                # A refresh may have invalidated the prerequisites while the worker ran.
                current = self.values.get((*key[:2], "quick", *key[3:]))
                if not current or current[1] != quick:
                    return check
            self.values[key] = (
                time.monotonic() + (10 if check.level == "quick" else 120),
                check,
            )
        return check

    def latest(self, quick):
        """Reuse an explicit check while the local prerequisites are unchanged."""
        with self.lock:
            candidates = [
                (expiry, check)
                for expiry, check in self.values.values()
                if (check.benchmark, check.protocol) == (quick.benchmark, quick.protocol)
                and check.execution_mode == quick.execution_mode
                and check.config_fingerprint == quick.config_fingerprint
                and check.level != "quick"
                and expiry > time.monotonic()
                and check.checks[: len(quick.checks)] == quick.checks
            ]
        return max(candidates, key=lambda entry: entry[0])[1] if candidates else quick


def worker_environment():
    env = dict(
        os.environ,
        WM_ROOT=str(ROOT),
        PYTHONPATH=str(ROOT),
        **path_environment(current_paths()),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
    )
    env.pop("PYTHONHOME", None)
    env.pop("LD_LIBRARY_PATH", None)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("no_proxy", "127.0.0.1,localhost")
    env.setdefault("NO_PROXY", "127.0.0.1,localhost")
    return env
