"""Shared backend contracts, registries, and launcher runtime utilities."""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Protocol

_SECRET_KEY_RE = re.compile(r"(^|_)(KEY|TOKEN|PASSWORD|SECRET|CREDENTIALS?)$", re.IGNORECASE)


def fail(message: str, code: int = 1) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


def sanitize_env(env: dict[str, str], keys: set[str]) -> dict[str, str]:
    """Return a sorted audit snapshot of selected env vars with secrets excluded."""
    return {
        name: env[name]
        for name in sorted(keys)
        if name in env and not _SECRET_KEY_RE.search(name)
    }


def load_yaml_recipe(path: Path) -> tuple[dict[str, Any], str]:
    """Load a YAML recipe mapping and return (data, sha256_hex)."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(f"PyYAML is required to load {path}") from exc
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = yaml.safe_load(raw.decode("utf-8"))
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"Recipe must be a YAML mapping: {path}")
    return data, digest


def parse_cli_settings(
    argv: list[str],
    allowed_settings: set[str],
    *,
    blocked_secret_flags: set[str] | None = None,
) -> tuple[dict[str, str], list[str], bool, bool]:
    """Parse --NAME=value / --NAME value overrides, --dry-run, and passthrough args."""
    blocked = blocked_secret_flags or {"--SWANLAB_API_KEY", "--swanlab_api_key"}
    if any(arg.split("=", 1)[0] in blocked for arg in argv):
        fail(
            "Pass --SWANLAB_API_KEY to scripts/train/run_rl.sh before --, or set the environment variable.",
            2,
        )
    overrides: dict[str, str] = {}
    passthrough: list[str] = []
    dry_run = False
    show_help = False
    passthrough_only = False

    remaining = deque(argv)
    while remaining:
        arg = remaining.popleft()
        if arg == "--" and not passthrough_only:
            passthrough_only = True
            continue
        if not passthrough_only and arg in {"--help", "-h"}:
            show_help = True
            continue
        if not passthrough_only and arg == "--dry-run":
            dry_run = True
            continue
        if passthrough_only or not arg.startswith("--"):
            passthrough.append(arg)
            continue
        option, has_eq, value = arg.partition("=")
        name = option.removeprefix("--")
        if name not in allowed_settings:
            passthrough.append(arg)
            continue
        if not has_eq:
            if not remaining or remaining[0].startswith("--"):
                fail(f"Missing value for {option}.", 2)
            value = remaining.popleft()
        overrides[name] = value
    return overrides, passthrough, dry_run, show_help


def save_launch_record(record: dict[str, Any], save_dir: Path) -> Path:
    """Persist an auditable wm_launch.json under save_dir."""
    save_dir.mkdir(parents=True, exist_ok=True)
    launch_dir = Path(mkdtemp(prefix=".wm-launch-", dir=save_dir))
    path = launch_dir / "wm_launch.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[wm-train] Launch configuration: {path}", flush=True)
    return path


class ConsoleLog:
    """Tees subprocess output to a log file and terminal with secret redaction."""

    def __init__(self, file, terminal, secret: str | None = None) -> None:
        self.file = file
        self.terminal = terminal
        self.secret = secret

    def write(self, text: str) -> None:
        if self.secret:
            text = text.replace(self.secret, "[REDACTED]")
        self.file.write(text)
        self.flush()
        if self.terminal is not None:
            try:
                self.terminal.write(text)
                self.terminal.flush()
            except BrokenPipeError:
                self.terminal = None

    def flush(self) -> None:
        self.file.flush()

    def run(self, command: list[str] | tuple[str, ...], cwd: Path, env: dict[str, str]) -> int:
        with subprocess.Popen(
            list(command),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        ) as process:

            def forward_signal(signum, _frame=None):
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass

            handlers = {
                sig: signal.signal(sig, forward_signal)
                for sig in (signal.SIGINT, signal.SIGTERM)
            }
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    self.write(line)
                status = process.wait()
            except BaseException:
                forward_signal(signal.SIGTERM)
                raise
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
        return status if status >= 0 else 128 - status


def flatten_overrides(mapping: dict[str, Any], prefix: str = "") -> list[str]:
    """Flatten nested dicts into OmegaConf/Hydra key=value CLI arguments."""
    args: list[str] = []
    for key, value in mapping.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if value is None:
            continue
        if isinstance(value, dict):
            args.extend(flatten_overrides(value, prefix=full_key))
        elif isinstance(value, bool):
            args.append(f"{full_key}={'true' if value else 'false'}")
        elif isinstance(value, (list, tuple)):
            formatted = ",".join(str(item) for item in value)
            args.append(f"{full_key}=[{formatted}]")
        else:
            args.append(f"{full_key}={value}")
    return args


@dataclass(frozen=True)
class RLJobSpec:
    """Normalized RL job specification handed from trainer/trainer_rl.py to a backend."""

    backend: str
    recipe_path: Path
    recipe_sha256: str
    recipe: dict[str, Any]
    model_dir: Path
    save_dir: Path
    env: dict[str, str]
    backend_args: tuple[str, ...] = ()
    dry_run: bool = False


@dataclass(frozen=True)
class LaunchPlan:
    """Concrete backend execution command and audit metadata."""

    backend: str
    cwd: Path
    command: tuple[str, ...]
    env_overrides: dict[str, str] = field(default_factory=dict)
    generated_files: tuple[Path, ...] = ()
    audit_extra: dict[str, Any] = field(default_factory=dict)


class RLBackend(Protocol):
    """Contract implemented by every external RL backend adapter."""

    name: str
    runtime_profile: str

    def validate(self, spec: RLJobSpec) -> None: ...

    def build_launch(self, spec: RLJobSpec) -> LaunchPlan: ...


class BaseRLBackend:
    """Common validation helpers for pluggable RL backends."""

    name: str = ""
    runtime_profile: str = "areal"

    def require_dir(self, path: Path, label: str, *, dry_run: bool) -> None:
        if not dry_run and not path.is_dir():
            raise FileNotFoundError(f"{label} directory not found: {path}")

    def validate(self, spec: RLJobSpec) -> None:
        self.require_dir(spec.model_dir, "MODEL_DIR", dry_run=spec.dry_run)

    def build_launch(self, spec: RLJobSpec) -> LaunchPlan:
        raise NotImplementedError(f"RL backend {self.name!r} has not implemented build_launch")


_RL_BACKENDS: dict[str, RLBackend] = {}


def register_rl_backend(backend: RLBackend) -> None:
    if not backend.name:
        raise ValueError("RLBackend.name must be nonempty")
    _RL_BACKENDS[backend.name] = backend


def get_rl_backend(name: str) -> RLBackend:
    if name not in _RL_BACKENDS:
        available = ", ".join(sorted(_RL_BACKENDS)) or "(none)"
        raise KeyError(f"Unknown RL backend {name!r}. Available: {available}")
    return _RL_BACKENDS[name]


def list_rl_backends() -> tuple[str, ...]:
    return tuple(sorted(_RL_BACKENDS))
