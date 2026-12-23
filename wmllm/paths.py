"""Server-local storage policy. Resolve afresh at the boundary, pin for the life of a job."""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    download_dir: Path
    data_dir: Path
    runtime: Path
    vqa_dir: Path
    erqa_dir: Path
    eval_assets_dir: Path
    track_b_bundle: Path
    config_file: Path
    source: str
    overridden_by_env: tuple[str, ...]


_snapshot = ContextVar("wmllm_paths", default=None)
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]")


def _valid_text(raw):
    return (
        isinstance(raw, str)
        and raw.strip()
        and not re.search(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]", raw)
    )


def valid_windows_component(name: str) -> bool:
    """Check a single raw name, including the device stem before any extension."""
    return bool(
        name
        and not name.endswith((" ", "."))
        and not re.search(r'[\\/:<>"|?*\x00-\x1f\x7f-\x9f]', name)
        and not _WINDOWS_DEVICE.fullmatch(name.partition(".")[0].rstrip(" ").upper())
    )


def validate_download_dir_syntax(raw: str, *, windows: bool | None = None) -> PurePath:
    """Validate before normalization, without inspecting the filesystem."""
    if not _valid_text(raw):
        raise ValueError("download_dir must be a non-empty path without control characters")
    if windows is None:
        windows = os.name == "nt"
    if windows:
        if not re.match(r"^[A-Za-z]:[\\/]", raw):
            raise ValueError("download_dir must start with an absolute drive path")
        if any(not valid_windows_component(p) for p in re.split(r"[\\/]+", raw[3:]) if p):
            raise ValueError("Invalid Windows download_dir component")
        return PureWindowsPath(raw)
    path = PurePosixPath(raw)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("download_dir must be absolute without '..'")
    return path


def is_reparse_or_link(path: Path, *, info=None) -> bool:
    if info is None:
        info = path.lstat()
    return bool(
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_reparse_tag", 0)
        or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        or (hasattr(os.path, "isjunction") and os.path.isjunction(path))
    )


def inspect_download_dir(path: Path) -> bool:
    """Check a syntactically valid path from the root down. Return False if missing."""
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            return False
        if is_reparse_or_link(part, info=info):
            raise ValueError(f"Link or reparse point in download_dir: {part}")
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError(str(part))
    return True


def validate_download_dir(raw: str) -> Path:
    path = Path(validate_download_dir_syntax(raw))
    try:
        inspect_download_dir(path)
    except OSError as exc:
        raise ValueError(f"Cannot inspect download_dir: {path}") from exc
    return path


def _windows_local_dir():
    return Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local")


def _config_file(file, *, for_read=False, windows=None):
    override = file or os.getenv("WM_CONFIG_FILE")
    if override:
        return Path(override).expanduser().absolute()
    if windows is None:
        windows = os.name == "nt"
    if windows:
        config = _windows_local_dir() / "wmllm/paths.json"
        if for_read:
            try:
                config.lstat()
            except FileNotFoundError:
                legacy = Path.home() / ".config/wmllm/paths.json"
                if legacy.is_file():
                    return legacy
            except OSError:
                # Let the read report the error if no argument or environment override wins.
                pass
        return config
    base = os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "wmllm/paths.json"


def _download_root(download_dir, config, repo, overrides):
    if download_dir is not None:
        return validate_download_dir(os.fspath(download_dir)), "argument"
    for key in ("WM_DOWNLOAD_DIR", "WM_AG_DATA"):
        if key in os.environ:
            overrides.append(key)
            return validate_download_dir(os.environ[key]), key
    try:
        raw = config.read_text(encoding="utf-8")
    except FileNotFoundError:
        if config.is_symlink():
            raise ValueError(f"Dangling config symlink: {config}")
    except (UnicodeError, OSError) as exc:
        raise ValueError(f"Cannot read {config}") from exc
    else:
        try:
            return validate_download_dir(json.loads(raw)["download_dir"]), "config"
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid download_dir config in {config}: {exc}") from exc
    code = repo.resolve().parent
    if code.name == "code" and any((code.parent / d).is_dir() for d in ("data", "wm_runtime")):
        return code.parent, "workspace"
    if os.name == "nt":
        base = _windows_local_dir()
    else:
        base = os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share"
    return validate_download_dir(str(Path(base) / "wmllm")), "default"


def resolve_paths(download_dir=None, *, config_file=None, repo_root=None) -> Paths:
    overrides = []
    config = _config_file(config_file, for_read=True)
    root, source = _download_root(download_dir, config, Path(repo_root or ROOT), overrides)

    def pick(default, *keys):
        for key in keys:
            if raw := os.getenv(key):
                if not _valid_text(raw):
                    raise ValueError(f"Invalid path in {key}")
                overrides.append(key)
                # Keep every symlink visible to the consumer (especially Track B).
                return Path(raw).absolute()
        return default

    data = pick(root / "data", "DATA_DIR")
    runtime = pick(root / "wm_runtime", "WM_RUNTIME", "RUNTIME_DIR")
    vqa = pick(data / "vqa_benchmarks", "WM_VQA_DATA_DIR")
    erqa = pick(vqa / "erqa", "WM_BENCHMARK_ERQA_DIR")
    evaluation = data / "eval_benchmarks"
    bundle = pick(evaluation / "track_b/v1", "WM_TRACK_B_BUNDLE")
    if not os.getenv("WM_TRACK_B_BUNDLE"):
        legacy = runtime / "eval/manifests/track_b/v1"
        try:
            bundle.lstat()
        except FileNotFoundError:
            if not any(p.is_symlink() for p in bundle.parents) and legacy.exists():
                bundle = legacy
        except OSError:
            pass  # An inaccessible or malformed canonical path must fail in safe_root.
    return Paths(
        root, data, runtime, vqa, erqa, evaluation, bundle, config, source, tuple(overrides)
    )


def set_download_dir(path, *, config_file=None) -> Paths:
    root = validate_download_dir(str(path) if isinstance(path, Path) else path)
    config = _config_file(config_file)
    config.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=config.parent, delete=False, mode="w", encoding="utf8"
        ) as stream:
            temporary = Path(stream.name)
            json.dump({"download_dir": str(root)}, stream)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, config)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return resolve_paths(config_file=config)


def current_paths() -> Paths:
    return _snapshot.get() or resolve_paths()


@contextmanager
def use_paths(paths: Paths):
    token = _snapshot.set(paths)
    try:
        yield paths
    finally:
        _snapshot.reset(token)


def path_environment(paths: Paths) -> dict[str, str]:
    return {
        "WM_DOWNLOAD_DIR": str(paths.download_dir),
        "DATA_DIR": str(paths.data_dir),
        "WM_RUNTIME": str(paths.runtime),
        "RUNTIME_DIR": str(paths.runtime),
        "WM_VQA_DATA_DIR": str(paths.vqa_dir),
        "WM_BENCHMARK_ERQA_DIR": str(paths.erqa_dir),
        "WM_TRACK_B_BUNDLE": str(paths.track_b_bundle),
    }


def path_signature(paths: Paths) -> tuple[str, ...]:
    return tuple(path_environment(paths).values())
