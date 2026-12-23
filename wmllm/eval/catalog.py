"""File-backed evaluation items. State belongs to the path, never to the YAML."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from time import gmtime, strftime

import yaml

from wmllm._yaml import UniqueKeyLoader

DEFAULT = Path(__file__).resolve().parents[2] / "configs/eval/catalog"
MOVES = {
    "verifying": ("released", "disabled"),
    "released": ("verifying", "disabled"),
    "disabled": ("verifying",),
}
CONDITIONS = ("normal", "missing_view", "new_layout", "recovery")
SCENE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_@.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*")
REFERENCE = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*@v[1-9][0-9]*")


class CatalogError(ValueError):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status

    def response(self):
        return {"error": str(self), "code": self.code}


def require(condition, message):
    if not condition:
        raise CatalogError("INVALID_CONFIG", message)


def fields(value, required, optional=()):
    require(isinstance(value, dict), "需要字段映射")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    require(not missing and not extra, f"缺少字段 {missing}，未知字段 {extra}")


def string(value, name, limit=128):
    require(
        isinstance(value, str) and 0 < len(value.strip()) <= len(value) <= limit,
        f"{name} 需要 1 至 {limit} 字",
    )
    require(
        "\0" not in value and not re.search(r"[\ud800-\udfff]", value),
        f"{name} 含非法字符",
    )
    return value


def labels(values, name, *, allow_empty=False):
    require(isinstance(values, list) and (allow_empty or values), f"{name} 需要列表")
    for label in values:
        string(label, name)
    require(len(set(values)) == len(values), f"{name} 不可重复")


def check_id(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", value)
        or PureWindowsPath(value).is_reserved()
    ):
        raise CatalogError(
            "INVALID_ITEM_ID",
            "题目 ID 仅支持小写字母、数字、下划线和短横线，须以字母或数字开头",
        )
    return value


def read_yaml(path):
    path = Path(path)
    if (
        path.suffix != ".yaml"
        or path.name.startswith(".")
        or path.is_symlink()
        or not path.is_file()
    ):
        raise CatalogError("INVALID_PATH", f"仅允许非隐藏普通文件 {path.name}")
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    except (ValueError, yaml.YAMLError, RecursionError, OverflowError) as exc:
        raise CatalogError("INVALID_YAML", f"{path.name} 无效，{exc}") from exc


def _integer(value, name, low, high):
    require(
        type(value) is int and low <= value <= high,
        f"{name} 需要 {low} 至 {high} 的整数",
    )


def validate_spec(spec):
    fields(
        spec,
        (
            "version",
            "title",
            "scene",
            "condition",
            "pair_group",
            "start",
            "instruction",
            "observation",
            "execution",
            "judge",
            "verification",
            "capability",
        ),
    )
    _integer(spec["version"], "version", 1, 1)
    string(spec["title"], "title")
    string(spec["instruction"], "instruction", 500)
    require(SCENE.fullmatch(string(spec["scene"], "scene", 256)), "场景标识无效")
    require(spec["condition"] in CONDITIONS, "未知评测条件")
    check_id(spec["pair_group"])
    _validate_start(spec["start"], spec["condition"])
    _validate_protocol(spec["observation"], spec["execution"])
    for section, key in (("judge", "ref"), ("verification", "checks")):
        fields(spec[section], (key,))
        require(
            REFERENCE.fullmatch(string(spec[section][key], section)),
            f"{section} 需要版本化引用",
        )
    labels(spec["capability"], "capability")


def _validate_start(start, condition):
    if condition == "recovery":
        fields(start, ("type", "seed", "prefix_ref", "history_policy"))
        require(
            start["type"] == "replay_prefix"
            and start["history_policy"] == "visible_prefix",
            "恢复题需要可见的回放前缀",
        )
        require(
            REFERENCE.fullmatch(string(start["prefix_ref"], "prefix_ref")),
            "恢复前缀无效",
        )
    else:
        fields(start, ("type", "seed"))
        require(start["type"] == "reset", "起点必须为 reset")
    _integer(start["seed"], "seed", 0, 2**32 - 1)


def _validate_protocol(obs, execution):
    fields(obs, ("views", "history"))
    labels(obs["views"], "views")
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in obs["views"]), "相机名无效")
    require(obs["history"] == "native_v1", "未知观测历史协议")
    fields(
        execution,
        ("protocol", "timing", "max_rounds", "max_waypoints_per_round", "end_policy"),
    )
    require(
        execution["protocol"] == "native_waypoints_v1"
        and execution["timing"] == "serial"
        and execution["end_policy"] == "explicit_stop",
        "仅支持原生串行操控并显式 stop",
    )
    _integer(execution["max_rounds"], "max_rounds", 1, 999)
    _integer(execution["max_waypoints_per_round"], "max_waypoints_per_round", 1, 8)


def _digest(value):
    data = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(data.encode()).hexdigest()


CHECKS = DEFAULT.parent / "checks/hold_and_pull/v1"


def eval_output():
    from wmllm.real2sim import inspatio_runtime

    return Path(os.getenv("WM_EVAL_OUTPUT") or inspatio_runtime() / "outputs/eval")


def verification_fingerprint(spec):
    """Hash bytes only. Only the verifier interprets the reference actions."""
    from wmllm.env.bimanual_code.judges import DRAWER_TERMINAL_V1
    from wmllm.real2sim import inspatio_runtime

    package = Path(__file__).resolve().parents[1]
    sources = [
        package / "env/bimanual_code" / name
        for name in ("judges.py", "engine.py", "worker.py", "env.py", "scenarios.py")
    ]
    sources.extend(
        package / "workflow/native" / name
        for name in ("motion.py", "stations.py", "episode.py")
    )
    sources.extend(package / "eval" / name for name in ("verification.py", "runner.py"))
    urdf = Path(
        os.getenv("WM_TROSSEN_URDF")
        or inspatio_runtime()
        / "assets/fineart_geometry_20261130/trossen_dual_arm_SA.urdf"
    )
    sources.append(urdf)
    implementation = [
        (p.name, hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)
        for p in sources
    ]
    checks = [
        (p.relative_to(CHECKS).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(CHECKS.rglob("*"))
        if p.is_file() and not p.is_symlink()
    ]
    return _digest(
        ["catalog-v2", spec, asdict(DRAWER_TERMINAL_V1), implementation, checks]
    )


def _safe_path(path):
    if path.is_symlink():
        raise CatalogError("INVALID_PATH", f"禁止符号链接 {path.name}")


@contextmanager
def _lock(path):
    _safe_path(path)
    if path.exists() and not path.is_file():
        raise CatalogError("INVALID_PATH", "目录锁必须是普通文件")
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if not stream.tell():
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            yield  # closing the file releases the lock


def _move_file(src, dst):
    try:
        if os.name == "nt":
            os.rename(src, dst)
            return
        os.link(src, dst)
    except FileExistsError as exc:
        raise CatalogError("DESTINATION_EXISTS", "目标文件已存在", 409) from exc
    try:
        os.unlink(src)
    except OSError:
        try:
            os.unlink(dst)
        except OSError as exc:
            raise CatalogError(
                "ROLLBACK_FAILED", "回滚失败，请检查重复 ID 后执行 validate", 503
            ) from exc
        raise


def _create_file(dst, spec):
    # Publish only fully written bytes. Staging files are outside state directories.
    with tempfile.NamedTemporaryFile(dir=dst.parent.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(
            yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        _move_file(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


class EvalCatalog:
    """A report_lookup(item_id) returns a trusted report or None, never a client assertion."""

    def __init__(
        self, root=None, *, report_lookup=None, verification_root=None, actor="cli"
    ):
        path = Path(root or os.getenv("WM_EVAL_CATALOG") or DEFAULT).expanduser()
        if ".." in path.parts:
            raise CatalogError("INVALID_PATH", "目录路径不能包含 ..")
        self.root = path.absolute()
        self.lock_path = self.root / ".catalog.lock"
        self.audit_path = self.root / ".catalog.jsonl"
        self.verification_root = Path(
            verification_root
            or os.getenv("WM_EVAL_VERIFICATION")
            or eval_output() / "verification"
        )
        self.report_lookup = report_lookup
        self.actor = string(actor, "actor")

    @contextmanager
    def _locked(self):
        try:
            for part in (*reversed(self.root.parents), self.root):
                _safe_path(part)
            self.root.mkdir(parents=True, exist_ok=True)
            with _lock(self.lock_path):
                _safe_path(self.audit_path)
                for state in MOVES:
                    folder = self.root / state
                    _safe_path(folder)
                    folder.mkdir(exist_ok=True)
                yield
        except OSError as exc:
            raise CatalogError(
                "CATALOG_UNAVAILABLE", f"评测目录不可用，{exc}", 503
            ) from exc

    def _verification(self, item_id, fingerprint):
        if self.report_lookup:
            report = self.report_lookup(item_id)
        else:
            folder = self.verification_root / item_id
            path = folder / fingerprint / "report.json"
            if not path.is_file():
                return "stale" if any(folder.glob("*/report.json")) else "required"
            if folder.is_symlink() or path.parent.is_symlink() or path.is_symlink():
                return "required"
            try:
                report = json.loads(path.read_bytes())
            except (OSError, ValueError):
                return "required"
            if not isinstance(report, dict) or report.get("item_id") != item_id:
                return "required"
        if not isinstance(report, dict) or report.get("item_id", item_id) != item_id:
            return "required"
        if report.get("verification_fingerprint") != fingerprint:
            return "stale"
        return "passed" if report.get("passed") is True else "required"

    def _item(self, item_id, state, spec):
        validate_spec(spec)
        fingerprint = verification_fingerprint(spec)
        status = self._verification(item_id, fingerprint)
        moves = [s for s in MOVES[state] if s != "released" or status == "passed"]
        return {
            "id": item_id,
            "state": state,
            "spec": spec,
            "item_digest": _digest(spec),
            "verification_fingerprint": fingerprint,
            "verification": status,
            "allowed_moves": moves,
            "scene": spec["scene"],
            "condition": spec["condition"],
            "title": spec["title"],
            "judge": spec["judge"]["ref"],
        }

    def _read(self):
        items = {}
        for state in MOVES:
            for path in sorted((self.root / state).iterdir()):
                _safe_path(path)
                if path.name.startswith(".") and path.name != ".gitkeep":
                    raise CatalogError("INVALID_PATH", f"禁止隐藏文件 {path.name}")
                if path.suffix != ".yaml":
                    continue
                item_id = check_id(path.stem)
                if item_id in items:
                    raise CatalogError(
                        "DUPLICATE_ID", f"评测题跨目录重复 {item_id}", 409
                    )
                try:
                    items[item_id] = self._item(item_id, state, read_yaml(path))
                except CatalogError as exc:
                    raise CatalogError(
                        exc.code, f"{path.name}，{exc}", exc.status
                    ) from exc
        return items

    @staticmethod
    def _revision(items):
        return _digest(
            sorted(
                (key, row["state"], row["item_digest"]) for key, row in items.items()
            )
        )

    def snapshot(self):
        with self._locked():
            items = self._read()
            return {
                "version": 1,
                "revision": self._revision(items),
                "items": list(items.values()),
            }

    def list(self, *, state=None):
        require(state is None or state in MOVES, "未知目录状态")
        return [
            i for i in self.snapshot()["items"] if state is None or i["state"] == state
        ]

    def show(self, item_id):
        check_id(item_id)
        with self._locked():
            return self._lookup(self._read(), item_id)

    @staticmethod
    def _lookup(items, item_id):
        if item_id not in items:
            raise CatalogError("ITEM_NOT_FOUND", f"找不到评测题 {item_id}", 404)
        return items[item_id]

    @staticmethod
    def _check_release(item):
        if item["verification"] == "stale":
            raise CatalogError(
                "VERIFICATION_STALE", f"{item['id']} 的验题报告已过期，请重新验题", 422
            )
        if item["verification"] != "passed":
            raise CatalogError(
                "VERIFICATION_REQUIRED", f"{item['id']} 需要有效的验题通过报告", 422
            )

    def resolve(self, item_id, *, purpose, expected_revision=None):
        from .runner import build_run_plan

        snapshot = self.snapshot()
        if expected_revision is not None and expected_revision != snapshot["revision"]:
            raise CatalogError("REVISION_CONFLICT", "目录已变化，请刷新后重试", 409)
        item = self._lookup({i["id"]: i for i in snapshot["items"]}, check_id(item_id))
        return build_run_plan(item, purpose=purpose, revision=snapshot["revision"])

    def validate(self):
        snapshot = self.snapshot()
        for item in snapshot["items"]:
            if item["state"] == "released":
                self._check_release(item)
        return {
            "ok": True,
            "revision": snapshot["revision"],
            "total": len(snapshot["items"]),
        }

    def add(self, spec, *, item_id, expected_revision=None, reason="", dry_run=False):
        return self._change(
            item_id, None, "verifying", spec, expected_revision, reason, dry_run
        )

    def move(
        self,
        item_id,
        *,
        source,
        target,
        expected_revision=None,
        reason="",
        dry_run=False,
    ):
        require(
            isinstance(source, str)
            and source in MOVES
            and isinstance(target, str)
            and target in MOVES,
            "未知目录状态",
        )
        if target not in MOVES[source]:
            raise CatalogError(
                "INVALID_TRANSITION", f"不能从 {source} 移至 {target}", 409
            )
        return self._change(
            item_id, source, target, None, expected_revision, reason, dry_run
        )

    def _change(self, item_id, source, target, spec, expected, reason, dry_run):
        check_id(item_id)
        require(type(dry_run) is bool, "dry_run 需要布尔值")
        if reason != "":
            string(reason, "reason", 500)
        if expected is not None:
            string(expected, "revision")
        with self._locked():
            items = self._read()
            before = self._revision(items)
            if expected is not None and expected != before:
                raise CatalogError("REVISION_CONFLICT", "目录已变化，请刷新后重试", 409)
            if source is None:
                if item_id in items:
                    raise CatalogError("DUPLICATE_ID", f"题目已存在 {item_id}", 409)
            else:
                current = self._lookup(items, item_id)
                if current["state"] != source:
                    raise CatalogError("STATE_CONFLICT", "题目当前状态与请求不符", 409)
                spec = current["spec"]
            item = self._item(item_id, target, spec)
            if target == "released":
                self._check_release(item)
            items[item_id] = item
            result = {"ok": True, "item": item, "dry_run": dry_run, "revision": before}
            if dry_run:
                return result
            dst = self.root / target / (item_id + ".yaml")
            if source is None:
                _create_file(dst, spec)
            else:
                _move_file(self.root / source / dst.name, dst)
            result["revision"] = self._revision(items)
            try:
                self._audit(item, source, reason, result["revision"])
            except (OSError, CatalogError):
                # The file is already committed. Never return a retryable failure.
                action = "移动" if source else "新增"
                result.update(
                    code="AUDIT_FAILED", warning=f"{action}成功但审计写入失败，请勿重试"
                )
            return result

    def _audit(self, item, source, reason, revision):
        _safe_path(self.audit_path)
        if self.audit_path.exists() and not self.audit_path.is_file():
            raise CatalogError("INVALID_PATH", "审计日志必须是普通文件")
        event = {
            "time": strftime("%Y-%m-%dT%H:%M:%SZ", gmtime()),
            "actor": self.actor,
            "item_id": item["id"],
            "from": source or "unlisted",
            "to": item["state"],
            "revision": revision,
            "item_digest": item["item_digest"],
            "reason": reason,
        }
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


def main(argv=None, *, prog="python -m wmllm.eval catalog"):
    from . import catalog_cli

    return catalog_cli.main(argv, prog=prog)
