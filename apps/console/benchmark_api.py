"""Exact, loopback-only routes. Only an operator-approved storage root can be changed."""

import os
import shlex
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

from wmllm.eval.benchmarks.types import BenchmarkError, require, wire
from wmllm.paths import (
    inspect_download_dir,
    is_reparse_or_link,
    validate_download_dir,
    validate_download_dir_syntax,
)

READ = {
    "/benchmark/paths": (),
    "/benchmark/paths/browse": ("path",),
    "/benchmark": (),
    "/benchmark/collections": (),
    "/benchmark/info": ("id",),
    "/benchmark/children": ("benchmark", "protocol", "parent", "search", "offset", "limit"),
    "/benchmark/results": (
        "benchmark", "protocol", "execution_mode", "budget_profile", "tool_profile", "manifest", "config",
    ),
    "/benchmark/comparison": ("id",),
    "/benchmark/result": ("id",),
    "/benchmark/status": ("job",),
}
WRITE = {"/benchmark/" + op for op in ("check", "preview", "plan", "run", "cancel", "compare", "paths/set")}


SCAN_LIMIT = 4000
ENTRY_LIMIT = 200


def parse_trusted_roots(raw, *, windows=None):
    if windows is None:
        windows = os.name == "nt"
    if windows:
        raw = raw.replace(";", ",")
    # Allow spaces after separators, never strip a trailing space from a path.
    return [item.lstrip(" ") for item in raw.split(",") if item.strip()]


def trusted_roots():
    roots = []
    for raw in parse_trusted_roots(os.getenv("WM_CONSOLE_DOWNLOAD_ROOTS", "")):
        try:
            root = validate_download_dir(raw)
        except ValueError:
            continue
        if root not in roots:
            roots.append(root)
    return roots


def _shell_quote(value, *, windows=None):
    if windows is None:
        windows = os.name == "nt"
    if windows:
        return "'" + value.replace("'", "''") + "'"  # PowerShell literal
    return shlex.quote(value)


def _authorize_download_dir(raw, roots, *, browsing=False):
    denied = BenchmarkError("请选择受信任的绝对目录", "DOWNLOAD_ROOT_NOT_ALLOWED", 403)
    if not roots:
        raise denied
    try:
        path = validate_download_dir_syntax(raw)
        # Match before probing any user-supplied path. Preserve the operator's root spelling.
        base = max((r for r in roots if path.is_relative_to(r)), key=lambda r: len(r.parts))
        target = base / path.relative_to(base)
        exists = inspect_download_dir(target)
    except NotADirectoryError:
        if not browsing:
            raise denied from None
        exists = False
    except (ValueError, OSError):
        raise denied from None
    if browsing and not exists:
        raise BenchmarkError("目录不存在或无法打开", "DIRECTORY_NOT_FOUND", 404)
    return target, base


def _subdirectories(target):
    entries = []
    scanned = 0
    with os.scandir(target) as children:
        for scanned, entry in enumerate(islice(children, SCAN_LIMIT), 1):
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
                validate_download_dir_syntax(entry.path)
                if is_reparse_or_link(Path(entry.path)):
                    continue
            except (OSError, ValueError):
                continue
            entries.append({"name": entry.name, "path": entry.path})
    entries.sort(key=lambda item: item["name"].casefold())
    return entries[:ENTRY_LIMIT], scanned == SCAN_LIMIT or len(entries) > ENTRY_LIMIT


def browse(path=""):
    roots = trusted_roots()
    try:
        if path == "" and roots:
            # A configured root may be a future download location.
            target = base = next((r for r in roots if r.is_dir()), None)
        else:
            target, base = _authorize_download_dir(path, roots, browsing=True)
        if target is None:
            target = base = roots[0]
            entries, truncated = [], False
        else:
            entries, truncated = _subdirectories(target)
    except OSError:
        raise BenchmarkError("无法读取此目录", "DIRECTORY_UNAVAILABLE", 400) from None
    return {
        "path": str(target),
        "parent": None if target == base else str(target.parent),
        "roots": list(map(str, roots)),
        "entries": entries,
        "can_select": True,
        "truncated": truncated,
    }


class BenchmarkAPI:
    def __init__(self, service=None):
        from wmllm.eval.benchmarks.service import BenchmarkService

        self.service = service or BenchmarkService()

    def active(self):
        return self.service.jobs.active()

    def paths(self, **options):
        roots = trusted_roots()
        result = self.service.paths(**options)
        command = "python -m wmllm.eval benchmark "
        return {
            **result,
            "trusted_roots": list(map(str, roots)),
            "editable": bool(roots),
            "commands": [
                command + "paths --set-download-dir " + _shell_quote(result["download_dir"]),
                command + "setup --group open-lite",
            ],
        }

    def get(self, path, params):
        require(
            set(params) <= set(READ[path]) and all(len(v) == 1 for v in params.values()),
            "查询字段无效或重复",
        )
        query = {k: v[0] for k, v in params.items()}
        if path == "/benchmark/paths":
            return self.paths()
        if path == "/benchmark/paths/browse":
            return browse(**query)
        if path == "/benchmark":
            return self.service.list()
        if path == "/benchmark/collections":
            return self.service.collections()
        if path == "/benchmark/children":
            require("benchmark" in query, "缺少 benchmark")
            for key in ("offset", "limit"):
                if key in query:
                    query[key] = int(query[key])
            return self.service.children(**query)
        if path == "/benchmark/results":
            return self.service.results(**query)
        require(set(query) == set(READ[path]), "缺少查询字段")
        if path == "/benchmark/comparison":
            return self.service.comparison(query["id"])
        if path == "/benchmark/status":
            return self.service.status(query["job"])
        if path == "/benchmark/result":
            return self.service.result(query["id"])
        return self.service.info(query["id"])

    def post(self, path, data):
        require(isinstance(data, dict), "需要 JSON 对象")
        if path == "/benchmark/paths/set":
            require(set(data) == {"download_dir"}, "仅可指定下载根目录")
            root, _ = _authorize_download_dir(data["download_dir"], trusted_roots())
            return self.paths(set_download_dir=root), 200
        if path == "/benchmark/compare":
            require(
                {"baseline", "treatment"} <= set(data) <= {"baseline", "treatment", "distilled"},
                "比较参数无效",
            )
            return self.service.compare(**data), 200
        if path == "/benchmark/cancel":
            require(set(data) == {"job"} and isinstance(data["job"], str), "需要作业 ID")
            return self.service.cancel(data["job"]), 200
        if path == "/benchmark/check":
            require(
                "benchmark" in data
                and set(data)
                <= {
                    "benchmark",
                    "protocol",
                    "level",
                    "manifest",
                    "config",
                    "seed",
                    "task",
                    "case",
                    "timeout",
                    "execution_mode",
                    "budget_profile",
                    "tool_profile",
                },
                "检查字段无效",
            )
            background = data.get("level", "quick") != "quick"
            return self.service.check(
                **data, refresh=True, background=background
            ), 202 if background else 200
        if path == "/benchmark/plan":
            plan = self.service.plan(data)
            return {"plan": plan, "command": self.service.command(plan)}, 200
        if path == "/benchmark/preview":
            return self.service.preview(data, background=True), 202
        if path == "/benchmark/run":
            return self.service.submit(data), 202
        raise BenchmarkError("未知接口", "NOT_FOUND", 404)

    def handle(self, path, data, *, server, lock):
        try:
            with lock if path in WRITE else nullcontext():
                if server.restarting:
                    raise BenchmarkError("操作台正在升级", "RESTARTING", 503)
                if path in READ:
                    value, status = self.get(path, data), 200
                else:
                    value, status = self.post(path, data)
            return wire(value), status
        except BenchmarkError as exc:
            return wire(exc.response()), exc.status
        except (ValueError, TypeError, KeyError):
            return {"error": "请求参数无效", "code": "INVALID_REQUEST"}, 400
        except (ImportError, OSError) as exc:
            return {"error": str(exc), "code": "BENCHMARK_UNAVAILABLE"}, 503
