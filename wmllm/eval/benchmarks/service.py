"""Single application boundary for both CLI and HTTP."""

import re
import shlex
import uuid
from dataclasses import asdict, fields, replace
from pathlib import Path

from . import manifest as manifests
from . import recipe_layout, registry, results
from .availability import CheckCache
from .execution import JobManager
from .model_protocol import SPAR_PROTOCOLS
from .models import models
from .types import (
    RECORDING,
    BenchmarkError,
    BenchmarkRunPlan,
    CheckItem,
    ExecutionOptions,
    NodePage,
    Preview,
    RunRequest,
    require,
    resolve_recording,
)

TOOL_PROFILES = {
    "native": ("default",),
    "rua-clean": ("default",),
    "rua-sim": ("default", "no-simulate"),
}
COMMON = {
    "benchmark",
    "protocol",
    "model_protocol",
    "purpose",
    "model",
    "timeout",
    "all",
    "execution_mode",
    "budget_profile",
    "tool_profile",
}
BOUNDS = {
    "seed": (0, 2**31 - 1),
    "timeout": (1, 604800),
    "episodes": (1, 100),
    "pairs": (1, 8000),
}


def validate(request):
    if isinstance(request, dict):
        require(
            "benchmark" in request and set(request) <= {f.name for f in fields(RunRequest)},
            "请求字段无效",
        )
        if request.get("manifest") is not None and "timeout" not in request:
            request = dict(request, timeout=manifests.spec(request["manifest"]).default_timeout)
        request = RunRequest(**request)
    require(isinstance(request, RunRequest), "请求格式无效")
    protocol = registry.protocol(request.benchmark, request.protocol)
    if request.benchmark == "track-b":
        require(request.policy in (None, "model"), "轨道 B 仅支持模型策略")
        if protocol.configs:
            require(
                request.config is None or request.config in protocol.configs,
                "未知抓后配置",
            )
            request = replace(request, config=request.config or protocol.configs[0])
    if request.model_protocol != "native":
        require(request.model_protocol in SPAR_PROTOCOLS, "未知模型动作协议 model_protocol")
        require(
            (request.benchmark == "robotwin" and protocol.id == "nanoastra" and request.config in (None, "paused"))
            or (request.benchmark == "libero" and protocol.id in registry.SUITES),
            "SPAR 模型仅支持 RoboTwin paused 或 LIBERO 标准套件",
        )
        require(request.execution_mode == "native" and request.policy in (None, "model"),
                "SPAR 控制需要直接调用模型")
        require(request.purpose != "official", "自定义模型动作接口只用于实验")
    allowed = protocol.selectors
    if request.manifest is not None:
        require(request.manifest in protocol.manifests, "当前协议不支持该 manifest")
        preset = manifests.spec(request.manifest)
        require(
            not request.all
            and all(
                getattr(request, k) is None
                for k in (
                    "task",
                    "case",
                    "question_id",
                    "question_type",
                    "event",
                    "episodes",
                    "seed",
                )
            ),
            "manifest 与其他范围、局数或种子互斥",
        )
        require(
            request.config in (None, preset.config),
            f"manifest 仅支持 {preset.config}" if preset.config else "manifest 不支持 config",
        )

    require(
        request.execution_mode in protocol.execution_modes,
        "当前协议不支持指定的 execution_mode",
    )
    require(
        request.tool_profile in TOOL_PROFILES[request.execution_mode],
        "不支持的 tool_profile",
    )
    budget = protocol.budgets[0] if request.budget_profile == "default" else request.budget_profile
    require(budget in protocol.budgets, "不支持的 budget_profile")
    for field in protocol.numbers:
        value = getattr(request, field.key)
        if value is not None:
            require(
                type(value) is int
                and field.minimum <= value <= field.maximum
                and (value - field.minimum) % field.step == 0,
                f"{field.key} 超出范围或步长无效",
            )
    for key, value in asdict(request).items():
        if key in RECORDING:
            continue
        if value is None and key not in ("purpose", "all", "timeout"):
            continue
        require(
            key in allowed or key in COMMON,
            f"当前协议不支持 {key}",
        )
        if key in BOUNDS:
            low, high = BOUNDS[key]
            require(type(value) is int and low <= value <= high, f"{key} 超出范围")
        elif key == "all":
            require(type(value) is bool, "all 必须为布尔值")
        else:
            require(
                isinstance(value, str)
                and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.: -]{0,127}", value)
                and ".." not in value,
                f"{key} 无效",
            )
    require(request.purpose in ("smoke", "experiment", "official"), "用途无效")
    require(
        not request.model or request.model in models(request.benchmark, protocol.id),
        "模型未在 WM_BENCHMARK_MODELS 注册",
    )
    scope = (
        request.all,
        request.task,
        request.case,
        request.question_id,
        request.question_type,
        request.event,
    )
    require(sum(map(bool, scope)) <= 1, "不能同时指定多个范围")
    if request.execution_mode != "native":
        require(request.policy in (None, "model"), "RUA 仅支持模型策略")
    return replace(request, protocol=protocol.id, budget_profile=budget)


def unavailable(check):
    raise BenchmarkError(
        check.guidance or "基准不可用",
        "BENCHMARK_UNAVAILABLE",
        503,
        availability=asdict(check),
    )


def eligibility(req, selection, fingerprint):
    if req.model_protocol != "native":
        return (f"自定义模型动作协议 {req.model_protocol}",)
    if req.benchmark == "track-b":
        return ("轨道 B 尚待真实环境验收",)
    if req.execution_mode != "native":
        return ("RUA 独立实验，禁止与原生榜单合并",)
    if req.purpose != "official":
        return ("仅用于冒烟或实验",)
    check = getattr(registry.adapter(req.benchmark), "eligibility", None)
    if check is None:
        return ("该协议或范围未通过完整正式评测验收",)
    return check(req, selection, fingerprint)


class BenchmarkService:
    def __init__(self):
        self.cache = CheckCache()
        self.jobs = JobManager()

    def paths(self, download_dir=None, set_download_dir=None):
        from wmllm import paths

        if set_download_dir is not None:
            require(download_dir is None, "不能同时指定临时与持久目录")
            if self.jobs.active():
                raise BenchmarkError("评测作业运行中，请稍后再试", "RESOURCE_BUSY", 409)
            resolved = paths.set_download_dir(set_download_dir)
            self.cache.clear()
        else:
            resolved = (
                paths.resolve_paths(download_dir)
                if download_dir is not None
                else paths.current_paths()
            )
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(resolved).items()
        }

    def setup(
        self,
        *,
        download_dir=None,
        group=None,
        asset=(),
        plan=False,
        check=False,
        offline=False,
        smoke=False,
    ):
        from wmllm import paths

        from . import assets

        require(not (plan and check), "--plan and --check are mutually exclusive")
        require(not (smoke and (plan or check)), "--smoke requires installation")
        resolved = (
            paths.resolve_paths(download_dir) if download_dir is not None else paths.current_paths()
        )
        with paths.use_paths(resolved):
            options = {"group": group, "assets": asset, "offline": offline}
            if plan:
                items = assets.plan_assets(**options)
            elif check:
                items = assets.check_assets(**options)
            else:
                items = assets.install_assets(**options, smoke=smoke)
                self.cache.clear()
        return {"items": items, "ok": plan or all(item["status"] == "verified" for item in items)}

    def collections(self):
        from .collections import directory

        return directory()

    def list(self):
        from wmllm.paths import current_paths, use_paths

        with use_paths(current_paths()):
            return [self.info(spec.id) for spec in registry.SPECS]

    def info(self, benchmark):
        info = asdict(registry.spec(benchmark))
        checks = []
        for item in info["protocols"]:
            protocol = item["id"]
            item["env_ids"] = registry.protocol(benchmark, protocol).env_ids
            item["models"] = models(benchmark, protocol)
            if benchmark == "track-b" and item["configs"]:
                configs = {}
                for config in item["configs"]:
                    req = RunRequest(benchmark, protocol, config=config)
                    check = self.cache.latest(self.check(benchmark, protocol, config=config))
                    if self.jobs.checking(benchmark, protocol, req):
                        check = replace(check, status="checking")
                    configs[config] = check
                item["config_availability"] = configs
                check = configs[item["configs"][0]]
            else:
                check = self.cache.latest(self.check(benchmark, protocol))
                if self.jobs.checking(benchmark, protocol):
                    check = replace(check, status="checking")
            checks.append(check)
        return {
            **info,
            "availability": checks,
            "models": info["protocols"][0]["models"],
            "tool_profiles": TOOL_PROFILES,
        }

    def children(self, benchmark, protocol=None, parent=None, search="", offset=0, limit=50):
        p = registry.protocol(benchmark, protocol)
        require(
            type(offset) is int
            and 0 <= offset <= 100000
            and type(limit) is int
            and 1 <= limit <= 100,
            "分页参数无效",
        )
        require(
            isinstance(search, str)
            and len(search) <= 128
            and (parent is None or isinstance(parent, str) and len(parent) <= 128),
            "查询参数无效",
        )
        try:
            module = registry.adapter(benchmark)
            nodes = module.nodes(p.id, parent)
        except (OSError, ImportError, ValueError, KeyError) as exc:
            raise BenchmarkError(str(exc), "BENCHMARK_UNAVAILABLE", 503) from exc
        if search:
            nodes = [
                n for n in nodes if search.casefold() in f"{n.title} {n.description}".casefold()
            ]
            if not nodes and hasattr(module, "search_questions") and not parent:
                nodes = module.search_questions(search)
        return NodePage(tuple(nodes[offset : offset + limit]), len(nodes), offset, limit)

    def check(
        self,
        benchmark,
        protocol=None,
        level="quick",
        *,
        refresh=False,
        background=False,
        **options,
    ):
        req = validate(dict(benchmark=benchmark, protocol=protocol, **options))
        quick = self.cache.get(benchmark, req.protocol, "quick", refresh, req)
        if level == "quick":
            return quick
        cached = self.cache.get(benchmark, req.protocol, level, refresh, req)
        if cached and not background and cached.checks[: len(quick.checks)] == quick.checks:
            return cached

        def inspect(job):
            if quick.status == "unavailable":
                return replace(quick, level=level)
            try:
                checks = tuple(CheckItem(**item) for item in job.worker(level))
            except BenchmarkError as exc:
                if exc.code in ("CANCELLED", "TIMEOUT"):
                    raise
                checks = (CheckItem("runtime", False, str(exc), exc.code),)
            ok = all(c.ok for c in checks if c.required)
            check = replace(
                quick,
                level=level,
                status=(
                    "unchecked" if quick.render_ready is False and level != "smoke" else "ready"
                )
                if ok
                else "degraded",
                render_ready=ok and level == "smoke" if quick.render_ready is not None else None,
                checks=quick.checks + checks,
                capabilities=quick.capabilities if ok else ("browse",),
            )
            return self.cache.put(check, quick=quick)

        if quick.status != "unavailable":
            module = registry.adapter(benchmark)
            if hasattr(module, "normalize_check"):
                req = module.normalize_check(req)
        job = self.jobs.submit("check", req, inspect, check=quick)
        return dict(job.state) if background else self.jobs.wait(job)

    def plan(self, request):
        req = validate(request)
        p = registry.protocol(req.benchmark, req.protocol)
        check = self.cache.get(req.benchmark, req.protocol, "quick", request=req)
        if (
            not req.manifest
            and "run" not in check.capabilities
            and not (
                req.benchmark != "track-b"
                and p.render_required
                and check.installation == "installed"
                and p.evaluator
            )
        ):
            unavailable(check)
        manifest_digest = manifests.digest(req.manifest) if req.manifest else ""
        try:
            module = registry.adapter(req.benchmark)
            req, selection = module.normalize(req)
            if req.manifest and check.installation != "installed":
                fingerprint = f"offline/{p.version}/{req.budget_profile}/{manifest_digest}"
            else:
                fingerprint = module.fingerprint(req)
        except (OSError, ImportError, KeyError) as exc:
            raise BenchmarkError(str(exc), "BENCHMARK_UNAVAILABLE", 503) from exc
        expected = (
            module.expected(req, selection)
            if hasattr(module, "expected")
            else len(selection) * (req.episodes or 1)
        )
        reasons = eligibility(req, selection, fingerprint)
        evaluator = p.evaluator
        return BenchmarkRunPlan(
            req,
            p.kind,
            p.version,
            selection,
            expected,
            not reasons,
            reasons,
            evaluator,
            fingerprint,
            env_id=p.env_id,
            manifest=req.manifest,
            manifest_digest=manifest_digest,
        )

    def command(self, request):
        plan = request if isinstance(request, BenchmarkRunPlan) else self.plan(request)
        args = [
            "python",
            "-m",
            "wmllm.eval",
            "benchmark",
            "run",
            plan.request.benchmark,
        ]
        for name, value in asdict(plan.request).items():
            if name in RECORDING:
                args.append("--" + name.replace("_", "-") + "=" + str(value).lower())
                continue
            if name == "benchmark" or value is None or value is False:
                continue
            args.append("--" + name.replace("_", "-"))
            if value is not True:
                args.append(str(value))
        return shlex.join(args)

    def _ready(self, request, action):
        req = validate(request)
        require(action != "preview" or not req.manifest, "清单不支持单样本预览")
        check = self.cache.latest(self.cache.get(req.benchmark, req.protocol, "quick", True, req))
        if action not in check.capabilities:
            unavailable(check)
        if (
            action == "preview"
            and req.episodes is None
            and "episodes" in registry.protocol(req.benchmark, req.protocol).selectors
        ):
            req = replace(req, episodes=1)
        return self.plan(req), check

    def preview(self, request, *, background=False):
        plan, _ = self._ready(request, "preview")
        require(
            plan.expected == 1 and not plan.request.question_type and not plan.request.all,
            "预览仅支持一个样本",
        )

        def preview(job):
            result = job.worker()
            return Preview(**{**result, "content": tuple(result["content"])})

        job = self.jobs.submit("preview", plan.request, preview)
        return dict(job.state) if background else self.jobs.wait(job)

    def _start(self, request):
        plan, check = self._ready(request, "run")
        return self.jobs.submit(
            "run",
            plan.request,
            lambda job: job.worker(),
            plan=plan,
            original=request,
            check=check,
        )

    def submit(self, request):
        return dict(self._start(request).state)

    def run(
        self,
        request,
        *,
        dry_run=False,
        on_submit=None,
        execution=None,
        prepared=None,
        on_progress=None,
    ):
        if execution is not None:
            from .distributed import run_distributed, validate_execution

            validate_execution(execution)
            if not dry_run and (
                execution.nnodes > 1
                or execution.workers_per_node > 1
                or execution.run_key
                or execution.run_id
            ):
                plan, check = prepared or self._ready(request, "run")
                return run_distributed(
                    self,
                    plan,
                    check,
                    request,
                    execution,
                    on_submit=on_submit,
                    on_progress=on_progress,
                )
        if dry_run:
            return prepared[0] if prepared else self.plan(request)
        job = self._start(request)
        if on_submit:
            on_submit(job.id)
        return self.jobs.wait(job)

    def suite(self, collection_id, *, overrides=None, dry_run=False, execution=None):
        from .collections import collection_requests
        from .distributed import validate_execution

        options = execution or ExecutionOptions()
        validate_execution(options)
        overrides = dict(overrides or {})
        require(
            overrides.keys() <= (COMMON | RECORDING.keys()) - {"benchmark", "protocol", "all"},
            "收录组覆盖字段无效",
        )
        # Standalone VQA defaults to mock. A suite must use one registered model throughout.
        if not overrides.get("model"):
            default_model = next(iter(models()), None)
            require(default_model, "请在 WM_BENCHMARK_MODELS 注册评测模型")
            overrides["model"] = default_model
        requests = [
            ({**preset, **overrides}, "fail", None) for preset in collection_requests(collection_id)
        ]
        return self._run_items(collection_id, requests, options, dry_run)

    def run_recipe(self, items, *, dry_run=False, execution=None, continue_on_error: bool = False):
        """Preflight the entire recipe before running the first item in declaration order."""
        from .distributed import validate_execution
        from .recipe_summary import publication

        options = recipe_layout.with_run_key(execution or ExecutionOptions())
        validate_execution(options)
        require(items, "benchmarks 不能为空")
        resolved = [
            ({**request, **resolve_recording(request)}, policy) for request, policy in items
        ]
        with publication(resolved, options, dry_run) as report:
            prepared = self._preflight(resolved, options, dry_run)
            result = self._run_items(None, prepared, options, dry_run, report, continue_on_error=continue_on_error)
            if options.layout == "named":
                result.update(name=options.name, iter=options.iter)
            result["recording"] = {k: resolved[0][0][k] for k in RECORDING}
            return result

    def _preflight(self, items, options, dry_run):
        from .distributed import recipe_consensus

        prepared = []
        for request, policy in items:
            require(policy in ("fail", "skip"), "on_unavailable 必须为 fail 或 skip")
            try:
                ready = self._ready(request, "run")
            except BenchmarkError as exc:
                ready = exc
            prepared.append((request, policy, ready))

        if not dry_run:
            recipe_consensus(
                options,
                [
                    (request, policy, ready.code if isinstance(ready, BenchmarkError) else "ready")
                    for request, policy, ready in prepared
                ],
            )
        for i, (request, policy, ready) in enumerate(prepared):
            if isinstance(ready, BenchmarkError):
                if ready.code == "BENCHMARK_UNAVAILABLE" and (dry_run or policy == "skip"):
                    continue
                ready.details.update(item=i, request=request)
                raise ready
        return prepared

    def _run_items(self, collection_id, requests, options, dry_run, report=None, *, continue_on_error: bool = False):
        from .distributed import resolve_run_id

        key = options.run_id or options.run_key or uuid.uuid4().hex
        namespace = recipe_layout.namespace(options, key) if options.layout == "named" else key
        items = []
        first_error = None
        for i, (request, _, ready) in enumerate(requests):
            child = f"{namespace}/{i}-{request['benchmark']}-{request['protocol']}-{request.get('config', '')}"
            item = {"request": request, "run_key": child}
            child_options = replace(options, run_id=None, run_key=child)
            if isinstance(ready, BenchmarkError):
                item.update(
                    status="unavailable" if dry_run else "skipped", failure=ready.response()
                )
                if report:
                    report.finish_item(i, item)
                items.append(item)
                continue
            try:
                kwargs = {"prepared": ready} if ready is not None else {}
                if report:
                    plan = ready[0]
                    report.start(i, plan.expected, resolve_run_id(plan, child_options))
                    kwargs["on_progress"] = report.progress
                value = self.run(request, dry_run=dry_run, execution=child_options, **kwargs)
            except BenchmarkError as error:
                if dry_run:
                    item.update(status="unavailable", failure=error.response())
                else:
                    error.details.update(collection=collection_id, item=i, request=request)
                    if not continue_on_error:
                        raise
                    item.update(status="failed", failure=error.response())
                    first_error = first_error or error
            else:
                if dry_run:
                    item.update(status="planned", plan=value)
                else:
                    item.update(status=value["status"], summary=value)
            if report:
                report.finish_item(i, item)
            items.append(item)
        if first_error is not None:
            # Let publication commit the failed recipe after every row has been finalized.
            raise first_error
        return {
            "collection": collection_id,
            "run_key": key,
            "status": "dry_run" if dry_run else "completed",
            "items": items,
        }

    def status(self, job_id):
        return self.jobs.status(job_id)

    def cancel(self, job_id):
        return self.jobs.cancel(job_id)

    def results(
        self,
        benchmark=None,
        protocol=None,
        execution_mode=None,
        budget_profile=None,
        tool_profile=None,
        manifest=None,
        config=None,
    ):
        if config is not None:
            require(
                any(
                    config in p.configs
                    for spec in registry.SPECS
                    if benchmark in (None, spec.id)
                    for p in spec.protocols
                    if protocol in (None, p.id)
                ),
                "未知配置",
            )
        if manifest is not None:
            preset = manifests.spec(manifest)
            require(
                benchmark in (None, preset.benchmark) and protocol in (None, preset.protocol),
                "manifest 与协议不匹配",
            )
        if benchmark is not None:
            registry.spec(benchmark)
            if protocol is not None:
                registry.protocol(benchmark, protocol)
        require(execution_mode is None or execution_mode in TOOL_PROFILES, "未知执行模式")
        return results.history(
            benchmark,
            protocol=protocol,
            execution_mode=execution_mode,
            budget_profile=budget_profile,
            tool_profile=tool_profile,
            manifest=manifest,
            config=config,
        )

    def compare(self, baseline, treatment, distilled=None):
        from .comparison import compare

        return compare(baseline, treatment, distilled)

    def comparison(self, id):
        from .comparison import load

        return load(id)

    def result(self, run_id):
        return results.detail(run_id)
