"""Shared-filesystem benchmark DP. Only the supervisor on rank zero publishes results."""

import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from wmllm.paths import current_paths, use_paths

from . import execution, recipe_layout, recording, registry, results
from .availability import digest
from .models import enable_thinking
from .types import BenchmarkError, ExecutionOptions, WorkUnit, require, wire


def validate_execution(options: ExecutionOptions):
    require(options.layout in ("named", "legacy"), "layout 必须为 named 或 legacy")
    for key, minimum in (
        ("nnodes", 1),
        ("workers_per_node", 1),
        ("node_rank", 0),
        ("min_free_gpu_mb", 0),
    ):
        value = getattr(options, key)
        require(type(value) is int and value >= minimum, f"{key} 无效")
    require(options.node_rank < options.nnodes, "node_rank 必须小于 nnodes")
    require(
        options.batch_index is None or (type(options.batch_index) is int and options.batch_index >= 0),
        "batch_index 无效",
    )
    for key in ("stagger_seconds", "poll_interval", "node_timeout"):
        value = getattr(options, key)
        require(
            type(value) in (float, int)
            and math.isfinite(value)
            and (value >= 0 if key == "stagger_seconds" else value > 0),
            f"{key} 无效",
        )
    if options.run_id is not None:
        require(
            isinstance(options.run_id, str) and re.fullmatch("[a-f0-9]{32}", options.run_id),
            "run_id 无效",
        )
    if options.run_key is not None:
        require(isinstance(options.run_key, str) and options.run_key.strip(), "run_key 无效")
    if options.attempt_id is not None:
        require(_safe_name(options.attempt_id), "attempt_id 无效")
    require(
        options.nnodes == 1 or options.run_key or options.run_id, "多节点需要共享 run_key 或 run_id"
    )
    require(
        isinstance(options.checkpoint_identity, str) and isinstance(options.serving_signature, str),
        "执行身份无效",
    )
    require(type(options.resume) is bool, "resume 无效")
    for key in ("gpus", "endpoints"):
        values = getattr(options, key)
        require(
            isinstance(values, tuple) and all(isinstance(v, str) and v.strip() for v in values),
            f"{key} 无效",
        )
    if options.gpu_endpoints is not None:
        require(
            isinstance(options.gpu_endpoints, dict)
            and all(
                isinstance(k, str) and k and isinstance(v, str) and v.strip()
                for k, v in options.gpu_endpoints.items()
            ),
            "gpu_endpoints 无效",
        )


def _safe_name(name):
    return isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}", name)


def _sha(value):
    return hashlib.sha256(
        json.dumps(wire(value), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def resolve_run_id(plan, options):
    validate_execution(options)
    if options.run_id:
        return options.run_id
    if not options.run_key:
        return uuid.uuid4().hex
    r = plan.request
    return _sha(
        (
            options.run_key,
            r.benchmark,
            r.protocol,
            *((r.model_protocol,) if r.model_protocol != "native" else ()),
            r.config,
            r.manifest,
            r.execution_mode,
            r.budget_profile,
            r.tool_profile,
        )
    )[:32]


def execution_digest(plan, options):
    request = wire(plan.request)
    del request["timeout"], request["save_logs"]
    if not recording.supports_recording(plan.request):
        del request["save_videos"]
        if plan.request.execution_mode == "native":
            del request["save_trajectories"]
    signature = options.serving_signature
    if (thinking := enable_thinking()) is not None:
        signature = (signature, thinking)
    return _sha(
        (
            request,
            plan.version,
            plan.evaluator,
            plan.fingerprint,
            plan.selection,
            plan.manifest_digest,
            options.checkpoint_identity,
            signature,
        )
    )


def recipe_consensus(options, decisions):
    """Require a fresh vote from each node before anyone can skip or run a benchmark."""
    if options.nnodes == 1:
        return
    key = options.run_id or options.run_key
    # A generated key changes with the labels. Meet at the shared launcher
    # rendezvous so disagreement is a PLAN_CHANGED vote, not a barrier timeout.
    if options.auto_run_key:
        key = ("auto", os.getenv("MASTER_ADDR"), os.getenv("MASTER_PORT"), options.attempt_id)
        if options.batch_index is not None:
            key += (options.batch_index,)
    vote = {
        "decisions": _sha(
            (options.layout, options.name, options.iter, options.checkpoint_identity, decisions)
        ),
        "availability": [status for _, _, status in decisions],
    }
    _rendezvous(options, key, vote)


def batch_barrier(options, phase, *, plan_digest=None, session=None, rc=0):
    """Return a fresh batch session at plan time, or the first failing rank's exit code."""
    require(phase in ("plan", "finish"), "批次阶段无效")
    if options.nnodes == 1:
        return None if phase == "plan" else rc
    if phase == "plan":
        require(plan_digest, "缺少批次计划摘要")
        key = ("batch", os.getenv("MASTER_ADDR"), os.getenv("MASTER_PORT"))
        peers = _rendezvous(options, key, {"decisions": plan_digest})
        return peers[0]["id"]
    require(_safe_name(session) and options.batch_index is not None, "缺少批次会话或轮次")
    key = ("finish", session, options.batch_index)
    peers = _rendezvous(options, key, {"decisions": "finish", "rc": rc})
    return next((peer["rc"] for peer in peers if peer["rc"]), 0)


def _rendezvous(options, key, vote):
    root = results.root() / ".distributed" / "recipes" / _sha(key)
    root.mkdir(parents=True, exist_ok=True)
    rank = options.node_rank
    vote = dict(vote, id=uuid.uuid4().hex)
    marker = root / "generation.json"
    deadline = time.monotonic() + options.node_timeout
    with execution.file_lock(root / f"rank_{rank}.lock"):
        if rank == 0:
            results.atomic(marker, vote["id"])
        # A late follower may see a previous attempt, even one whose leader died.
        # Rejoin on generation changes and accept only a result containing our nonce.
        joined = None
        while time.monotonic() < deadline:
            if marker.exists():
                generation = results.read(marker)
                require(_safe_name(generation), "无效的评测预检编号")
                if joined != generation:
                    joined = generation
                    folder = root / generation
                    folder.mkdir(exist_ok=True)
                    votes = [folder / f"{i}.json" for i in range(options.nnodes)]
                    decision = folder / "result.json"
                    if not decision.exists():
                        results.atomic(votes[rank], vote)
                if rank == 0 and all(path.exists() for path in votes):
                    results.atomic(decision, [results.read(path) for path in votes])
                if decision.exists():
                    peers = results.read(decision)
                    if rank < len(peers) and peers[rank] == vote:
                        if len(peers) != options.nnodes or any(
                            peer["decisions"] != vote["decisions"] for peer in peers
                        ):
                            raise BenchmarkError(
                                "节点间评测配置或评测集可用性不一致",
                                "PLAN_CHANGED",
                                409,
                                availability_by_rank=[peer.get("availability", []) for peer in peers],
                            )
                        return peers
            time.sleep(min(options.poll_interval, options.node_timeout / 4))
    raise BenchmarkError("等待各节点评测预检超时", "NODE_TIMEOUT", 504)


def selection_units(plan, *, expected=1):
    for i, key in enumerate(plan.selection):
        yield WorkUnit(
            f"unit_{i:06d}",
            i,
            plan.selection if plan.request.manifest else (key,),
            (i,),
            weight=expected,
            expected=expected,
        )


def episode_units(plan):
    count = plan.request.episodes or 1
    for index, key in enumerate(plan.selection):
        for episode in range(count):
            i = index * count + episode
            yield WorkUnit(f"unit_{i:06d}", i, (key,), (i,), (episode,))


def vqa_units(plan):
    return chunk_units(plan, "WM_BENCHMARK_VQA_SHARD_SIZE", 32)


def chunk_units(plan, variable, default_size):
    size = os.getenv(variable, str(default_size))
    require(re.fullmatch("[1-9][0-9]*", size), f"{variable} 无效")
    size = int(size)
    for i, start in enumerate(range(0, len(plan.selection), size)):
        selection = plan.selection[start : start + size]
        count = len(selection)
        yield WorkUnit(
            f"unit_{i:06d}",
            i,
            selection,
            tuple(range(start, start + count)),
            weight=count,
            expected=count,
        )


def expand_units(plan):
    adapter = registry.adapter(plan.request.benchmark)
    default = vqa_units if plan.kind == "vqa" else selection_units
    units = sorted(getattr(adapter, "work_units", default)(plan), key=lambda u: u.ordinal)
    require(units and sum(u.expected for u in units) == plan.expected, "分片样本数与执行计划不一致")
    require(len({u.unit_id for u in units}) == len(units), "分片 ID 重复")
    for i, u in enumerate(units):
        require(
            _safe_name(u.unit_id)
            and u.ordinal == i
            and u.expected > 0
            and math.isfinite(u.weight)
            and u.weight > 0,
            "无效分片",
        )
    return units


def assign_nodes(units, nnodes):
    require(type(nnodes) is int and nnodes > 0, "nnodes 无效")
    nodes = {rank: [] for rank in range(nnodes)}
    loads = [0.0] * nnodes
    for unit in sorted(units, key=lambda u: (-u.weight, u.ordinal)):
        rank = min(nodes, key=loads.__getitem__)
        nodes[rank].append(unit)
        loads[rank] += unit.weight
    return nodes


def _slot_environment(options, slot):
    env = {"WM_WORKER_SLOT": str(slot)}
    gpu = options.gpus[slot % len(options.gpus)] if options.gpus else None
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    endpoint = (options.gpu_endpoints or {}).get(gpu)
    if not endpoint and options.endpoints:
        endpoint = options.endpoints[slot % len(options.endpoints)]
    if endpoint:
        env["WM_BENCHMARK_BASE_URL"] = endpoint
    return env


_GPU_CHECK_LOCK = threading.Lock()
_GPU_RETRY_MULTIPLIERS = (1.0, 2.0, 4.0, 8.0, 8.0, 8.0)


def _is_signal_exit(returncode):
    return isinstance(returncode, int) and (returncode < 0 or returncode >= 128)


def _sleep_or_abort(seconds, wait):
    if wait is not None:
        if wait(seconds):
            raise _Aborted
    else:
        time.sleep(seconds)


def _wait_for_endpoint_recovery(env, *, interval=2.0, wait=None):
    base_url = env.get("WM_BENCHMARK_BASE_URL") or os.getenv("WM_BENCHMARK_BASE_URL")
    timeout = float(env.get("WM_BENCHMARK_ENDPOINT_RECOVERY_TIMEOUT")
                    or os.getenv("WM_BENCHMARK_ENDPOINT_RECOVERY_TIMEOUT", "300.0"))
    if not base_url or not base_url.startswith(("http://", "https://")) or timeout <= 0:
        return False
    root_url = base_url.rstrip("/")
    probes = (root_url.removesuffix("/v1") + "/health", root_url + "/models")
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for probe in probes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                with opener.open(probe, timeout=min(5.0, remaining)) as response:
                    if response.status < 500:
                        return True
            except HTTPError as error:
                error.close()
                if error.code < 500:
                    return True
            except OSError:
                pass
        _sleep_or_abort(min(interval, max(0.05, deadline - time.monotonic())), wait)
    return False


def _check_gpu(env, minimum, *, interval=1.0, wait=None):
    if not minimum:
        return
    gpu = (env.get("CUDA_VISIBLE_DEVICES") or os.getenv("CUDA_VISIBLE_DEVICES", "0")).split(",")[0].strip()
    step = max(0.01, float(interval))
    for idx in range(len(_GPU_RETRY_MULTIPLIERS) + 1):
        try:
            with _GPU_CHECK_LOCK:
                value = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        gpu,
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    stdin=subprocess.DEVNULL,
                    text=True,
                    timeout=30,
                )
            lines = [line.strip() for line in str(value).splitlines() if line.strip()]
            if not lines:
                raise ValueError("empty nvidia-smi output")
            free = int(lines[0])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if isinstance(exc, FileNotFoundError) or idx == len(_GPU_RETRY_MULTIPLIERS):
                raise BenchmarkError(
                    f"无法检查 GPU {gpu} ({type(exc).__name__})", "GPU_UNAVAILABLE", 503
                ) from exc
            _sleep_or_abort(_GPU_RETRY_MULTIPLIERS[idx] * step, wait)
            continue
        if free >= minimum:
            return
        if idx == len(_GPU_RETRY_MULTIPLIERS):
            raise BenchmarkError(
                f"GPU {gpu} 空闲显存不足 ({free} < {minimum} MB)", "GPU_UNAVAILABLE", 503
            )
        _sleep_or_abort(_GPU_RETRY_MULTIPLIERS[idx] * step, wait)


def _metadata(path, unit, identity, req):
    samples = path / "samples.jsonl"
    require(not path.is_symlink() and not samples.is_symlink(), "分片中禁止符号链接")
    with samples.open("rb") as stream:
        rows = [json.loads(line) for line in stream]
    ids = {row["id"] for row in rows}
    if len(rows) != unit.expected or len(ids) != len(rows):
        raise BenchmarkError(f"分片样本不完整: {unit.unit_id}", "INCOMPLETE", 500)
    upstream = path / "upstream"
    require(not upstream.is_symlink(), "分片中禁止符号链接")
    files = {}
    for file in upstream.rglob("*"):
        require(not file.is_symlink(), "分片中禁止符号链接")
        if file.is_file():
            files[file.relative_to(upstream).as_posix()] = digest(file)
    recording.validate_artifacts(req, upstream, rows)
    return {
        "unit_id": unit.unit_id,
        "ordinal": unit.ordinal,
        "execution_digest": identity,
        "unit_digest": _sha(unit),
        "expected": unit.expected,
        "sample_count": len(rows),
        "samples_sha256": digest(samples),
        "upstream_files": files,
        "environment_sha256": digest(path / "environment.json"),
    }


def _valid(path, unit, identity, req):
    try:
        done = results.read(path / "done.json")
        return done == _metadata(path, unit, identity, req)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _failure(error):
    return dict(error.response(), http_status=error.status)


def _raise_failure(failure):
    details = dict(failure)
    raise BenchmarkError(
        details.pop("error"), details.pop("code"), details.pop("http_status"), **details
    )


def _raise_walk_error(exc):
    raise exc


def _require_no_symlink(path, *, stop=None):
    current = path
    while True:
        require(not current.is_symlink(), "发布目录禁止符号链接")
        if stop is not None and current == stop:
            break
        if current.parent == current or stop is None:
            break
        current = current.parent


def _clear_dir(path, *, first_unlink=(), boundary=None):
    _require_no_symlink(path, stop=boundary)
    if not path.exists():
        return
    require(path.is_dir(), "发布目标不是目录")
    for rel in first_unlink:
        entry = path / rel
        if entry.is_symlink() or entry.is_file():
            entry.unlink(missing_ok=True)
    for entry in path.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            entry.unlink(missing_ok=True)
        else:
            shutil.rmtree(entry)


def _publish_tree(
    src,
    dst,
    *,
    commit_last=(),
    skip=(),
    clear=True,
    before_commit=None,
    on_mutate=None,
    recorded=None,
    boundary=None,
):
    """Publish a staged directory without non-empty directory renames (cloud NFS safe)."""
    require(not src.is_symlink() and src.is_dir(), "发布源目录无效")
    _require_no_symlink(dst, stop=boundary)
    if dst.exists():
        require(dst.is_dir(), "发布目标不是目录")
    commit = tuple(Path(item) for item in commit_last)
    commit_set = set(commit)
    skip_set = {Path(item) for item in skip}
    dirs, regular, staged_commits = [], [], {}
    for current, dirnames, filenames in os.walk(src, followlinks=False, onerror=_raise_walk_error):
        base = Path(current)
        rel_base = base.relative_to(src)
        for name in sorted(dirnames):
            child = base / name
            require(not child.is_symlink(), "分片中禁止符号链接")
            dirs.append(rel_base / name)
        for name in sorted(filenames):
            child = base / name
            require(not child.is_symlink() and child.is_file(), "分片中禁止符号链接或非常规文件")
            rel = rel_base / name
            if rel in skip_set:
                continue
            if rel in commit_set:
                staged_commits[rel] = child
            else:
                regular.append((child, rel))
    for rel in commit:
        require(rel in staged_commits, f"缺少必需提交文件: {rel}")

    if on_mutate:
        on_mutate()
    if clear:
        _clear_dir(dst, first_unlink=commit, boundary=boundary)
    dst.mkdir(parents=True, exist_ok=True)
    tracked = set()
    for rel in dirs:
        target_dir = dst / rel
        require(not target_dir.is_symlink(), "发布目录禁止符号链接")
        target_dir.mkdir(parents=True, exist_ok=True)
        if recorded is not None and rel.parts[0] not in tracked:
            tracked.add(rel.parts[0])
            recorded.append(Path(rel.parts[0]))
    for child, rel in regular:
        target_file = dst / rel
        require(not target_file.is_symlink(), "发布目录禁止符号链接")
        child.replace(target_file)
        if recorded is not None and rel.parts[0] not in tracked:
            tracked.add(rel.parts[0])
            recorded.append(Path(rel.parts[0]))
    if before_commit:
        before_commit()
    for rel in commit:
        target_file = dst / rel
        require(not target_file.is_symlink(), "发布目录禁止符号链接")
        staged_commits[rel].replace(target_file)


class _Aborted(Exception):
    pass


class _Supervisor:
    def __init__(self, plan, options, on_progress=None):
        self.paths = current_paths()
        self.started = time.time()
        self.plan = plan
        self.options = options
        self.rank = options.node_rank
        self.run_id = resolve_run_id(plan, options)
        self.base = results.root() / ".distributed" / self.run_id
        self.output = results.root() / plan.request.benchmark / self.run_id
        self.marker = self.base / "execution.json"
        self.units = expand_units(plan)
        self.local = assign_nodes(self.units, options.nnodes)[self.rank]
        self.identity = execution_digest(plan, options)
        self.contract = {
            "benchmark": plan.request.benchmark,
            "execution_digest": self.identity,
            "recording": plan.request.recording,
            "nnodes": options.nnodes,
            "units_digest": _sha([_sha(u) for u in self.units]),
        }
        self.interval = min(options.poll_interval, options.node_timeout / 4)
        self.abort = threading.Event()
        self.finished = threading.Event()
        self.status = "running"
        self.completed = 0
        self.completed_samples = 0
        self.peer_samples = {}
        self.on_progress = on_progress if self.rank == 0 else None
        self.error = None
        self.beat_lock = threading.Lock()

    def _join(self):
        if self.options.layout == "named":
            recipe_layout.check_identity(recipe_layout.named_dir(self.options), self.options)
        # The leader publishes a fresh generation on every retry. Completed attempts
        # never satisfy a new barrier, even if topology and run key are unchanged.
        marker = self.marker
        if self.rank == 0:
            previous = results.read(marker) if marker.exists() else None
            if previous:
                require(_safe_name(previous["attempt_id"]), "无效 attempt_id")
                require(
                    previous["benchmark"] == self.plan.request.benchmark, "run_id 已绑定其他基准"
                )
                last = self.base / "attempts" / previous["attempt_id"] / "completion.json"
                if last.exists() and results.read(last)["status"] == "cancelled":
                    (self.base / "cancel").unlink(missing_ok=True)
            attempt_id = self.options.attempt_id or uuid.uuid4().hex
            attempt = self.base / "attempts" / attempt_id
            require(not attempt.exists(), "attempt_id 已使用")
            (attempt / "nodes").mkdir(parents=True)
            for name in ("shards", "tmp"):
                (self.base / name).mkdir(exist_ok=True)
            _require_no_symlink(self.output, stop=results.root())
            if self.output.exists():
                require(previous, "run_id 已存在")
                _clear_dir(self.output, first_unlink=("summary.json",), boundary=results.root())
            else:
                self.output.mkdir(parents=True)
            results.atomic(
                self.output / "status.json",
                {
                    "job_id": self.run_id,
                    "operation": "run",
                    "benchmark": self.plan.request.benchmark,
                    "protocol": self.plan.request.protocol,
                    "status": "running",
                },
            )
            results.atomic(marker, dict(self.contract, attempt_id=attempt_id))
            return attempt, self.contract

        while time.time() - self.started < self.options.node_timeout:
            if marker.exists():
                contract = results.read(marker)
                attempt_id = contract.pop("attempt_id")
                require(_safe_name(attempt_id), "无效 attempt_id")
                attempt = self.base / "attempts" / attempt_id
                completion = attempt / "completion.json"
                if not self.options.attempt_id or self.options.attempt_id == attempt_id:
                    if completion.exists():
                        terminal = results.read(completion)
                        if "failure" in terminal and (
                            self.options.attempt_id or terminal["updated_at"] >= self.started
                        ):
                            _raise_failure(terminal["failure"])
                    elif not (attempt / "nodes" / f"rank_{self.rank}.json").exists():
                        # A previous process may have died before writing completion.
                        leader = attempt / "nodes" / "rank_0.json"
                        if (
                            leader.exists()
                            and time.time() - results.read(leader)["updated_at"]
                            <= self.options.node_timeout
                        ):
                            return attempt, contract
            time.sleep(self.interval)
        raise BenchmarkError("等待 rank 0 超时", "NODE_TIMEOUT", 504)

    def _beat(self):
        with self.beat_lock:
            results.atomic(
                self.node,
                {
                    "status": self.status,
                    "updated_at": time.time(),
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "completed_units": self.completed,
                    "completed_samples": self.completed_samples,
                    "total_units": len(self.local),
                    "error": _failure(self.error) if self.error else None,
                },
            )

    def _heartbeat(self):
        try:
            while not self.finished.wait(min(5, self.interval)):
                self._beat()
        except OSError as exc:
            self.error = BenchmarkError(str(exc), "STORAGE_ERROR", 500)
            self.abort.set()

    def _check_generation(self):
        if results.read(self.marker)["attempt_id"] != self.attempt.name:
            raise BenchmarkError("执行轮次已变更", "PLAN_CHANGED", 409)

    def _check(self):
        self._check_generation()
        if self.error:
            raise self.error
        if (self.base / "cancel").exists() or (self.output / "cancel").exists():
            raise BenchmarkError("作业已取消", "CANCELLED", 409)
        done = True
        for rank in range(self.options.nnodes):
            if rank == self.rank:
                continue
            peer = self.attempt / "nodes" / f"rank_{rank}.json"
            state = results.read(peer) if peer.exists() else {}
            self.peer_samples[rank] = state.get("completed_samples", 0)
            if isinstance(state.get("error"), dict):
                _raise_failure(state["error"])
            if state.get("status") in ("failed", "cancelled"):
                raise BenchmarkError(state.get("error") or f"rank {rank} 失败", "PEER_FAILED", 500)
            if time.time() - state.get("updated_at", self.started) > self.options.node_timeout:
                raise BenchmarkError(f"rank {rank} 心跳超时", "NODE_TIMEOUT", 504)
            done &= state.get("status") == "done"
        self._progress()
        return done

    def _progress(self):
        if self.on_progress:
            self.on_progress(self.completed_samples + sum(self.peer_samples.values()))

    def _monitor(self, process):
        deadline = time.monotonic() + self.plan.request.timeout
        while process.poll() is None:
            if time.monotonic() >= deadline:
                raise BenchmarkError("作业超时", "TIMEOUT", 504)
            if self.abort.wait(min(0.2, self.interval)):
                raise BenchmarkError("作业已取消", "CANCELLED", 409)

    def _execute(self, unit, env, target):
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                _check_gpu(
                    env,
                    self.options.min_free_gpu_mb,
                    interval=self.interval,
                    wait=self.abort.wait,
                )
            except _Aborted:
                return
            try:
                return self._execute_once(unit, env, target)
            except BenchmarkError as exc:
                if attempt >= max_attempts or self.abort.is_set():
                    raise
                if exc.code == "WORKER_EXIT" and _is_signal_exit(exc.details.get("returncode")):
                    if self.abort.wait(min(5.0, self.interval * 2 * attempt)):
                        return
                    continue
                if exc.code == "MODEL_UNAVAILABLE":
                    try:
                        if _wait_for_endpoint_recovery(
                            env, interval=min(2.0, max(0.05, self.interval)), wait=self.abort.wait
                        ):
                            continue
                    except _Aborted:
                        return
                raise

    def _execute_once(self, unit, env, target):
        with tempfile.TemporaryDirectory(dir=self.base / "tmp") as tmp:
            path = Path(tmp) / "shard"
            files = results.RunFiles(path)
            files.upstream.mkdir(parents=True)
            results.atomic(path / "environment.json", {})
            data = {
                "request": wire(self.plan.request),
                "operation": "run",
                "selection": unit.selection,
                "fingerprint": self.plan.fingerprint,
                "directory": str(path),
                "unit": wire(unit),
            }
            req = self.plan.request
            log = files.upstream / "worker.log"
            mutated = False
            committed = False

            def rescue_log():
                source = log
                source_stop = Path(tmp)
                try:
                    if mutated and req.save_logs and not source.exists():
                        moved = target / "upstream" / "worker.log"
                        _require_no_symlink(moved, stop=self.base)
                        if moved.is_file():
                            source = moved
                            source_stop = self.base
                    _require_no_symlink(source, stop=source_stop)
                    if source.is_file():
                        errors = self.attempt / "errors" / unit.unit_id
                        _require_no_symlink(errors, stop=self.attempt)
                        errors.mkdir(parents=True, exist_ok=True)
                        source.replace(errors / "worker.log")
                except (OSError, BenchmarkError):
                    pass

            try:
                execution.launch_worker(req, data, files, self._monitor, env)
                if (self.plan.kind == "vqa" or req.benchmark == "track-b") and [
                    row["id"] for row in files.samples
                ] != list(unit.selection):
                    raise BenchmarkError("分片题目或顺序错误", "INCOMPLETE", 500)
                if not req.save_logs:
                    _require_no_symlink(log, stop=Path(tmp))
                    if log.is_file():
                        # Keep diagnostics recoverable until validation and publication succeed.
                        log = log.rename(Path(tmp) / "worker.log")
                results.atomic(path / "done.json", _metadata(path, unit, self.identity, req))
                self._check_generation()
                if self.abort.is_set():
                    raise _Aborted

                def mark_mutated():
                    nonlocal mutated
                    mutated = True

                def ready_to_commit():
                    self._check_generation()
                    if self.abort.is_set():
                        raise _Aborted

                _publish_tree(
                    path,
                    target,
                    commit_last=("done.json",),
                    clear=True,
                    before_commit=ready_to_commit,
                    on_mutate=mark_mutated,
                    boundary=self.base,
                )
                committed = True
            except _Aborted:
                rescue_log()
                return
            except BaseException:
                rescue_log()
                raise
            finally:
                if (
                    mutated
                    and not committed
                    and not target.parent.is_symlink()
                    and not target.is_symlink()
                    and target.is_dir()
                ):
                    done_file = target / "done.json"
                    try:
                        if done_file.is_symlink() or done_file.is_file():
                            done_file.unlink(missing_ok=True)
                    except OSError:
                        pass
                    shutil.rmtree(target, ignore_errors=True)

    def _work(self):
        queue = iter(self.local)
        lock = threading.Lock()

        @use_paths(self.paths)
        def consume(slot):
            env = _slot_environment(self.options, slot)
            if self.abort.wait(slot * self.options.stagger_seconds):
                return
            while not self.abort.is_set():
                with lock:
                    unit = next(queue, None)
                if unit is None:
                    return
                path = self.base / "shards" / unit.unit_id
                if not self.options.resume or not _valid(
                    path, unit, self.identity, self.plan.request
                ):
                    self._execute(unit, env, path)
                if not self.abort.is_set():
                    with lock:
                        self.completed += 1
                        self.completed_samples += unit.expected

        with ThreadPoolExecutor(max_workers=self.options.workers_per_node) as pool:
            count = min(len(self.local), self.options.workers_per_node)
            pending = [pool.submit(consume, i) for i in range(count)]
            try:
                while pending:
                    done, pending = wait(pending, self.interval, return_when=FIRST_EXCEPTION)
                    for future in done:
                        future.result()
                    self._check()
            except BaseException:
                self.abort.set()
                raise
        self.status = "done"
        self._beat()

    def _verified(self):
        last_check = time.monotonic()
        for unit in self.units:
            if time.monotonic() - last_check >= self.interval:
                self._check()
                last_check = time.monotonic()
            path = self.base / "shards" / unit.unit_id
            if not _valid(path, unit, self.identity, self.plan.request):
                raise BenchmarkError(f"分片校验失败: {unit.unit_id}", "INCOMPLETE", 500)
            yield path

    def _reduce(self, original, check):
        while not self._check():
            time.sleep(self.interval)
        with tempfile.TemporaryDirectory(dir=self.base / "tmp") as tmp:
            files = results.RunFiles(Path(tmp) / self.run_id)
            if self.options.layout == "named":
                check = {**wire(check), "checkpoint_identity": self.options.checkpoint_identity}
            summary = files.publish_merged(
                original, self.plan, check, self._verified(), before_finish=self._check
            )
            rollback_status = Path(tmp) / "status-failed.json"
            results.atomic(rollback_status, {"job_id": self.run_id, "status": "failed"})
            completion_src = Path(tmp) / "completion.json"
            results.atomic(
                completion_src,
                {
                    "status": "completed",
                    "exit_code": 0,
                    "summary": summary,
                    "updated_at": time.time(),
                },
            )
            self._check()
            staged = []

            def cleanup_staged(*, reset_status=False):
                try:
                    _require_no_symlink(self.output, stop=results.root())
                except BenchmarkError:
                    return
                if not self.output.is_dir():
                    return
                summary_dst = self.output / "summary.json"
                try:
                    if summary_dst.is_symlink() or summary_dst.is_file():
                        summary_dst.unlink(missing_ok=True)
                except OSError:
                    pass
                for rel in reversed(staged):
                    entry = self.output / rel
                    try:
                        if entry.is_symlink() or entry.is_file():
                            entry.unlink(missing_ok=True)
                        elif entry.is_dir():
                            shutil.rmtree(entry, ignore_errors=True)
                    except OSError:
                        pass
                if reset_status:
                    status_dst = self.output / "status.json"
                    try:
                        if not status_dst.is_symlink() and rollback_status.is_file():
                            # Zero-allocation replace succeeds even under ENOSPC.
                            rollback_status.replace(status_dst)
                    except OSError:
                        pass

            try:
                _publish_tree(
                    files.path,
                    self.output,
                    commit_last=(),
                    skip=("summary.json", "status.json"),
                    clear=False,
                    recorded=staged,
                    boundary=results.root(),
                )
            except BaseException:
                with execution.commit_lock(self.run_id):
                    cleanup_staged()
                raise
            with execution.commit_lock(self.run_id):
                try:
                    self._check()
                    _require_no_symlink(self.output, stop=results.root())
                    summary_src = files.path / "summary.json"
                    status_src = files.path / "status.json"
                    require(
                        summary_src.is_file()
                        and not summary_src.is_symlink()
                        and status_src.is_file()
                        and not status_src.is_symlink(),
                        "缺少必需提交文件",
                    )
                    summary_dst = self.output / "summary.json"
                    status_dst = self.output / "status.json"
                    require(
                        not summary_dst.is_symlink() and not status_dst.is_symlink(),
                        "发布目录禁止符号链接",
                    )
                    summary_src.replace(summary_dst)
                    status_src.replace(status_dst)
                    # Pre-staged zero-allocation replace: completion.json commits LAST so
                    # followers never see completed before summary.json and status.json succeed;
                    # rollback_status.replace resets status.json before unlock even under ENOSPC.
                    completion_src.replace(self.completion)
                except BaseException:
                    cleanup_staged(reset_status=True)
                    raise
        return summary

    def _wait_for_leader(self):
        while not self.completion.exists():
            self._check()
            time.sleep(self.interval)
        terminal = results.read(self.completion)
        if "failure" in terminal:
            _raise_failure(terminal["failure"])
        return terminal["summary"]

    def run(self, original, check, on_submit):
        with use_paths(self.paths):
            return self._run(original, check, on_submit)

    def _run(self, original, check, on_submit):
        self.attempt, contract = self._join()
        self.node = self.attempt / "nodes" / f"rank_{self.rank}.json"
        self.completion = self.attempt / "completion.json"
        self._beat()
        heartbeat = threading.Thread(target=use_paths(self.paths)(self._heartbeat), daemon=True)
        heartbeat.start()
        try:
            if contract != self.contract:
                raise BenchmarkError("节点执行计划或摘要不一致", "PLAN_CHANGED", 409)
            if on_submit:
                on_submit(self.run_id)
            self._check()
            self._work()
            if self.rank == 0:
                return self._reduce(original, check)
            return self._wait_for_leader()
        except BaseException as exc:  # noqa: BLE001 - propagate terminal failures to every rank
            if isinstance(exc, KeyboardInterrupt):
                exc = BenchmarkError("作业已取消", "CANCELLED", 409)
            self.error = (
                exc
                if isinstance(exc, BenchmarkError)
                else BenchmarkError(str(exc), "EXECUTION_FAILED", 500)
            )
            self.status = "cancelled" if self.error.code == "CANCELLED" else "failed"
            if self.rank == 0:
                failure = _failure(self.error)
                try:
                    with execution.commit_lock(self.run_id):
                        _require_no_symlink(self.output, stop=results.root())
                        if self.output.is_dir():
                            summary_dst = self.output / "summary.json"
                            if summary_dst.is_symlink() or summary_dst.is_file():
                                summary_dst.unlink(missing_ok=True)
                            results.atomic(
                                self.output / "status.json",
                                {"job_id": self.run_id, "status": self.status, "failure": failure},
                            )
                except (OSError, BenchmarkError):
                    pass
                try:
                    results.atomic(
                        self.completion,
                        {
                            "status": self.status,
                            "exit_code": 1,
                            "failure": failure,
                            "updated_at": time.time(),
                        },
                    )
                except OSError:
                    pass
            self._progress()
            raise self.error
        finally:
            self.finished.set()
            heartbeat.join()
            self._beat()


def run_distributed(service, plan, check, original, options, *, on_submit=None, on_progress=None):
    supervisor = _Supervisor(plan, options, on_progress)
    with execution.resource_lock(execution.resource_name(plan.request)):
        # Also exclude duplicate ranks on different machines targeting the same run.
        supervisor.base.mkdir(parents=True, exist_ok=True)
        with execution.file_lock(supervisor.base / f"rank_{options.node_rank}.lock"):
            return supervisor.run(original, check, on_submit)
