"""Process-group lifecycle, shared resource locks and cancellable foreground waits."""

import atexit
import os
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from wmllm.paths import current_paths, use_paths

from . import recording, registry, results
from .availability import ROOT, config_fingerprint, worker_environment
from .types import BenchmarkError, wire

ACTIVE = ("queued", "running")


def resource_name(req):
    return (
        "simulation"
        if registry.protocol(req.benchmark, req.protocol).kind == "simulation"
        else req.benchmark
    )


def resource_lock(resource):
    owner = os.getuid() if os.name == "posix" else "local"
    base = Path(tempfile.gettempdir()) / f"wmllm-benchmarks-{owner}"
    base.mkdir(mode=0o700, exist_ok=True)
    return file_lock(base / resource)


def file_lock(path):
    lock = path.open("a")
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError) as exc:
        lock.close()
        raise BenchmarkError("资源已在使用，请等待或取消当前作业", "RESOURCE_BUSY", 409) from exc
    return lock


@contextmanager
def commit_lock(key, *, root=None):
    """Short-lived exclusive lock serializing final result publication with external cancel."""
    locks = (results.root() if root is None else root) / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    lock = (locks / f"{key}.commit.lock").open("a")
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        lock.close()


def stop(process, *, own_group=True):
    if os.name == "nt" or not own_group:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
        process.wait()
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


class Job:
    def __init__(self, operation, req, plan):
        self.paths = current_paths()
        self.id = uuid.uuid4().hex
        self.state = {
            "job_id": self.id,
            "status": "queued",
            "operation": operation,
            "benchmark": req.benchmark,
            "config": req.config,
            "manifest": req.manifest,
            "protocol": req.protocol,
            "execution_mode": req.execution_mode,
            "tool_profile": req.tool_profile,
            "budget_profile": req.budget_profile,
        }
        self.files = results.RunFiles(results.root() / req.benchmark / self.id) if plan else None
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.plan = plan
        self.req = req
        self.signature = config_fingerprint(req)
        self.error = None
        self.value = None

    def publish(self, status, **updates):
        state = {**self.state, **updates, "status": status}
        if self.files:
            self.files.update(state)
        self.state = state

    def shutdown(self):
        self.cancel.set()
        self.done.wait(4)

    def monitor(self, process):
        deadline = time.monotonic() + self.req.timeout
        completed = offset = 0
        while True:
            if self.cancel.is_set() or (self.files and (self.files.path / "cancel").exists()):
                raise BenchmarkError("作业已取消", "CANCELLED", 409)
            if time.monotonic() >= deadline:
                raise BenchmarkError("作业超时", "TIMEOUT", 504)
            if process.poll() is not None:
                return
            if self.files:
                with (self.files.path / "samples.jsonl").open("rb") as stream:
                    stream.seek(offset)
                    data = stream.read()
                    offset += len(data)
                count = completed + data.count(b"\n")
                if count != completed:
                    completed = count
                    self.publish(
                        "running", progress={"completed": count, "expected": self.plan.expected}
                    )
            self.cancel.wait(0.2)

    def worker(self, level=None):
        data = {"request": wire(self.req), "operation": self.state["operation"], "level": level}
        if self.files:
            data.update(
                selection=self.plan.selection,
                directory=str(self.files.path),
                fingerprint=self.plan.fingerprint,
            )
        with use_paths(self.paths):
            return launch_worker(self.req, data, self.files, self.monitor)


def launch_worker(req, data, files, monitor, overrides=None):
    """Use the adapter's interpreter and process group for both jobs and shards."""
    module = registry.adapter(req.benchmark)
    executable = (
        module.protocol_interpreter(req.protocol)
        if hasattr(module, "protocol_interpreter")
        else module.interpreter()
    )
    env = worker_environment()
    if overrides and "WM_WORKER_SLOT" in overrides:
        env["WM_WORKER_SLOT"] = overrides["WM_WORKER_SLOT"]
    if hasattr(module, "worker_env"):
        module.worker_env(req.protocol, env)
    env.update(overrides or {})
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        results.atomic(base / "input.json", data)
        log = (files.upstream if files else base) / "worker.log"
        # A training round owns a dedicated group. Its timeout must reach every renderer,
        # even if the recipe supervisor itself hangs or dies before cleaning up workers.
        own_group = os.getenv("WM_BENCHMARK_SUPERVISOR_GROUP") != "1"
        with log.open("wb") as stream:
            process = subprocess.Popen(
                [str(executable), "-u", "-m", "wmllm.eval.benchmarks.worker", tmp],
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=own_group,
            )
            try:
                monitor(process)
            finally:
                stop(process, own_group=own_group)
        if process.returncode != 0 or not (base / "output.json").exists():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 500))
                tail = stream.read().decode(errors="replace")
            raise BenchmarkError(
                f"运行时退出 ({process.returncode}) {tail}",
                "WORKER_EXIT",
                500,
                returncode=process.returncode,
            )
        output = results.read(base / "output.json")
        if "error" in output:
            raise BenchmarkError(
                output.pop("error"), output.pop("code"), output.pop("http_status"), **output
            )
        return output["value"]


class JobManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}

    def active(self):
        with self.lock:
            return any(not job.done.is_set() for job in self.jobs.values())

    def checking(self, benchmark, protocol, request=None):
        if request is None:
            from .types import RunRequest

            request = RunRequest(
                benchmark,
                protocol,
                budget_profile=registry.protocol(benchmark, protocol).budgets[0],
            )
        signature = config_fingerprint(request)
        with self.lock:
            return any(
                not job.done.is_set()
                and job.state["operation"] == "check"
                and job.req.benchmark == benchmark
                and job.req.protocol == protocol
                and job.req.execution_mode == request.execution_mode
                and job.signature == signature
                for job in self.jobs.values()
            )

    def submit(self, operation, req, callback, *, plan=None, original=None, check=None):
        job = Job(operation, req, plan)
        if operation == "check" and check:
            job.signature = check.config_fingerprint
        resource = resource_lock(resource_name(req))
        try:
            if job.files:
                job.files.start(original, plan, check)
                job.publish("queued", progress={"completed": 0, "expected": plan.expected})
            with self.lock:
                finished = [k for k, j in self.jobs.items() if j.done.is_set()]
                for key in finished[:-8]:
                    self.jobs.pop(key)
                self.jobs[job.id] = job
            thread = threading.Thread(
                target=use_paths(job.paths)(self._execute),
                args=(job, callback, resource),
                daemon=True,
            )
            atexit.register(job.shutdown)
            thread.start()
        except BaseException:
            atexit.unregister(job.shutdown)
            resource.close()
            job.done.set()
            raise
        return job

    @staticmethod
    def _execute(job, callback, resource):
        try:
            try:
                job.publish("running")
                value = callback(job)
                if job.files:
                    rows = job.files.validate_samples(job.plan)
                    recording.validate_artifacts(job.req, job.files.upstream, rows)
                if job.cancel.is_set():
                    raise BenchmarkError("作业已取消", "CANCELLED", 409)
                if job.files and not job.req.save_logs:
                    (job.files.upstream / "worker.log").unlink(missing_ok=True)
                status = "completed"
            except Exception as exc:  # noqa: BLE001 - jobs must finish even if a worker dies
                job.error = (
                    exc
                    if isinstance(exc, BenchmarkError)
                    else BenchmarkError(str(exc), "EXECUTION_FAILED", 500)
                )
                status = "cancelled" if job.error.code == "CANCELLED" else "failed"
                value = None
            if job.files:
                value = job.files.finish(job.plan, status)
                job.state["progress"] = {
                    "completed": value["completed"],
                    "expected": value["expected"],
                }
            job.value = value
            job.publish(
                status, result=wire(value), failure=job.error.response() if job.error else None
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            job.error = BenchmarkError(str(exc), "STORAGE_ERROR", 500)
            job.state = {**job.state, "status": "failed", "failure": job.error.response()}
        finally:
            resource.close()
            job.done.set()
            atexit.unregister(job.shutdown)

    def wait(self, job):
        try:
            job.done.wait()
        except KeyboardInterrupt:
            job.cancel.set()
            job.done.wait()
            raise
        if job.error:
            raise job.error
        return job.value

    def status(self, key):
        with self.lock:
            if key in self.jobs:
                return dict(self.jobs[key].state)
        return results.read(results.lookup(key).path / "status.json")

    def cancel(self, key):
        with self.lock:
            if key in self.jobs:
                job = self.jobs[key]
                state = dict(job.state)
                if state["status"] in ACTIVE:
                    job.cancel.set()
                    state["cancellation_requested"] = True
                return state
        path = results.lookup(key).path
        with commit_lock(key):
            state = results.read(path / "status.json")
            if state["status"] in ACTIVE:
                results.atomic(path / "cancel", True)
                state["cancellation_requested"] = True
        return state
