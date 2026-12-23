"""Subprocess JSON-RPC client & codecs for isolating external simulators from training venvs.

Each simulator runs in its own Python interpreter (e.g., ROBOTWIN_PY_EXECUTABLE)
with strict per-call timeouts and process-group cleanup so a hung physics engine
or renderer never stalls concurrent RL rollouts.
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import threading
import time
from typing import Any

from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    ActionSpace,
    ArmState,
    CameraFrame,
    Observation,
    ParsedCommand,
    StepOutcome,
    TaskSpec,
)


class RpcTimeoutError(TimeoutError):
    """Raised when an isolated simulator worker exceeds its call timeout."""


class RpcProtocolError(RuntimeError):
    """Raised when an isolated simulator worker exits or returns malformed data."""


def serialize_observation(obs: Observation) -> dict[str, Any]:
    return {
        "step_index": obs.step_index,
        "timestamp_s": obs.timestamp_s,
        "control": obs.control,
        "extra": dict(obs.extra),
        "frames": [
            {
                "camera": f.camera,
                "path": f.path,
                "image_base64": f.image_base64,
                "mime_type": f.mime_type,
                "width": f.width,
                "height": f.height,
                "timestamp_s": f.timestamp_s,
            }
            for f in obs.frames
        ],
        "arms": {
            arm: {
                "position_mm": list(st.position_mm),
                "quaternion_xyzw": list(st.quaternion_xyzw),
                "carriage_mm": st.carriage_mm,
                "qpos": None if st.qpos is None else list(st.qpos),
            }
            for arm, st in obs.arms.items()
        },
    }


def deserialize_observation(raw: dict[str, Any]) -> Observation:
    frames = tuple(
        CameraFrame(
            camera=str(frame["camera"]),
            path=frame.get("path"),
            image_base64=frame.get("image_base64"),
            mime_type=str(frame.get("mime_type", "image/jpeg")),
            width=frame.get("width"),
            height=frame.get("height"),
            timestamp_s=frame.get("timestamp_s"),
        )
        for frame in raw["frames"]
    )
    arms = {arm: ArmState.from_dict(state) for arm, state in raw["arms"].items()}
    return Observation(
        step_index=int(raw.get("step_index", 0)),
        frames=frames,
        arms=arms,
        timestamp_s=float(raw.get("timestamp_s", 0.0)),
        control=raw.get("control"),
        extra=dict(raw.get("extra") or {}),
    )


def serialize_action(action: ActionBatch | ActionChunk) -> dict[str, Any]:
    if isinstance(action, ActionChunk):
        out = action.to_dict()
        out["__kind__"] = "ActionChunk"
        if action.batch is not None:
            out["raw_text"] = action.batch.raw_text
        return out
    out = action.to_dict()
    out["__kind__"] = "ActionBatch"
    out["raw_text"] = action.raw_text
    return out


def deserialize_action(raw: dict[str, Any]) -> ActionBatch | ActionChunk:
    def _parse_batch_dict(d: dict[str, Any]) -> ActionBatch:
        steps = tuple(
            {
                str(arm): tuple(
                    ParsedCommand(
                        kind=str(c["kind"]),
                        axis=c.get("axis"),
                        value=float(c["value"]),
                        unit=str(c.get("unit", "")),
                    )
                    for c in cmds
                )
                for arm, cmds in step_obj.items()
            }
            for step_obj in (d.get("steps") or ())
        )
        return ActionBatch(
            raw_text=str(d.get("raw_text", "")),
            progress=d.get("progress"),
            steps=steps,
            reasoning=str(d.get("reasoning", "")),
            protocol_id=str(d.get("protocol_id", "ee_delta_mm_deg_v3")),
            position_unit=str(d.get("position_unit", "mm")),
        )

    if raw.get("__kind__") == "ActionChunk" or "space" in raw:
        batch_raw = raw.get("batch")
        batch = _parse_batch_dict(batch_raw) if isinstance(batch_raw, dict) else None
        if batch is not None and not batch.raw_text and raw.get("raw_text"):
            batch = ActionBatch(
                raw_text=str(raw["raw_text"]),
                progress=batch.progress,
                steps=batch.steps,
                reasoning=batch.reasoning,
                protocol_id=batch.protocol_id,
                position_unit=batch.position_unit,
            )
        return ActionChunk(
            space=ActionSpace(str(raw.get("space", "ee_delta"))),
            batch=batch,
            vectors=tuple(tuple(float(v) for v in row) for row in (raw.get("vectors") or ())),
            arm_targets=tuple(dict(t) for t in (raw.get("arm_targets") or ())),
            progress=raw.get("progress"),
            reasoning=str(raw.get("reasoning", "")),
            raw_text=str(raw.get("raw_text", "")),
            metadata=dict(raw.get("metadata") or {}),
        )
    return _parse_batch_dict(raw)


def serialize_step_outcome(
    outcome: StepOutcome,
    *,
    privileged_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exec_act: dict[str, Any] | None = None
    if isinstance(outcome.executed_action, ActionBatch | ActionChunk):
        exec_act = serialize_action(outcome.executed_action)
    elif isinstance(outcome.executed_action, dict):
        exec_act = dict(outcome.executed_action)
    return {
        "observation": serialize_observation(outcome.observation),
        "executed_steps": outcome.executed_steps,
        "terminated": outcome.terminated,
        "truncated": outcome.truncated,
        "success": outcome.success,
        "execution_error": outcome.execution_error,
        "feedback": outcome.feedback,
        "info": dict(outcome.info),
        "intervened": outcome.intervened,
        "executed_action": exec_act,
        "privileged_state": dict(privileged_state or {}),
    }


def deserialize_step_outcome(raw: dict[str, Any], *, default_steps: int = 0) -> StepOutcome:
    raw_exec = raw.get("executed_action")
    exec_act: ActionBatch | ActionChunk | dict[str, Any] | None = None
    if isinstance(raw_exec, dict):
        if "__kind__" in raw_exec or "steps" in raw_exec or "space" in raw_exec:
            exec_act = deserialize_action(raw_exec)
        else:
            exec_act = dict(raw_exec)
    return StepOutcome(
        observation=deserialize_observation(raw["observation"]),
        executed_steps=int(raw.get("executed_steps", default_steps)),
        terminated=bool(raw.get("terminated", False)),
        truncated=bool(raw.get("truncated", False)),
        success=raw.get("success"),
        execution_error=raw.get("execution_error"),
        feedback=raw.get("feedback"),
        info=dict(raw.get("info") or {}),
        intervened=bool(raw.get("intervened", False)),
        executed_action=exec_act,
    )


class SubprocessRpcEnvBackend:
    """Runs an isolated simulator worker communicating via newline-delimited JSON."""

    name = "subprocess_rpc"

    def __init__(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 30.0,
        max_frame_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        if not command:
            raise ValueError("SubprocessRpcEnvBackend requires a nonempty command")
        self.start_new_session = True
        self.command = list(command)
        self.cwd = cwd
        self.env = env
        self.timeout_s = timeout_s
        self.max_frame_bytes = max_frame_bytes
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_buf = bytearray()
        self._stderr_buf = bytearray()
        self._io_lock = threading.RLock()
        self._req_id = 0
        self._last_privileged: dict[str, Any] = {}

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        self._stdout_buf.clear()
        self._stderr_buf.clear()
        self._proc = subprocess.Popen(
            self.command,
            cwd=self.cwd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            bufsize=0,
            start_new_session=self.start_new_session,
        )
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                os.set_blocking(pipe.fileno(), False)
        return self._proc

    def _close_pipes(self, proc: subprocess.Popen[bytes]) -> None:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001, S110 - close all remaining pipes
                    pass

    def _drain_stderr_nonblocking(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stderr is None:
            return
        fd = proc.stderr.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                break
            except OSError:
                break
            if not chunk:
                break
            self._stderr_buf.extend(chunk)
            if len(self._stderr_buf) > 131072:
                del self._stderr_buf[:-65536]

    def _kill_process(self) -> None:
        proc = self._proc
        self._proc = None
        self._stdout_buf.clear()
        if proc is None:
            return
        try:
            if self.start_new_session:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError):
            pass
        self._close_pipes(proc)
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass

    def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._io_lock:
            deadline = time.monotonic() + self.timeout_s
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            self._req_id += 1
            req_id = self._req_id
            payload_bytes = (
                json.dumps({"id": req_id, "method": method, "params": params}, ensure_ascii=False) + "\n"
            ).encode("utf-8")

            in_fd = proc.stdin.fileno()
            out_fd = proc.stdout.fileno()
            err_fd = proc.stderr.fileno() if proc.stderr is not None else -1

            view = memoryview(payload_bytes)
            written = 0
            while written < len(view):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._kill_process()
                    raise RpcTimeoutError(
                        f"Simulator worker timed out after {self.timeout_s:.1f}s writing {method!r}"
                    )
                rlist = [err_fd] if err_fd >= 0 else []
                ready_r, ready_w, _ = select.select(rlist, [in_fd], [], remaining)
                if ready_r:
                    self._drain_stderr_nonblocking(proc)
                if not ready_w:
                    continue
                try:
                    n = os.write(in_fd, view[written:])
                except BlockingIOError:
                    continue
                except BrokenPipeError as exc:
                    self._drain_stderr_nonblocking(proc)
                    self._kill_process()
                    raise RpcProtocolError(f"Simulator worker pipe broke on {method!r}") from exc
                except OSError as exc:
                    self._kill_process()
                    raise RpcProtocolError(f"Simulator worker write error on {method!r}: {exc}") from exc
                if n == 0:
                    self._kill_process()
                    raise RpcProtocolError(f"Simulator worker stdin closed on {method!r}")
                written += n

            while True:
                nl_pos = self._stdout_buf.find(b"\n")
                if nl_pos >= 0:
                    raw_line = bytes(self._stdout_buf[:nl_pos])
                    del self._stdout_buf[: nl_pos + 1]
                    line = raw_line.decode("utf-8", errors="replace")
                    try:
                        response = json.loads(line)
                    except json.JSONDecodeError as exc:
                        self._kill_process()
                        raise RpcProtocolError(
                            f"Malformed JSON from simulator worker during {method!r}: {line[:200]!r}"
                        ) from exc
                    if response.get("id") != req_id:
                        continue
                    if "error" in response and response["error"] is not None:
                        raise RpcProtocolError(f"Simulator worker error in {method!r}: {response['error']}")
                    return dict(response.get("result") or {})

                if len(self._stdout_buf) > self.max_frame_bytes:
                    self._kill_process()
                    raise RpcProtocolError(
                        f"Simulator worker response exceeded {self.max_frame_bytes} bytes during {method!r}"
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._kill_process()
                    raise RpcTimeoutError(
                        f"Simulator worker timed out after {self.timeout_s:.1f}s during {method!r}"
                    )
                watch_fds = [out_fd] + ([err_fd] if err_fd >= 0 else [])
                ready_r, _, _ = select.select(watch_fds, [], [], remaining)
                if not ready_r:
                    self._kill_process()
                    raise RpcTimeoutError(
                        f"Simulator worker timed out after {self.timeout_s:.1f}s during {method!r}"
                    )
                if err_fd in ready_r:
                    self._drain_stderr_nonblocking(proc)
                if out_fd in ready_r:
                    try:
                        chunk = os.read(out_fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        self._drain_stderr_nonblocking(proc)
                        stderr_txt = self._stderr_buf.decode("utf-8", errors="replace").strip()
                        code = proc.poll()
                        self._kill_process()
                        raise RpcProtocolError(
                            f"Simulator worker exited (code={code}) during {method!r}: {stderr_txt}"
                        )
                    self._stdout_buf.extend(chunk)

    def reset(self, task: TaskSpec) -> Observation:
        result = self._call("reset", {"task": task.to_dict()})
        self._last_privileged = dict(result.get("privileged_state") or {})
        return deserialize_observation(result["observation"])

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        default_steps = action.horizon if isinstance(action, ActionChunk) else len(action.steps)
        result = self._call("step", {"action": serialize_action(action)})
        self._last_privileged = dict(result.get("privileged_state") or {})
        return deserialize_step_outcome(result, default_steps=default_steps)

    def privileged_state(self) -> dict[str, Any]:
        return dict(self._last_privileged)

    def snapshot(self) -> str:
        """Request an in-worker simulator state snapshot (if supported by worker)."""
        res = self._call("snapshot", {})
        return str(res["snapshot_id"])

    def restore(self, snapshot_id: str, *, drop: bool | None = None) -> None:
        """Restore a previously saved in-worker simulator state snapshot."""
        # Preserve the old wire request for workers without a drop parameter.
        params = {"snapshot_id": snapshot_id}
        if drop is not None:
            params["drop"] = drop
        res = self._call("restore", params)
        if res.get("restored") is False:
            raise RpcProtocolError("Snapshot restore failed")
        if isinstance(res.get("privileged_state"), dict):
            self._last_privileged = dict(res["privileged_state"])

    def physical_state(self) -> dict[str, Any]:
        return self._call("physical_state", {})

    def raw_observation(self) -> Observation:
        return deserialize_observation(self._call("raw_observation", {}))

    def close(self) -> None:
        with self._io_lock:
            if self._proc is None:
                return
            proc = self._proc
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        in_fd = proc.stdin.fileno()
                        close_bytes = (json.dumps({"id": 0, "method": "close", "params": {}}) + "\n").encode("utf-8")
                        close_deadline = time.monotonic() + 0.5
                        written = 0
                        while written < len(close_bytes):
                            rem = close_deadline - time.monotonic()
                            if rem <= 0:
                                raise TimeoutError("Timed out sending close frame to worker")
                            _, ready_w, _ = select.select([], [in_fd], [], rem)
                            if not ready_w:
                                raise TimeoutError("Worker stdin not writable during close")
                            try:
                                n = os.write(in_fd, close_bytes[written:])
                            except BlockingIOError:
                                continue
                            if n <= 0:
                                break
                            written += n
                    proc.wait(timeout=1.5)
                except Exception:  # noqa: BLE001 - force cleanup if graceful shutdown fails
                    self._kill_process()
                    return
            self._close_pipes(proc)
            self._proc = None
            self._stdout_buf.clear()
