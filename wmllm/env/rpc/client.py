"""Subprocess JSON-RPC bridge for isolating external simulators from training venvs.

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
import time
from typing import Any

from wmllm.api.types import ActionBatch, ArmState, CameraFrame, Observation, StepOutcome, TaskSpec


class RpcTimeoutError(TimeoutError):
    """Raised when an isolated simulator worker exceeds its call timeout."""


class RpcProtocolError(RuntimeError):
    """Raised when an isolated simulator worker exits or returns malformed data."""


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
    arms = {
        arm: ArmState(
            position_mm=tuple(float(x) for x in state["position_mm"]),
            quaternion_xyzw=tuple(float(x) for x in state["quaternion_xyzw"]),
            carriage_mm=float(state["carriage_mm"]),
        )
        for arm, state in raw["arms"].items()
    }
    return Observation(
        step_index=int(raw.get("step_index", 0)),
        frames=frames,
        arms=arms,
        timestamp_s=float(raw.get("timestamp_s", 0.0)),
        control=raw.get("control"),
        extra=dict(raw.get("extra") or {}),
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
    ) -> None:
        if not command:
            raise ValueError("SubprocessRpcEnvBackend requires a nonempty command")
        self.command = list(command)
        self.cwd = cwd
        self.env = env
        self.timeout_s = timeout_s
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0
        self._last_privileged: dict[str, Any] = {}

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        self._proc = subprocess.Popen(
            self.command,
            cwd=self.cwd,
            env=self.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        return self._proc

    def _kill_process(self) -> None:
        if self._proc is None:
            return
        try:
            os.killpg(self._proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            self._proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass
        self._proc = None

    def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None
        self._req_id += 1
        req_id = self._req_id
        payload = json.dumps({"id": req_id, "method": method, "params": params}, ensure_ascii=False)
        try:
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
        except BrokenPipeError as exc:
            self._kill_process()
            raise RpcProtocolError(f"Simulator worker pipe broke on {method!r}") from exc

        deadline = time.monotonic() + self.timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._kill_process()
                raise RpcTimeoutError(
                    f"Simulator worker timed out after {self.timeout_s:.1f}s during {method!r}"
                )
            ready, _, _ = select.select([proc.stdout], [], [], remaining)
            if not ready:
                self._kill_process()
                raise RpcTimeoutError(
                    f"Simulator worker timed out after {self.timeout_s:.1f}s during {method!r}"
                )
            line = proc.stdout.readline()
            if not line:
                stderr = proc.stderr.read() if proc.stderr else ""
                code = proc.poll()
                self._kill_process()
                raise RpcProtocolError(
                    f"Simulator worker exited (code={code}) during {method!r}: {stderr.strip()}"
                )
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

    def reset(self, task: TaskSpec) -> Observation:
        result = self._call("reset", {"task": task.to_dict()})
        self._last_privileged = dict(result.get("privileged_state") or {})
        return deserialize_observation(result["observation"])

    def step(self, action: ActionBatch) -> StepOutcome:
        result = self._call("step", {"action": action.to_dict()})
        self._last_privileged = dict(result.get("privileged_state") or {})
        return StepOutcome(
            observation=deserialize_observation(result["observation"]),
            executed_steps=int(result.get("executed_steps", len(action.steps))),
            terminated=bool(result.get("terminated", False)),
            truncated=bool(result.get("truncated", False)),
            success=result.get("success"),
            execution_error=result.get("execution_error"),
            feedback=result.get("feedback"),
            info=dict(result.get("info") or {}),
        )

    def privileged_state(self) -> dict[str, Any]:
        return dict(self._last_privileged)

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"id": 0, "method": "close", "params": {}}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
            except Exception:
                self._kill_process()
                return
        self._proc = None
