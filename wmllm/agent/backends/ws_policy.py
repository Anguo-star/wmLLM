"""WebSocket + msgpack_numpy policy client adapter for external VLA & WAM servers.

Wire-compatible with:
  - LaWAM / starVLA (`WebsocketPolicyServer`, envelope `{"type": "infer", ...}`)
  - OpenPI (`pi0` / `pi0.5`, flat dict `{"prompt": ..., "images": ..., "state": ...}`)
  - XPolicyLab / wmLLM `WebsocketAgentServer` (`ActionChunk` & per-arm dict actions)
"""

from __future__ import annotations

import base64
import io
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    ActionSpace,
    CameraFrame,
    Observation,
    TaskSpec,
)
from wmllm.env.rpc import msgpack_numpy
from wmllm.env.rpc.ws import WebSocketClosed, WsConnection, ws_connect


def decode_frame_rgb(frame: CameraFrame) -> np.ndarray:
    """Decode a CameraFrame (path or base64) into a contiguous uint8 (H, W, 3) RGB array."""
    from PIL import Image

    if frame.image_base64 is not None:
        b64 = frame.image_base64.strip()
        if b64.startswith("data:") and "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
    elif frame.path is not None:
        raw = Path(frame.path).read_bytes()
    else:
        raise ValueError(f"CameraFrame({frame.camera!r}) has neither path nor image_base64")

    with Image.open(io.BytesIO(raw)) as img:
        return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))


def default_build_ws_query(
    task: TaskSpec,
    observation: Observation,
    *,
    feedback: str | None = None,
) -> dict[str, Any]:
    """Build a universal VLA/WAM observation payload understood by OpenPI, LaWAM, and wmLLM."""
    images = {frame.camera: decode_frame_rgb(frame) for frame in observation.frames}

    state_parts: list[np.ndarray] = []
    arm_states: dict[str, dict[str, Any]] = {}
    for arm_name in sorted(observation.arms):
        arm = observation.arms[arm_name]
        pos_m = np.asarray(arm.position_mm, dtype=np.float32) * 0.001
        quat = np.asarray(arm.quaternion_xyzw, dtype=np.float32)
        grip_m = np.asarray([arm.carriage_mm * 0.001], dtype=np.float32)
        if arm.qpos is not None:
            qpos_arr = np.asarray(arm.qpos, dtype=np.float32)
            state_parts.extend([qpos_arr, grip_m])
        else:
            qpos_arr = None
            state_parts.extend([pos_m, quat, grip_m])
        arm_states[arm_name] = {
            "position_mm": np.asarray(arm.position_mm, dtype=np.float32),
            "quaternion_xyzw": quat,
            "carriage_mm": float(arm.carriage_mm),
            "qpos": qpos_arr,
        }

    flat_state = (
        np.concatenate(state_parts, axis=0)
        if state_parts
        else np.zeros((0,), dtype=np.float32)
    )
    payload: dict[str, Any] = {
        "instruction": task.instruction,
        "prompt": task.instruction,
        "task_description": task.instruction,
        "task_id": task.task_id,
        "step_index": int(observation.step_index),
        "images": images,
        "state": flat_state,
        "arm_states": arm_states,
    }
    if feedback:
        payload["feedback"] = feedback
    return payload


def parse_ws_action_response(
    response: Any,
    *,
    default_space: ActionSpace = ActionSpace.JOINT_POS,
    protocol: FineARTEeDeltaProtocol | None = None,
) -> ActionChunk:
    """Normalize starVLA, OpenPI, XPolicyLab, or wmLLM WebSocket responses into ActionChunk."""
    if not isinstance(response, Mapping):
        arr = np.asarray(response, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        return ActionChunk.from_vectors(arr, space=default_space)

    if response.get("status") == "error" or response.get("ok") is False:
        err = response.get("error")
        msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
        raise RuntimeError(f"Remote WebSocket policy error: {msg}")

    body: Mapping[str, Any] = (
        response["data"]
        if isinstance(response.get("data"), Mapping)
        else response
    )

    raw_space = body.get("action_space") or body.get("space")
    space = ActionSpace(str(raw_space)) if raw_space in {s.value for s in ActionSpace} else default_space
    progress = body.get("progress") if isinstance(body.get("progress"), str) else None
    reasoning = str(body.get("reasoning") or "")
    raw_text = str(body.get("raw_text") or "")

    # 1. Native language-protocol ActionBatch text returned by a remote wmLLM VLM server
    if raw_text and (space == ActionSpace.EE_DELTA or "actions" not in body):
        proto = protocol or FineARTEeDeltaProtocol()
        batch: ActionBatch = proto.parse_response(raw_text)
        return ActionChunk.from_batch(
            batch,
            metadata={"world_state": body.get("world_state")} if "world_state" in body else None,
        )

    # 2. Action array or per-step dict list (`actions` / `raw_actions` / `action_chunk`)
    raw_actions = (
        body.get("actions")
        if "actions" in body
        else body.get("raw_actions", body.get("action_chunk"))
    )
    if raw_actions is None:
        raise ValueError(f"WebSocket policy response missing 'actions' field: {list(body.keys())}")

    if isinstance(raw_actions, Sequence) and not isinstance(raw_actions, (bytes, bytearray, str)):
        if len(raw_actions) > 0 and isinstance(raw_actions[0], Mapping):
            first_type = str(raw_actions[0].get("action_type", "")).lower()
            if first_type in ("endpose", "ee_pose"):
                space = ActionSpace.EE_POSE
            elif first_type in ("qpos", "joint", "joint_pos"):
                space = ActionSpace.JOINT_POS
            return ActionChunk(
                space=space,
                arm_targets=tuple(dict(step) for step in raw_actions),
                progress=progress,
                reasoning=reasoning,
                raw_text=raw_text,
            )

    arr = np.asarray(raw_actions, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (H, D) action chunk array, got shape {arr.shape}")

    meta: dict[str, Any] = {}
    for extra_key in ("subgoal_image", "world_state", "predicted_frames"):
        if extra_key in body:
            meta[extra_key] = body[extra_key]
    return ActionChunk.from_vectors(arr, space=space, progress=progress, metadata=meta)


class WebsocketPolicyBackend:
    """Thin swappable AgentPolicy client for external VLA/WAM WebSocket servers."""

    def __init__(
        self,
        uri: str = "ws://127.0.0.1:10093",
        *,
        name: str = "ws_policy",
        api_key: str | None = None,
        default_space: ActionSpace = ActionSpace.JOINT_POS,
        connect_timeout_s: float = 30.0,
        recv_timeout_s: float = 180.0,
        envelope_type: str | None = "infer",
        obs_builder: Callable[..., dict[str, Any]] = default_build_ws_query,
        protocol: FineARTEeDeltaProtocol | None = None,
    ) -> None:
        self.uri = uri if "://" in uri else f"ws://{uri}"
        self.name = name
        self.api_key = api_key
        self.default_space = default_space
        self.connect_timeout_s = connect_timeout_s
        self.recv_timeout_s = recv_timeout_s
        self.envelope_type = envelope_type
        self.obs_builder = obs_builder
        self.protocol = protocol
        self._packer = msgpack_numpy.Packer()
        self._conn: WsConnection | None = None
        self._io_lock = threading.Lock()
        self.server_metadata: dict[str, Any] = {}

    def connect(self) -> dict[str, Any]:
        if self._conn is not None:
            return self.server_metadata
        headers = {"Authorization": f"Api-Key {self.api_key}"} if self.api_key else None
        deadline = time.monotonic() + max(0.5, self.connect_timeout_s)
        last_err: Exception | None = None
        while True:
            try:
                conn = ws_connect(
                    self.uri,
                    headers=headers,
                    open_timeout=min(10.0, max(1.0, self.connect_timeout_s)),
                    recv_timeout=self.recv_timeout_s,
                )
                first = conn.recv()
                if isinstance(first, str):
                    conn.close()
                    raise RuntimeError(f"WebSocket policy server handshake error: {first}")
                meta = msgpack_numpy.unpackb(first)
                self.server_metadata = dict(meta) if isinstance(meta, Mapping) else {}
                self._conn = conn
                return self.server_metadata
            except (ConnectionRefusedError, OSError, WebSocketClosed) as exc:
                last_err = exc
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Could not connect to WebSocket policy server at {self.uri}: {last_err}"
                    ) from exc
                time.sleep(0.2)

    def _send_and_recv(self, message: dict[str, Any]) -> Any:
        with self._io_lock:
            self.connect()
            assert self._conn is not None
            payload = self._packer.pack(message)
            try:
                self._conn.send(payload)
                raw_reply = self._conn.recv()
            except (WebSocketClosed, OSError):
                self._close_unlocked()
                self.connect()
                assert self._conn is not None
                self._conn.send(payload)
                raw_reply = self._conn.recv()

        if isinstance(raw_reply, str):
            raise RuntimeError(f"Remote WebSocket policy server raised exception:\n{raw_reply}")
        return msgpack_numpy.unpackb(raw_reply)

    def predict_action(self, query_info: dict[str, Any]) -> Any:
        """Low-level `starVLA / OpenPI` compatible inference call."""
        if self.envelope_type:
            msg = dict(query_info)
            msg.setdefault("type", self.envelope_type)
            msg.setdefault("request_id", uuid.uuid4().hex[:12])
        else:
            msg = dict(query_info)
        return self._send_and_recv(msg)

    def reset(self, task: TaskSpec | None = None) -> None:
        if self._conn is None:
            return
        if self.server_metadata.get("supports_reset", False):
            req: dict[str, Any] = {
                "type": "reset",
                "request_id": uuid.uuid4().hex[:12],
            }
            if task is not None:
                req["task"] = task.to_dict()
            self._send_and_recv(req)

    def act(
        self,
        task: TaskSpec,
        observation: Observation,
        *,
        feedback: str | None = None,
    ) -> ActionChunk:
        query = self.obs_builder(task, observation, feedback=feedback)
        reply = self.predict_action(query)
        return parse_ws_action_response(
            reply,
            default_space=self.default_space,
            protocol=self.protocol,
        )

    def _close_unlocked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def close(self) -> None:
        with self._io_lock:
            self._close_unlocked()
