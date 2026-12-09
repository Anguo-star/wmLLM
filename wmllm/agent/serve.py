"""Expose any `wmLLM` AgentPolicy as a standard WebSocket + msgpack_numpy Policy Server.

Supports both standard external wire dialects on the same port:
  1. `OpenPI / starVLA / LaWAM` (`type: "ping" | "reset" | "infer" | "predict_action"` or flat obs)
  2. `XPolicyLab / RoboTwin 2.0` (`func_name: "prepare_case" | "reset" | "update_obs" | "get_action" | "trial_end"`)
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import threading
import traceback
from collections.abc import Mapping
from typing import Any

import numpy as np

from wmllm.agent.registry import create_agent
from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    ActionSpace,
    AgentPolicy,
    ArmState,
    CameraFrame,
    Observation,
    TaskSpec,
)
from wmllm.api.protocol import compose_arm_step
from wmllm.env.rpc import msgpack_numpy
from wmllm.env.rpc.ws import WebSocketClosed, WsConnection, WsServer


def _ndarray_to_camera_frame(camera: str, image: Any) -> CameraFrame:
    from PIL import Image

    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    with Image.fromarray(arr) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return CameraFrame(
        camera=camera,
        image_base64=b64,
        mime_type="image/jpeg",
        width=width,
        height=height,
    )


def _extract_arms_from_payload(payload: Mapping[str, Any]) -> dict[str, ArmState]:
    arm_states = payload.get("arm_states")
    if isinstance(arm_states, Mapping) and arm_states:
        arms: dict[str, ArmState] = {}
        for arm_name, st in arm_states.items():
            if not isinstance(st, Mapping):
                continue
            pos = tuple(float(x) for x in np.asarray(st.get("position_mm", (0.0, 0.0, 0.0))).reshape(-1)[:3])
            quat = tuple(
                float(x)
                for x in np.asarray(st.get("quaternion_xyzw", (0.0, 0.0, 0.0, 1.0))).reshape(-1)[:4]
            )
            grip = float(st.get("carriage_mm", 0.0))
            raw_q = st.get("qpos")
            qpos = None if raw_q is None else tuple(float(x) for x in np.asarray(raw_q).reshape(-1))
            arms[str(arm_name)] = ArmState(pos, quat, grip, qpos=qpos)  # type: ignore[arg-type]
        if arms:
            return arms

    # XPolicyLab / RoboTwin state dict:
    # - `left_ee_pose` is `[x_m, y_m, z_m, qw, qx, qy, qz]` (SAPIEN/t3d `wxyz` in meters)
    # - `left_ee_joint_state` is normalized gripper opening in `[0.0, 1.0]` (`<-> [0.0, 44.0]` mm)
    xpl_state = payload.get("state")
    if isinstance(xpl_state, Mapping):
        arms = {}
        for arm_name in ("left", "right"):
            pose_raw = xpl_state.get(f"{arm_name}_ee_pose")
            if pose_raw is not None:
                arr = np.asarray(pose_raw, dtype=np.float64).reshape(-1)
                pos_mm = (float(arr[0] * 1000.0), float(arr[1] * 1000.0), float(arr[2] * 1000.0))
                quat = (
                    (float(arr[4]), float(arr[5]), float(arr[6]), float(arr[3]))
                    if arr.size >= 7
                    else (0.0, 0.0, 0.0, 1.0)
                )
            else:
                pos_mm = (0.0, 0.0, 0.0)
                quat = (0.0, 0.0, 0.0, 1.0)
            grip_raw = xpl_state.get(f"{arm_name}_ee_joint_state", 0.0)
            grip_val = float(np.asarray(grip_raw, dtype=np.float64).reshape(-1)[0])
            grip_mm = max(0.0, min(44.0, grip_val * 44.0)) if grip_val <= 1.5 else grip_val
            q_raw = xpl_state.get(f"{arm_name}_arm_joint_state")
            qpos = None if q_raw is None else tuple(float(x) for x in np.asarray(q_raw).reshape(-1))
            arms[arm_name] = ArmState(pos_mm, quat, grip_mm, qpos=qpos)
        return arms

    # Flat state vector fallback `[left(8), right(8)]` in meters/quats
    if xpl_state is not None:
        flat = np.asarray(xpl_state, dtype=np.float64).reshape(-1)
        if flat.size >= 16:
            return {
                "left": ArmState(
                    (float(flat[0] * 1000.0), float(flat[1] * 1000.0), float(flat[2] * 1000.0)),
                    (float(flat[3]), float(flat[4]), float(flat[5]), float(flat[6])),
                    float(flat[7] * 1000.0),
                ),
                "right": ArmState(
                    (float(flat[8] * 1000.0), float(flat[9] * 1000.0), float(flat[10] * 1000.0)),
                    (float(flat[11]), float(flat[12]), float(flat[13]), float(flat[14])),
                    float(flat[15] * 1000.0),
                ),
            }

    return {
        "left": ArmState((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0),
        "right": ArmState((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0),
    }


def payload_to_task_and_obs(
    payload: Mapping[str, Any],
    *,
    default_task: TaskSpec | None = None,
    step_index: int = 0,
) -> tuple[TaskSpec, Observation, str | None]:
    """Convert OpenPI / starVLA / XPolicyLab / wmLLM wire dict into (TaskSpec, Observation, feedback)."""
    instruction = str(
        payload.get("instruction")
        or payload.get("prompt")
        or payload.get("task_description")
        or (default_task.instruction if default_task is not None else "Complete the manipulation task.")
    )
    task_id = str(
        payload.get("task_id")
        or payload.get("task_name")
        or (default_task.task_id if default_task is not None else "remote_task")
    )
    task = TaskSpec(task_id=task_id, instruction=instruction, env_name="remote_ws")

    frames: list[CameraFrame] = []
    raw_images = payload.get("images")
    if isinstance(raw_images, Mapping):
        for cam_name, img_val in raw_images.items():
            frames.append(_ndarray_to_camera_frame(str(cam_name), img_val))
    elif isinstance(payload.get("vision"), Mapping):
        for cam_name, cam_dict in payload["vision"].items():
            if isinstance(cam_dict, Mapping) and "color" in cam_dict:
                frames.append(_ndarray_to_camera_frame(str(cam_name), cam_dict["color"]))

    arms = _extract_arms_from_payload(payload)
    obs = Observation(
        step_index=int(payload.get("step_index", step_index)),
        frames=tuple(frames),
        arms=arms,
    )
    feedback = str(payload["feedback"]) if payload.get("feedback") else None
    return task, obs, feedback


def action_batch_to_pose_arrays(
    batch: ActionBatch,
    arms: Mapping[str, ArmState],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Integrate an `ee_delta_mm_deg_v3` ActionBatch from current `arms` into target EE poses.

    Returns:
      - `(H, 16)` float32 array `[left_pos_m(3), left_quat_xyzw(4), left_grip_m(1), right_...(8)]`
      - list of `H` XPolicyLab-compatible `endpose` dicts.
    """
    curr_left = arms.get("left", ArmState((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0))
    curr_right = arms.get("right", ArmState((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0))

    rows: list[np.ndarray] = []
    xpl_steps: list[dict[str, Any]] = []
    for step in batch.steps:
        curr_left = compose_arm_step(curr_left, step.get("left", ()))
        curr_right = compose_arm_step(curr_right, step.get("right", ()))

        left_pose_xyzw = np.array(
            [
                curr_left.position_mm[0] * 0.001,
                curr_left.position_mm[1] * 0.001,
                curr_left.position_mm[2] * 0.001,
                *curr_left.quaternion_xyzw,
            ],
            dtype=np.float32,
        )
        right_pose_xyzw = np.array(
            [
                curr_right.position_mm[0] * 0.001,
                curr_right.position_mm[1] * 0.001,
                curr_right.position_mm[2] * 0.001,
                *curr_right.quaternion_xyzw,
            ],
            dtype=np.float32,
        )
        lqx, lqy, lqz, lqw = curr_left.quaternion_xyzw
        rqx, rqy, rqz, rqw = curr_right.quaternion_xyzw
        left_pose_wxyz = np.array(
            [
                curr_left.position_mm[0] * 0.001,
                curr_left.position_mm[1] * 0.001,
                curr_left.position_mm[2] * 0.001,
                lqw,
                lqx,
                lqy,
                lqz,
            ],
            dtype=np.float32,
        )
        right_pose_wxyz = np.array(
            [
                curr_right.position_mm[0] * 0.001,
                curr_right.position_mm[1] * 0.001,
                curr_right.position_mm[2] * 0.001,
                rqw,
                rqx,
                rqy,
                rqz,
            ],
            dtype=np.float32,
        )
        left_grip_m = np.float32(curr_left.carriage_mm * 0.001)
        right_grip_m = np.float32(curr_right.carriage_mm * 0.001)
        left_grip_01 = float(max(0.0, min(1.0, curr_left.carriage_mm / 44.0)))
        right_grip_01 = float(max(0.0, min(1.0, curr_right.carriage_mm / 44.0)))
        rows.append(
            np.concatenate(
                [
                    left_pose_xyzw,
                    np.array([left_grip_m], dtype=np.float32),
                    right_pose_xyzw,
                    np.array([right_grip_m], dtype=np.float32),
                ]
            )
        )
        xpl_steps.append(
            {
                "action_type": "endpose",
                "left_ee_pose": left_pose_wxyz,
                "left_gripper": left_grip_01,
                "right_ee_pose": right_pose_wxyz,
                "right_gripper": right_grip_01,
            }
        )
    mat = np.stack(rows, axis=0) if rows else np.zeros((0, 16), dtype=np.float32)
    return mat, xpl_steps


def encode_chunk_for_ws(chunk: ActionChunk, obs: Observation) -> dict[str, Any]:
    """Pack an ActionChunk into a wire payload compatible with OpenPI, starVLA, and wmLLM."""
    data: dict[str, Any] = {
        "action_space": chunk.space.value,
        "progress": chunk.progress,
        "reasoning": chunk.reasoning,
    }
    if chunk.raw_text:
        data["raw_text"] = chunk.raw_text
    if "world_state" in chunk.metadata:
        data["world_state"] = chunk.metadata["world_state"]

    if chunk.batch is not None:
        pose_arr, xpl_steps = action_batch_to_pose_arrays(chunk.batch, obs.arms)
        data["actions"] = pose_arr
        data["xpolicylab_actions"] = xpl_steps
    elif chunk.vectors:
        data["actions"] = np.asarray(chunk.vectors, dtype=np.float32)
    elif chunk.arm_targets:
        data["actions"] = list(chunk.arm_targets)
    else:
        data["actions"] = np.zeros((0, 0), dtype=np.float32)
    return data


class WebsocketAgentServer:
    """Serves any `AgentPolicy` over WebSocket + msgpack_numpy (`OpenPI / LaWAM / XPolicyLab`)."""

    def __init__(
        self,
        agent: AgentPolicy,
        *,
        host: str = "0.0.0.0",
        port: int = 10093,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.agent = agent
        self._lock = threading.Lock()
        self.metadata: dict[str, Any] = {
            "server_type": "wmllm_websocket",
            "agent_name": agent.name,
            "supports_reset": True,
            "supported_dialects": ["openpi", "starvla", "xpolicylab", "wmllm"],
        }
        if metadata:
            self.metadata.update(metadata)
        self._ws_server = WsServer(self._handle_connection, host=host, port=port)

    @property
    def port(self) -> int:
        return self._ws_server.port

    @property
    def uri(self) -> str:
        return self._ws_server.uri

    def _handle_connection(self, conn: WsConnection) -> None:
        packer = msgpack_numpy.Packer()
        conn.send(packer.pack(self.metadata))

        session_task: TaskSpec | None = None
        cached_obs_payload: dict[str, Any] | None = None
        step_counter = 0

        while True:
            try:
                raw = conn.recv()
            except WebSocketClosed:
                break
            if isinstance(raw, str):
                continue

            try:
                msg = msgpack_numpy.unpackb(raw)
                reply, session_task, cached_obs_payload, step_counter = self._route_message(
                    msg,
                    session_task=session_task,
                    cached_obs_payload=cached_obs_payload,
                    step_counter=step_counter,
                )
                conn.send(packer.pack(reply))
            except Exception:
                logging.exception("Unhandled error in WebsocketAgentServer")
                try:
                    conn.send(traceback.format_exc())
                except OSError:
                    pass
                break

    def _route_message(
        self,
        msg: Any,
        *,
        session_task: TaskSpec | None,
        cached_obs_payload: dict[str, Any] | None,
        step_counter: int,
    ) -> tuple[ Any, TaskSpec | None, dict[str, Any] | None, int]:
        if not isinstance(msg, Mapping):
            return (
                {"status": "error", "ok": False, "error": {"message": "Payload must be a dict"}},
                session_task,
                cached_obs_payload,
                step_counter,
            )

        # Dialect B: XPolicyLab stateful RPC (`func_name`)
        if "func_name" in msg:
            fn = str(msg["func_name"])
            obs_arg = msg.get("obs") if isinstance(msg.get("obs"), Mapping) else {}
            if fn == "prepare_case":
                session_task = TaskSpec(
                    task_id=str(obs_arg.get("task_name", "xpolicylab_task")),
                    instruction=str(obs_arg.get("instruction") or obs_arg.get("task_name") or ""),
                    seed=int(obs_arg.get("seed", 0)),
                    env_name="xpolicylab",
                )
                return {"status": "ok", "result": True}, session_task, cached_obs_payload, 0
            if fn == "reset":
                with self._lock:
                    self.agent.reset(session_task)
                return {"status": "ok", "result": True}, session_task, None, 0
            if fn == "update_obs":
                cached_obs_payload = dict(obs_arg)
                return {"status": "ok", "result": True}, session_task, cached_obs_payload, step_counter
            if fn == "get_action":
                if cached_obs_payload is None:
                    raise RuntimeError("get_action called before update_obs")
                task, obs, feedback = payload_to_task_and_obs(
                    cached_obs_payload,
                    default_task=session_task,
                    step_index=step_counter,
                )
                with self._lock:
                    chunk = self.agent.act(task, obs, feedback=feedback)
                step_counter += 1
                wire = encode_chunk_for_ws(chunk, obs)
                actions_out = wire.get("xpolicylab_actions") or wire["actions"]
                return actions_out, task, cached_obs_payload, step_counter
            if fn == "trial_end":
                return {"status": "ok", "result": True}, session_task, None, step_counter
            return (
                {"status": "error", "ok": False, "error": {"message": f"Unknown func_name {fn!r}"}},
                session_task,
                cached_obs_payload,
                step_counter,
            )

        # Dialect A: OpenPI / starVLA / LaWAM / wmLLM message envelope
        req_id = msg.get("request_id", "default")
        mtype = str(msg.get("type", "infer"))

        if mtype == "ping":
            return (
                {"status": "ok", "ok": True, "type": "ping", "request_id": req_id},
                session_task,
                cached_obs_payload,
                step_counter,
            )

        if mtype == "reset":
            raw_task = msg.get("task")
            session_task = TaskSpec.from_dict(raw_task) if isinstance(raw_task, dict) else None
            with self._lock:
                self.agent.reset(session_task)
            return (
                {"status": "ok", "ok": True, "type": "reset", "request_id": req_id},
                session_task,
                None,
                0,
            )

        if mtype in ("infer", "predict_action"):
            payload = msg["payload"] if isinstance(msg.get("payload"), Mapping) else msg
            try:
                task, obs, feedback = payload_to_task_and_obs(
                    payload,
                    default_task=session_task,
                    step_index=step_counter,
                )
                with self._lock:
                    chunk = self.agent.act(task, obs, feedback=feedback)
                step_counter += 1
                data = encode_chunk_for_ws(chunk, obs)
                return (
                    {
                        "status": "ok",
                        "ok": True,
                        "type": "inference_result",
                        "request_id": req_id,
                        "data": data,
                    },
                    task,
                    cached_obs_payload,
                    step_counter,
                )
            except Exception as exc:
                logging.exception("Policy inference failed (request_id=%s)", req_id)
                return (
                    {
                        "status": "error",
                        "ok": False,
                        "type": "inference_result",
                        "request_id": req_id,
                        "error": {"message": str(exc)},
                    },
                    session_task,
                    cached_obs_payload,
                    step_counter,
                )

        return (
            {
                "status": "error",
                "ok": False,
                "type": "unknown",
                "request_id": req_id,
                "error": {"message": f"Unsupported message type {mtype!r}"},
            },
            session_task,
            cached_obs_payload,
            step_counter,
        )

    def serve_forever(self) -> None:
        logging.info("wmLLM WebsocketAgentServer listening on %s (%s)", self.uri, self.agent.name)
        self._ws_server.serve_forever()

    def start_background(self) -> str:
        return self._ws_server.start_background()

    def shutdown(self) -> None:
        self._ws_server.shutdown()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a wmLLM EmbodiedAgent as a standard WebSocket Policy Server."
    )
    parser.add_argument("--backend", type=str, default="vlm", help="Agent backend kind (vlm, all_wait, ws)")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:30000/v1", help="OpenAI-compatible VLM URL")
    parser.add_argument("--model-name", type=str, default="Qwen3.5-9B", help="Served VLM model name")
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument(
        "--mode",
        type=str,
        default="direct",
        choices=["direct", "predict_replan", "lookahead"],
    )
    parser.add_argument(
        "--wm-uri",
        type=str,
        default=None,
        help="Optional external visual World Model WebSocket URI (e.g. ContextWorld) for --mode=lookahead",
    )
    parser.add_argument("--think-mode", type=str, default="fast", choices=["fast", "slow_short", "slow_free", "slow"])
    parser.add_argument(
        "--position-unit",
        type=str,
        default=os.environ.get("WM_POSITION_UNIT", "cm"),
        choices=["cm", "mm"],
    )
    parser.add_argument(
        "--robot-prompt-file",
        type=str,
        default=os.environ.get("WM_ROBOT_PROMPT_FILE") or None,
        help="Optional robot system_prompt.txt path for SFT/RL prompt parity",
    )
    parser.add_argument("--ws-uri", type=str, default="ws://127.0.0.1:10094", help="Upstream WS URI when --backend=ws")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10093)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_argparser().parse_args(argv)
    if args.backend in ("ws", "websocket", "lawam", "openpi"):
        agent = create_agent(args.backend, uri=args.ws_uri)
    elif args.backend in ("all_wait", "wait"):
        agent = create_agent("all_wait")
    else:
        agent = create_agent(
            args.backend,
            base_url=args.base_url,
            model_name=args.model_name,
            api_key=args.api_key,
            mode=args.mode,
            think_mode=args.think_mode,
            position_unit=args.position_unit,
            robot_prompt_file=args.robot_prompt_file,
            wm_uri=args.wm_uri,
        )
    server = WebsocketAgentServer(agent, host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
