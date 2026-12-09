#!/usr/bin/env python3
"""Edge `WebsocketEnvServer` template wrapping HuggingFace `LeRobot` (`Robot` / `HILSerlRobotEnv`).

Exposes any `LeRobot`-compatible bimanual / single-arm setup to `wmLLM` over `WebSocket + msgpack_numpy`,
and preserves human leader-arm teleoperation takeover (`intervened=True`, `executed_action=...`)
so `tools/data/curate_rollout_trajectories.py` can harvest teleoperation-guided episodes directly into SFT.
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path
from typing import Any, Protocol

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

from wmllm.api import ActionBatch, ActionChunk, ArmState, CameraFrame, Observation, StepOutcome, TaskSpec, compose_arm_step
from wmllm.env.remote import WebsocketEnvServer

_TINY_JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")


class LeRobotAdapter(Protocol):
    """Minimal adapter over `lerobot.common.robot_devices.robots.utils.Robot` or `HILSerlRobotEnv`."""

    def reset_episode(self) -> None: ...
    def get_arms_and_cameras(self) -> tuple[dict[str, ArmState], dict[str, str]]: ...
    def apply_target(self, targets: dict[str, ArmState]) -> tuple[bool, dict[str, ArmState]]:
        """Return `(human_intervened, actual_executed_arms)`."""
        ...


class DryRunLeRobotAdapter:
    """Zero-hardware `LeRobot` HIL-SERL emulator supporting simulated human takeover."""

    def __init__(self, *, intervene_on_call: int | None = None) -> None:
        self.intervene_on_call = intervene_on_call
        self._calls = 0
        self._arms = {
            "left": ArmState(position_mm=(120.0, 580.0, 240.0), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0),
            "right": ArmState(position_mm=(120.0, 320.0, 240.0), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0),
        }

    def reset_episode(self) -> None:
        self._calls = 0

    def get_arms_and_cameras(self) -> tuple[dict[str, ArmState], dict[str, str]]:
        cams = {c: _TINY_JPEG_B64 for c in ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")}
        return dict(self._arms), cams

    def apply_target(self, targets: dict[str, ArmState]) -> tuple[bool, dict[str, ArmState]]:
        self._calls += 1
        if self.intervene_on_call is not None and self._calls == self.intervene_on_call:
            # Simulate human operator nudging right arm +20 mm along Z via leader arm
            r = targets["right"]
            corrected = ArmState(
                position_mm=(r.position_mm[0], r.position_mm[1], r.position_mm[2] + 20.0),
                quaternion_xyzw=r.quaternion_xyzw,
                carriage_mm=r.carriage_mm,
            )
            self._arms = {"left": targets["left"], "right": corrected}
            return True, dict(self._arms)
        self._arms = dict(targets)
        return False, dict(self._arms)


class LeRobotEdgeEnvBackend:
    """Exposes a `LeRobotAdapter` as a `wmllm.api.EnvBackend` with human-intervention passthrough."""

    name = "lerobot_edge"

    def __init__(self, adapter: LeRobotAdapter) -> None:
        self.adapter = adapter
        self._step_idx = 0

    def _observe(self) -> Observation:
        arms, cams = self.adapter.get_arms_and_cameras()
        frames = tuple(CameraFrame(camera=k, image_base64=v, mime_type="image/jpeg") for k, v in cams.items())
        return Observation(step_index=self._step_idx, frames=frames, arms=arms)

    def reset(self, task: TaskSpec) -> Observation:
        del task
        self._step_idx = 0
        self.adapter.reset_episode()
        return self._observe()

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        batch = action.batch if isinstance(action, ActionChunk) else action
        if batch is None:
            raise ValueError("LeRobotEdgeEnvBackend expects an ActionBatch or ActionChunk with batch")

        curr_arms, _ = self.adapter.get_arms_and_cameras()
        executed = 0
        intervened = False
        for step_cmds in batch.steps:
            targets = {
                side: compose_arm_step(curr_arms[side], step_cmds.get(side, ()))
                for side in ("left", "right")
            }
            took_over, actual_arms = self.adapter.apply_target(targets)
            executed += 1
            self._step_idx += 1
            curr_arms = actual_arms
            if took_over:
                intervened = True
                break

        fb = "[HUMAN_INTERVENED] Operator adjusted trajectory via leader arm; continue from updated state." if intervened else None
        exec_chunk = (
            ActionChunk.from_arm_targets(
                ({side: curr_arms[side].to_dict() for side in ("left", "right")},),
                metadata={"source": "human_teleop"},
            )
            if intervened
            else None
        )
        return StepOutcome(
            observation=self._observe(),
            executed_steps=executed,
            terminated=False,
            truncated=False,
            success=False,
            feedback=fb,
            intervened=intervened,
            executed_action=exec_chunk,
            info={"human_intervened": intervened},
        )

    def privileged_state(self) -> dict[str, Any]:
        return {"step_index": self._step_idx}

    def close(self) -> None:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=10097)
    ap.add_argument("--dry-run", action="store_true", default=True, help="Run built-in HIL teleop emulator")
    ap.add_argument("--intervene-on-call", type=int, default=None)
    args = ap.parse_args(argv)

    backend = LeRobotEdgeEnvBackend(DryRunLeRobotAdapter(intervene_on_call=args.intervene_on_call))
    print(f"[LeRobotEdgeServer] Listening on ws://{args.host}:{args.port}")
    WebsocketEnvServer(backend, host=args.host, port=args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
