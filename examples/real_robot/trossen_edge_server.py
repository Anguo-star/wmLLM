#!/usr/bin/env python3
"""Edge `WebsocketEnvServer` template for FineART Trossen dual-arm hardware.

Runs on the robot edge workstation (0 PyTorch / VLM dependency), exposing the 4-camera
Trossen WidowX AI dual-arm rig over `ws://<edge_ip>:10096` to `wmLLM`:
- Streams continuous `1..24`-step `ee_delta` long action chains smoothly without mid-chain VLM stalls;
- Monitors master-follower TCP tracking error (`|target_mm - measured_mm|`): when a physical jam/stall
  exceeds `--stall-threshold-mm`, immediately aborts remaining steps in the chain and returns
  `[STALL_DETECTED]` feedback to wake up System-2 `<think>` replanning on the VLM host!
"""

from __future__ import annotations

import argparse
import base64
import math
import sys
from pathlib import Path
from typing import Any, Protocol

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

from wmllm.api import ActionBatch, ActionChunk, ArmState, CameraFrame, Observation, StepOutcome, TaskSpec, compose_arm_step
from wmllm.env.remote import WebsocketEnvServer

_TINY_JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")
CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")


class TrossenHardwareDriver(Protocol):
    """Minimal hardware hook to plug in Interbotix / ROS2 Trossen WidowX AI SDK."""

    def read_arms(self) -> dict[str, ArmState]: ...
    def capture_jpegs_b64(self) -> dict[str, str]: ...
    def command_arms(self, targets: dict[str, ArmState]) -> dict[str, ArmState]: ...


class DryRunTrossenDriver:
    """In-memory Trossen kinematics emulator for zero-hardware connectivity & stall testing."""

    def __init__(self, *, inject_stall_at_step: int | None = None) -> None:
        self.inject_stall_at_step = inject_stall_at_step
        self._cmd_count = 0
        self._arms = {
            "left": ArmState(position_mm=(0.0, 681.5, 608.4), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0),
            "right": ArmState(position_mm=(0.0, 233.5, 608.4), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0), carriage_mm=36.0),
        }

    def read_arms(self) -> dict[str, ArmState]:
        return dict(self._arms)

    def capture_jpegs_b64(self) -> dict[str, str]:
        return {cam: _TINY_JPEG_B64 for cam in CAMERAS}

    def command_arms(self, targets: dict[str, ArmState]) -> dict[str, ArmState]:
        self._cmd_count += 1
        if self.inject_stall_at_step is not None and self._cmd_count == self.inject_stall_at_step:
            # Simulate unexpected contact jam (arms stay pinned at previous pose!)
            return dict(self._arms)
        self._arms = dict(targets)
        return dict(self._arms)


class TrossenEdgeEnvBackend:
    """Wraps a `TrossenHardwareDriver` as a standard `wmllm.api.EnvBackend` with Stall interruption."""

    name = "trossen_real_edge"

    def __init__(self, driver: TrossenHardwareDriver, *, stall_threshold_mm: float = 18.0) -> None:
        self.driver = driver
        self.stall_threshold_mm = stall_threshold_mm
        self._step_idx = 0

    def _observe(self) -> Observation:
        jpegs = self.driver.capture_jpegs_b64()
        frames = tuple(CameraFrame(camera=c, image_base64=jpegs[c], mime_type="image/jpeg") for c in CAMERAS if c in jpegs)
        return Observation(
            step_index=self._step_idx,
            frames=frames,
            arms=self.driver.read_arms(),
            control={"source_fps": 30, "step_ticks": [2, 2, 2]},
        )

    def reset(self, task: TaskSpec) -> Observation:
        del task
        self._step_idx = 0
        return self._observe()

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        batch = action.batch if isinstance(action, ActionChunk) else action
        if batch is None:
            raise ValueError("TrossenEdgeEnvBackend expects an `ee_delta` ActionBatch")

        curr_arms = self.driver.read_arms()
        executed = 0
        for idx, step_cmds in enumerate(batch.steps):
            targets = {
                side: compose_arm_step(curr_arms[side], step_cmds.get(side, ()))
                for side in ("left", "right")
            }
            measured = self.driver.command_arms(targets)
            executed += 1
            self._step_idx += 1

            # Check master-follower tracking error (`Stall` wake-up trigger for System-2 replanning!)
            for side in ("left", "right"):
                err_mm = math.sqrt(
                    sum((a - b) ** 2 for a, b in zip(targets[side].position_mm, measured[side].position_mm))
                )
                if err_mm >= self.stall_threshold_mm:
                    fb = (
                        f"[STALL_DETECTED] {side}_arm stalled at substep {idx + 1}/{len(batch.steps)} "
                        f"(tracking error {err_mm:.1f} mm >= {self.stall_threshold_mm:.1f} mm); "
                        "remaining steps aborted. Inspect fresh camera views and replan."
                    )
                    return StepOutcome(
                        observation=self._observe(),
                        executed_steps=executed,
                        terminated=False,
                        truncated=False,
                        success=False,
                        execution_error=fb,
                        feedback=fb,
                        info={"stalled_arm": side, "tracking_error_mm": round(err_mm, 2)},
                    )
            curr_arms = measured

        return StepOutcome(
            observation=self._observe(),
            executed_steps=executed,
            terminated=False,
            truncated=False,
            success=False,
            info={"chain_completed": True},
        )

    def privileged_state(self) -> dict[str, Any]:
        return {"step_index": self._step_idx}

    def close(self) -> None:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=10096)
    ap.add_argument("--dry-run", action="store_true", default=True, help="Run built-in kinematics emulator")
    ap.add_argument("--stall-threshold-mm", type=float, default=18.0)
    ap.add_argument("--inject-stall-at-step", type=int, default=None, help="Simulate stall on step N for testing")
    args = ap.parse_args(argv)

    backend = TrossenEdgeEnvBackend(
        DryRunTrossenDriver(inject_stall_at_step=args.inject_stall_at_step),
        stall_threshold_mm=args.stall_threshold_mm,
    )
    print(f"[TrossenEdgeServer] Listening on ws://{args.host}:{args.port} (stall_threshold={args.stall_threshold_mm} mm)")
    WebsocketEnvServer(backend, host=args.host, port=args.port).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
