"""Local, supervised Nero FW 1.21 trials. No network service or automatic enabling."""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from tools.sim.nero_lab import save
from tools.sim.nero_trial import alignment, check_layout, runtime
from wmllm.agent.rua.nero_trial import (
    BOUNDS,
    HZ,
    START,
    Follow,
    check_state,
    match_state,
    unpack,
)
from wmllm.env.kinematics import asset_sha256


def fresh(packet, seconds=0.1):
    if packet is None or not -0.005 <= time.time() - packet.timestamp <= seconds:
        raise RuntimeError("Missing or stale CAN feedback")
    return packet.msg


def check_drive(status, extra):
    faults = (
        "voltage_too_low",
        "motor_overheating",
        "driver_overcurrent",
        "driver_overheating",
        "driver_error_status",
        *extra,
    )
    if not status.driver_enable_status or any(getattr(status, k) for k in faults):
        raise RuntimeError("Disabled drive or fault")


def read_arm(robot, gripper):
    if not robot.is_ok() or not robot.get_joint_limits_enabled():
        raise RuntimeError("CAN communication or SDK limits unavailable")
    status = fresh(robot.get_arm_status())
    if (status.ctrl_mode, status.arm_status, status.teach_status, status.mode_feedback, status.err_code) != (
        1,
        0,
        0,
        1,
        0,
    ):
        raise RuntimeError("Expected healthy CAN joint control without teaching or intervention")
    for joint in range(1, 8):
        check_drive(
            fresh(robot.get_driver_states(joint), 0.3).foc_status, ("collision_status", "stall_status")
        )
    # In pyAgxArm 9be4c68 get_joint_angles() reports only the final CAN frame timestamp.
    # Check all four constituent frames so a partial loss cannot freeze a joint pair.
    for name in ("joint_12", "joint_34", "joint_56", "joint_7"):
        fresh(getattr(robot._parser, name, None))
    q = list(fresh(robot.get_joint_angles()))
    claw = fresh(gripper.get_gripper_status())
    check_drive(claw.foc_status, ("sensor_status",))
    if claw.mode != "width" or len(q) != 7 or not np.isfinite(claw.force):
        raise RuntimeError("Unexpected Nero telemetry")
    return q + [claw.value], claw.force


def connect(stack, channels):
    from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config

    arms = []
    for channel in channels:
        cfg = create_agx_arm_config(
            robot=ArmModel.NERO, firmeware_version=NeroFW.V121, interface="socketcan", channel=channel
        )
        limits = np.asarray([cfg["joint_limits"][f"joint{i}"] for i in range(1, 8)])
        if not np.array_equal(limits, BOUNDS[:7]):
            raise RuntimeError("Unexpected SDK limits")
        robot = AgxArmFactory.create_arm(cfg)
        stack.callback(robot.disconnect)
        robot.set_joint_limits_enabled(True)
        robot.connect()
        if (robot.get_firmware() or {}).get("software_version") != "1.21":
            raise RuntimeError(f"Verify firmware on {channel}, expected 1.21")
        arms.append((robot, robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)))
    time.sleep(0.5)
    return arms


def observe(arms):
    left, right = [read_arm(*pair) for pair in arms]
    return check_state(left[0] + right[0]), [left[1], right[1]]


def held(keyboard):
    """Read only the current SPACE bit of a local Linux evdev device."""
    import fcntl

    keys = bytearray(8)
    fcntl.ioctl(keyboard, 0x80084518, keys)  # EVIOCGKEY(8)
    return bool(keys[57 // 8] & (1 << (57 % 8)))


@contextmanager
def camera(device, folder):
    """Continuously drain V4L2, keeping timestamped evidence off the motor thread."""
    import cv2

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    stop = threading.Event()
    latest = []

    def record():
        try:
            n = 0
            last = 0
            while not stop.is_set():
                ok, bgr = cap.read()
                stamp = time.monotonic()
                if not ok or bgr.shape != (720, 1280, 3):
                    break
                if stamp - last >= 0.25:
                    last = stamp
                    if not cv2.imwrite(str(folder / f"head_{n:05d}.jpg"), bgr):
                        break
                    n += 1
                latest[:] = [stamp, bgr, n - 1]
        finally:
            latest.clear()
            cap.release()

    def frame():
        if not latest:
            raise RuntimeError("No head camera feedback")
        stamp, bgr, idx = latest.copy()
        if time.monotonic() - stamp > 0.2:
            raise RuntimeError("Stale head camera feedback")
        return bgr, idx

    try:
        if not cap.isOpened():
            raise RuntimeError("Cannot open head camera")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        thread = threading.Thread(target=record, daemon=True)
        thread.start()
    except BaseException:
        cap.release()
        raise
    try:
        time.sleep(1.5)
        yield frame
    finally:
        stop.set()
        thread.join(timeout=1)


def preflight(program, arms, frame):
    for _ in range(2):
        rgb = frame()[0][:, :, ::-1].copy()
        layout = check_layout(rgb, program)
        state, _ = observe(arms)
        match_state(state, program["path"][0], START)
        if any(fresh(robot.get_arm_status()).motion_status != 0 for robot, _ in arms):
            raise RuntimeError("Both arms must be stationary")
        time.sleep(0.1)
    return layout


def stream(program, arms, frame, consent, log, summary):
    follower = Follow(program)
    active = False
    start = time.monotonic()
    try:
        while True:
            due = start + follower.tick / HZ
            time.sleep(max(0, due - time.monotonic()))
            q, force = observe(arms)
            _, image = frame()
            tick = follower.tick
            target = follower.next(q)
            if target is None:
                break
            if not consent():
                raise RuntimeError("Hold-to-run released")
            if time.monotonic() - due > 0.02:
                raise RuntimeError("Missed control deadline")
            if not active:
                active = True
                for robot, _ in arms:
                    robot.set_speed_percent(15)
            for side, (robot, claw) in enumerate(arms):
                if time.monotonic() - due > 0.025 or not consent():
                    raise RuntimeError("Command deadline or hold-to-run interlock")
                offset = 8 * side
                robot.move_j(target[offset : offset + 7])
                claw.move_gripper_m(value=target[offset + 7], force=3.0)
            summary.update(steps=tick + 1, stage=follower.stage)
            log.write(
                json.dumps(
                    {
                        "tick": tick,
                        "wall_time_ns": time.time_ns(),
                        "stage": follower.stage,
                        "state": q.tolist(),
                        "target": target,
                        "force_n": force,
                        "head": image,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            log.flush()
        match_state(q, program["path"][-1], START)
        summary.update(status="completed", final=q.tolist())
    except BaseException:
        if active:
            for i, (robot, _) in enumerate(arms):
                try:
                    robot.electronic_emergency_stop()
                except Exception as exc:  # noqa: BLE001 - still attempt to stop the other arm
                    summary.setdefault("stop_errors", []).append([i, str(exc)])
        raise


def run(args):
    packet = json.loads(args.packet.read_bytes())
    execute = args.command == "execute"
    expected = args.approve if execute else packet["version"]
    program = unpack(packet, args.instruction, expected)
    if program["runtime"] != runtime():
        raise ValueError("Runtime differs from the reviewed trial")
    folder = args.out_dir
    if args.command == "align":
        import cv2

        folder.mkdir(parents=True, exist_ok=False)
        if args.image:
            bgr = cv2.imread(str(args.image))
            if bgr is None:
                raise ValueError("Cannot decode head image")
        else:
            with camera(args.head, folder) as frame:
                bgr = frame()[0]
        report = alignment(bgr[:, :, ::-1].copy(), program)
        save(folder / "alignment.json", report)
        return report
    if args.left == args.right or any(not re.fullmatch(r"can\d+", c) for c in (args.left, args.right)):
        raise ValueError("Specify distinct physical CAN channels for left and right")
    folder.mkdir(parents=True, exist_ok=False)
    summary = {
        "mode": args.command,
        "version": expected,
        "parent": program["parent"],
        "example": program["example"],
        "instruction": args.instruction,
        "channels": [args.left, args.right],
        "steps": 0,
        "status": "aborted",
        "success": None,
    }
    try:
        with ExitStack() as stack:
            arms = connect(stack, summary["channels"])
            frame = stack.enter_context(camera(args.head, folder))
            summary["layout"] = preflight(program, arms, frame)
            if execute:
                keyboard = stack.enter_context(args.keyboard.open("rb", buffering=0))
                if held(keyboard):
                    raise RuntimeError("Release SPACE before arming")
                print("Hold SPACE within 10 seconds. Release to abort.", flush=True)
                deadline = time.monotonic() + 10
                while not held(keyboard):
                    if time.monotonic() > deadline:
                        raise RuntimeError("No local hold-to-run")
                    time.sleep(0.02)
                summary["layout"] = preflight(program, arms, frame)
                with (folder / "steps.jsonl").open("x", encoding="utf-8") as log:
                    stream(program, arms, frame, lambda: held(keyboard), log, summary)
                time.sleep(0.5)
            else:
                summary["status"] = "probe_passed"
    except BaseException as exc:
        summary.update(status="aborted", reason=str(exc) or type(exc).__name__)
        raise
    finally:
        if (folder / "steps.jsonl").exists():
            summary["trace"] = asset_sha256(folder / "steps.jsonl")
        save(folder / "trial_result.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("align", "probe", "execute"):
        p = commands.add_parser(action)
        p.add_argument("--packet", type=Path, required=True)
        p.add_argument("--instruction", required=True)
        p.add_argument("--out-dir", type=Path, required=True)
        if action == "align":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--head", help="V4L2 head camera path")
            group.add_argument("--image", type=Path, help="Saved 1280x720 head image")
            continue
        p.add_argument("--left", required=True)
        p.add_argument("--right", required=True)
        p.add_argument("--head", required=True, help="V4L2 head camera path")
        if action == "execute":
            p.add_argument("--approve", required=True, help="Full trial version from the reviewed preview")
            p.add_argument(
                "--keyboard", type=Path, required=True, help="Local /dev/input/by-id/...-event-kbd"
            )
    print(json.dumps(run(parser.parse_args(argv)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
