"""Single-use next-turn predictions. Only the episode thread touches the robot or UI."""

import math
import threading
import time

DEFAULT_OVERLAP = 40
DEFAULT_DELAY_MS = 180_000
MAX_DELAY_MS = 600_000
GAP_MM = 2


def validate(
    execution="serial",
    overlap=DEFAULT_OVERLAP,
    delay_ms=DEFAULT_DELAY_MS,
    *,
    native=True,
):
    if execution not in ("serial", "duplex"):
        raise ValueError("请选择串行或全双工执行")
    if execution == "duplex" and not native:
        raise ValueError("全双工仅支持视觉模型原生操控")
    if type(overlap) is not int or not 1 <= overlap <= 99:
        raise ValueError("提前交叉请输入 1 至 99 的整数百分比")
    if type(delay_ms) is not int or not 0 <= delay_ms <= MAX_DELAY_MS:
        raise ValueError(f"交接延迟请输入 0 至 {MAX_DELAY_MS} 的整数毫秒")


def trigger(total, overlap):
    """Nearest interior sample. An indivisible RPC or one-tick motion has none."""
    if total >= 2:
        return max(1, min(total - 1, (total * (100 - overlap) + 50) // 100))
    return None


def grip_changes(rows, held):
    return {
        side
        for row in rows
        for side, pose in row.items()
        if pose[6] is not None and pose[6] != held.get(side)
    }


def updated(frame, previous):
    images = frame["images"]
    return (
        bool(images)
        and all(images.values())
        and frame["views"] == previous["views"]
        and frame["views"].keys() == images.keys()
        and frame["step"] > previous["step"]
    )


def bilateral(contacts, step):
    """Which hands have both pads touching at this sample? None means uninstrumented."""
    if contacts is not None:
        return sorted(
            key.removesuffix("_both_pads")
            for key, spans in contacts.items()
            if key.endswith("_both_pads") and spans and spans[-1][1] == step
        )


class Grip:
    """Veto stale predictions using encoder and pad measurements, never object poses.

    Even uninterrupted pressure cannot rule out sliding along a finger. The model
    must also compare the views and explicitly authorize a continuation.
    """

    def __init__(self, start, held, rows, step, contacts, opening):
        self.start = start
        self.step = step
        self.held = held.copy()
        self.changed = grip_changes(rows, held)
        self.sides = bilateral(contacts, step)
        self.fault = ""
        self.review = ""
        if self.changed:
            self.review = "本段开度指令有变化"
        elif contacts is None:
            if any(
                target != opening or abs(start[side][6] - opening) > GAP_MM
                for side, target in held.items()
            ):
                self.review = "无接触读数且未确认全开"
        elif any(
            spans
            and key.endswith("_pad_item")
            and spans[-1][1] == step
            and key.removesuffix("_pad_item") not in self.sides
            for key, spans in contacts.items()
        ):
            self.review = "上轮末仅有单指接触"

    def observe(self, openings, scale=1):
        for side, pose in self.start.items():
            if side in self.changed:
                continue
            gap = openings.get(side, math.nan) * scale
            if not math.isfinite(gap) or abs(gap - pose[6]) > GAP_MM:
                self.fault = f"{side} 实测开度缺失或途中变化超过 {GAP_MM} 毫米"
            elif (
                self.sides is None
                and side in self.held
                and abs(gap - self.held[side]) > GAP_MM
            ):
                self.review = "无接触读数且途中开度与指令不符"
            elif (
                self.sides
                and side in self.sides
                and gap <= self.held.get(side, gap) + GAP_MM
            ):
                self.fault = f"{side} 双指接触但开度未持续受阻"

    def check(self, contacts, end, actual, held):
        if self.fault or self.sides is None:
            return self.fault
        if any(k.startswith("arm_") for k in contacts):
            return "测到手臂碰撞"
        if not self.changed and any(
            k.startswith("item_") and (self.sides or spans != [[self.step + 1, end]])
            for k, spans in contacts.items()
        ):
            return "持物期间测到外部接触或物体支撑状态变化"
        for side, pose in self.start.items():
            key = side + "_pad_item"
            pads = contacts.get(key, [])
            both = contacts.get(side + "_both_pads", [])
            if side not in actual:
                return "缺少完整位姿实测"
            gap = actual[side][6]
            target = held.get(side, pose[6])
            if side in self.changed:
                # Expected contact transitions only qualify for a fresh visual decision.
                if target < pose[6]:
                    if not pads or pads[-1][1] != end:
                        return f"{side} 收拢后未测到接触，可能抓空"
                    if not both or both[-1][1] != end:
                        return f"{side} 收拢后仅测到单指接触"
                    if gap <= target + GAP_MM:
                        return f"{side} 双指接触但开度受阻的证据不足"
                elif pads and pads[-1][1] == end:
                    return f"{side} 张开后仍测到接触"
            elif side in self.sides:
                if both != [[self.step + 1, end]]:
                    return f"{side} 双指接触中断，可能滑落"
                if min(pose[6], gap) <= target + GAP_MM:
                    return f"{side} 双指接触但开度未持续受阻"
            elif pads:
                return f"{side} 测到意外接触或只有单指接触"
        return ""

    def authorize(self, mode, targets, held):
        if mode == "复看":
            return ""
        if self.review:
            return self.review + "，须按新图复看"
        if grip_changes(targets, held):
            return "预判含开度变化，须按新图复看"
        if self.sides is None and mode == "持物":
            return "无接触读数，无法核验持物状态"
        if mode != ("持物" if self.sides else "空载"):
            return "模型未明确确认与实测相符的接续方式"
        return ""


def endpoint(start, rows):
    """Resolve absolute targets for comparison only. Never edit execution inputs."""
    result = {s: pose.copy() for s, pose in start.items()}
    for row in rows:
        for side, pose in row.items():
            for i, value in enumerate(pose):
                if value is not None:
                    result[side][i] = value
    return result


def rotation_error(a, b):
    from scipy.spatial.transform import Rotation

    old, new = Rotation.from_euler("xyz", (a[3:6], b[3:6]), degrees=True)
    return math.degrees((old.inv() * new).magnitude())


def check_angles(expected, actual, targets):
    """Across Euler branches, replacing one angle can imply very different motions."""
    for row in targets:
        expected = endpoint(expected, [row])
        actual = endpoint(actual, [row])
        if any(rotation_error(expected[s], actual[s]) > 3 for s in row):
            return "按实测姿态补齐角度后目标偏差超过 3 度，须按新图复看"
    return ""


def check_pose(expected, held, actual, sides=()):
    """Compare measured tools with commanded endpoints, including unchanged axes."""
    if expected.keys() != actual.keys():
        return "缺少完整位姿实测"
    for side, target in expected.items():
        pose = actual[side]
        if not all(map(math.isfinite, pose)):
            return "缺少完整位姿实测"
        if math.dist(target[:3], pose[:3]) > 3 or rotation_error(target, pose) > 3:
            return "实测位置偏差超过 3 毫米或姿态偏差超过 3 度"
        if (
            side not in sides
            and max(abs(target[6] - pose[6]), abs(held.get(side, target[6]) - pose[6]))
            > GAP_MM
        ):
            return "实测开度变化或与指令偏差超过 2 毫米"
    return ""


class Request:
    """One isolated model call. A cancelled transport may still be unwinding."""

    def __init__(self, predict):
        self.done = threading.Event()
        self.cancelled = threading.Event()
        self.text = ""
        self.result = self.error = None
        self.started = time.monotonic()

        def stream(kind, text):
            self.text = text

        def run():
            try:
                self.result = predict(emit=stream, cancelled=self.cancelled)
            except Exception as exc:  # noqa: BLE001 - propagate service failures to the owner
                self.error = exc
            finally:
                self.finished = time.monotonic()
                self.done.set()

        threading.Thread(target=run, daemon=True, name="console-model").start()

    def read(self, emit, checkpoint, revision, version, abandoned):
        """Keep pause and stop responsive even when the service sends no tokens."""
        shown = ""
        try:
            while True:
                complete = self.done.wait(0.04)
                checkpoint()
                if revision() != version:
                    self.cancelled.set()
                    # Multiple quick edits must not create unbounded background calls.
                    if complete or not abandoned or abandoned.done.is_set():
                        return None
                    continue
                text = self.text
                if shown != text:
                    emit("text", text=text)
                    shown = text
                if complete:
                    if self.error:
                        raise self.error
                    return self.result
        finally:
            self.cancelled.set()


class Prediction(Request):
    """The control thread alone accepts or discards each prediction, exactly once."""

    def __init__(self, predict, expected, **info):
        self.info = info
        self.expected = expected
        self.boundary = None
        self.wait_ms = 0
        self.reported = False
        super().__init__(predict)

    @property
    def mode(self):
        if self.done.is_set() and self.result:
            mode = self.result[1].get("接续")
            if mode in ("空载", "持物", "复看"):
                return mode

    def report(self, emit, status, reason):
        end = self.finished if self.done.is_set() else time.monotonic()
        if status == "started":
            end = self.started
        boundary = self.boundary if self.boundary is not None else end
        emit(
            "duplex",
            **self.info,
            status=status,
            mode=None if status == "started" else self.mode,
            reason=reason,
            elapsed_ms=round((end - self.started) * 1000),
            overlap_ms=round((min(boundary, end) - self.started) * 1000),
            wait_ms=self.wait_ms,
        )

    def poll(self, emit):
        if not self.reported and self.done.is_set() and not self.error:
            self.reported = True
            self.report(emit, "ready", "预判已返回，等待交接核验")

    def resolve(self, emit, checkpoint, revision, delay_ms, reason):
        """Deadline is measured from the last motion, before frame encoding or UI work."""
        deadline = self.boundary + delay_ms / 1000
        waiting = time.monotonic()
        while not reason:
            checkpoint()
            if revision() != self.info["revision"]:
                reason = "控制状态或提示已变"
            elif self.done.is_set():
                if self.finished > deadline:
                    reason = "预判超过交接时限"
                elif self.error:
                    reason = "预判请求失败或回复不完整"
                else:
                    self.poll(emit)
                    return self.result
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    reason = "预判超过交接时限"
                else:
                    self.done.wait(min(remaining, 0.04))
                    self.wait_ms = min(
                        delay_ms, round((time.monotonic() - waiting) * 1000)
                    )
        self.cancelled.set()
        self.report(emit, "discarded", reason)
        return None
