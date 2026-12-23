"""Reproduce a failed serial simulation before asking a model to continue."""

import json
from dataclasses import replace
from hashlib import sha256
from itertools import groupby

from wmllm.api.forks import TROSSEN_PROFILE, valid_state_hash

from .records import correction_trigger


def episode_id(rows):
    return sha256(
        json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:24]


def failures(path):
    """Only a replayable, independently identifiable prefix may be selected."""
    with path.open(encoding="utf-8") as f:
        rows = (json.loads(line) for line in f if line.strip())
        for key, group in groupby(rows, lambda row: row["episode_id"]):
            trial = list(group)
            for row in trial:
                del row["episode_id"]
            if episode_id(trial) != key:
                continue
            for i, row in enumerate(trial, 1):
                if (
                    row["turn"] != i
                    or row["execution"] != "serial"
                    or row["mode"] != "autonomous"
                    or row.get("calibrated")
                    or row.get("guidance")
                    or not row.get("question_id")
                    or row["task"] != trial[0]["task"]
                    or row["question_id"] != trial[0]["question_id"]
                ):
                    break
                action = row["decision"]["action"]
                reason = correction_trigger(action, row["feedback"])
                if (
                    not reason
                    and i == len(trial)
                    and row.get("result") == {"source": "仿真检查", "label": "失败"}
                ):
                    reason = "goal_failed"
                if reason:
                    yield key, reason, trial[:i]


def load_failure(path, parent, turn, case):
    for key, reason, rows in failures(path):
        if key == parent and len(rows) == turn:
            row = rows[-1]
            if (
                row["question_id"] == case["id"]
                and row["layout_id"] == case["scene"]
                and row["task"] == case["instruction"]
            ):
                return reason, rows
    raise ValueError("找不到匹配的失败记录，请核对原批次、轮次和题库")


class Continuation:
    """Replay commands through the normal controller. Record only new decisions."""

    collect_decisions = True

    def __init__(
        self,
        rows,
        reason,
        recorder,
        capture,
        *,
        expected_state=None,
        state_summary=None,
    ):
        if (expected_state is None) != (state_summary is None):
            raise ValueError(
                "Physical replay requires a reference and a live state reader"
            )
        self.expected_state = expected_state
        self.state_summary = state_summary
        self.verification_level = "observed"
        self.same_state_verified = False
        self.rows, self.reason = rows, reason
        self.recorder, self.capture = recorder, capture
        self.replay_turns = len(rows) - int(rows[-1]["decision"]["action"] == "stop")
        self.index = 0
        self.frame = self.actual = self.prior = None
        self.ready = False

    def generate(self, messages):
        if self.ready:
            yield from self.recorder.generate(messages)
            return
        if self.index >= len(self.rows):
            raise RuntimeError("原任务已经终止，无法从失败处继续")
        row = self.rows[self.index]
        decision = row["decision"]
        if decision["action"] == "无有效指令" and not row["executed"]:
            # The original parser rejection issued no command.
            raise ValueError(row["feedback"]["error"])
        yield f"观察 {decision['observation']}\n预期 {decision['expectation']}\n动作 {decision['action']}"

    def emit(self, kind, **fields):
        if self.ready:
            self.recorder.emit(kind, **fields)
        elif kind == "frame":
            if self.frame is None:
                self.actual = fields["actual"]
                first = self.rows[0]
                if any(
                    fields.get(k) != first[k]
                    for k in ("opening_mm", "gripper_measurement")
                ):
                    raise RuntimeError("夹爪配置与原记录不符，已停止纠偏")
            self.frame = fields
        elif kind == "turn":
            current = self.capture(self.frame, self.actual)
            if self.index < len(self.rows):
                row = self.rows[self.index]
                if current != row["before"]:
                    raise RuntimeError(
                        f"第 {self.index + 1} 轮起点与原记录不符，已停止纠偏"
                    )
                if row["decision"]["action"] != "stop":
                    return
                # A failed stop has no physical action. Resume just before it.
                if row["after"] != current or self.index != len(self.rows) - 1:
                    raise RuntimeError("无法复现停止时的状态")
            if self.expected_state is not None:
                live = self.state_summary()
                digest = self.expected_state.get("state_hash")
                if (
                    self.expected_state.get("state_hash_profile") != TROSSEN_PROFILE
                    or live.get("state_hash_profile") != TROSSEN_PROFILE
                    or not valid_state_hash(digest)
                    or digest != live.get("state_hash")
                ):
                    raise RuntimeError("state_restore_mismatch")
                self.verification_level = "physical"
                self.same_state_verified = True
            self.ready = True
            first = self.rows[0]
            self.recorder.emit(
                "frame",
                **dict(
                    self.frame,
                    actual=self.actual,
                    opening_mm=first["opening_mm"],
                    gripper_measurement=first["gripper_measurement"],
                ),
            )
            self.recorder.emit(kind, **fields)
        elif kind == "action":
            if fields["name"] != self.rows[self.index]["decision"]["action"]:
                raise RuntimeError(f"第 {self.index + 1} 轮动作解析不一致，已停止纠偏")
        elif kind == "feedback":
            row = self.rows[self.index]
            self.actual = fields["actual"]
            if self.capture(self.frame, self.actual) != row["after"] or any(
                fields.get(k) != row["feedback"].get(k)
                for k in ("ticks", "error", "warning", "diagnosis")
            ):
                raise RuntimeError(
                    f"第 {self.index + 1} 轮画面、读数或回执不一致，已停止纠偏"
                )
            if row["executed"]:
                self.prior = list(row["before"]["images"].values())
            self.index += 1
        elif kind == "review":
            raise RuntimeError("仿真已结束，无法从失败处继续")
        if kind == "turn" and self.ready:
            message = (
                "原任务判分未通过。"
                if self.reason == "goal_failed"
                else "上一步执行出错。"
            )
            return [
                {
                    "kind": "correction",
                    "text": message + "请结合当前画面和执行记录调整下一步。",
                }
            ]


def bind_recovery(
    failure,
    *,
    branch_id,
    budget,
    used,
    original_after,
    replay_before,
    start_hash=None,
    end_hash=None,
    termination_reason=None,
):
    """Bind a correction to the exact failure. Observations alone never prove dynamics."""
    failure.validate()
    if failure.branch_role != "failure" or original_after != replay_before:
        raise ValueError("Correction does not match the failed observation")
    if start_hash != failure.end_state_hash:
        raise ValueError("state_restore_mismatch")
    recovery = replace(
        failure,
        branch_id=branch_id,
        parent_branch_id=failure.branch_id,
        branch_role="recovery",
        intervention=None,
        physical_facts=None,
        start_state_hash=start_hash,
        end_state_hash=end_hash,
        recovery_from_hash=start_hash,
        recovery_budget=budget,
        budget_used=used,
        stage_goal_met=None,
        failure_code=None,
        continuation_success=None,
        termination_reason=termination_reason,
    )
    recovery.validate()
    return recovery
