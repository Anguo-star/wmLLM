"""Compare one native target coordinate across fresh runs of a simulator question."""

import json
import tempfile
from pathlib import Path

from wmllm.api.forks import TROSSEN_PROFILE, ForkSegment, valid_state_hash
from wmllm.workflow.native import motion

from . import collect, trajectory
from .correction import bind_recovery
from .evidence import number, vector
from .forks import plan_id, summarize_continuations

AXES = ("x", "y", "z", "roll", "pitch", "yaw", "opening")
ARMS = ("left", "right")
TARGET_LIMIT = 100_000  # Native motion.validate bound, before hardware-specific limits.


def _offsets(offsets):
    if not isinstance(offsets, list) or not 1 <= len(offsets) <= 16:
        raise ValueError("请提供 1 至 16 个偏移量")
    if any(
        type(d) not in (int, float) or not abs(d) <= 2 * TARGET_LIMIT for d in offsets
    ):
        raise ValueError("偏移量必须是有效数值")
    if 0 in offsets or len(set(offsets)) != len(offsets):
        raise ValueError("偏移量不能重复或为零")


def _variants(lines, change):
    if not isinstance(change, dict) or change.keys() != {
        "turn",
        "point",
        "arm",
        "axis",
        "offsets",
    }:
        raise ValueError("对照须指定轮次、目标点、手臂、轴和偏移列表")
    turn, point = change["turn"], change["point"]
    arm, axis, offsets = change["arm"], change["axis"], change["offsets"]
    if type(turn) is not int or not 1 <= turn <= len(lines):
        raise ValueError("对照轮次超出动作范围")
    targets = json.loads(lines[turn - 1])
    if type(point) is not int or not 1 <= point <= len(targets):
        raise ValueError("对照目标点超出该轮范围")
    if arm not in ARMS or axis not in AXES:
        raise ValueError("请选择有效的手臂和轴")
    pose = targets[point - 1].get(arm)
    index = AXES.index(axis)
    if not pose or pose[index] is None:
        raise ValueError("对照轴必须有明确的原始目标值")
    _offsets(offsets)

    original = pose[index]
    variants = [(0, original, lines)]
    seen = {original}
    for offset in offsets:
        value = original + offset
        if value in seen:
            raise ValueError("偏移后的目标值不能重复或等于原值")
        seen.add(value)
        pose[index] = value
        changed = lines.copy()
        changed[turn - 1] = collect.action_lines([targets])[0]
        motion.waypoints(changed[turn - 1], ARMS, opening=TARGET_LIMIT)
        variants.append((offset, value, changed))
    return variants


def _targets(lines, axes, rows):
    """Newest first. Preflight has no observations or device limits."""
    count = len(lines) if rows is None else len(rows)
    for i in reversed(range(count)):
        points = json.loads(lines[i])
        opening = TARGET_LIMIT
        if rows is not None:
            row = rows[i]
            if not row["executed"] or row["feedback"].get("error"):
                continue
            # A turn's overall displacement is not evidence for any one of
            # several waypoints. Require the intermediate measurements too.
            states = [row["before"], *row["feedback"].get("via", []), row["after"]]
            if len(states) != len(points) + 1:
                continue
            opening = row.get("opening_mm")
        for j in reversed(range(len(points))):
            for arm in ARMS:
                pose = points[j].get(arm)
                if not pose:
                    continue
                if rows is not None:
                    start, end = states[j : j + 2]
                    a, b = [(s.get("actual") or {}).get(arm) for s in (start, end)]
                    if (
                        start["step"] >= end["step"]
                        or not vector(a, 7)
                        or not vector(b, 7)
                    ):
                        continue
                for axis in axes:
                    k = AXES.index(axis)
                    value = pose[k]
                    if (
                        value is None
                        or rows is not None
                        and (value == a[k] or a[k] == b[k])
                    ):
                        continue
                    yield i + 1, j + 1, arm, axis, value, opening


def _select(lines, request, rows=None):
    """Require room in both directions. Never clip explicitly requested offsets."""
    axes = (request["axis"],) if "axis" in request else AXES
    for turn, point, arm, axis, value, opening in _targets(lines, axes, rows):
        low, high = -TARGET_LIMIT, TARGET_LIMIT
        if axis == "opening":
            if not number(opening) or not 0 < opening <= TARGET_LIMIT:
                continue
            low, high = 0, opening
        radius = min(5, value - low, high - value)
        offsets = request.get("offsets", [-radius, radius])
        values = {value, *(value + d for d in offsets)}
        if (
            len(values) == len(offsets) + 1
            and low <= min(values)
            and max(values) <= high
        ):
            return {
                "turn": turn,
                "point": point,
                "arm": arm,
                "axis": axis,
                "offsets": offsets,
            }
    raise ValueError("没有可用的正负偏移点，请检查目标轴、偏移范围及逐点实测位移")


def _plan(commands, change):
    lines = collect.action_lines(commands)
    for line in lines:
        motion.waypoints(line, ARMS, opening=TARGET_LIMIT)
    if isinstance(change, dict) and change.get("auto") is True:
        if change.keys() - {"auto", "axis", "offsets"} or (
            "axis" in change and change["axis"] not in AXES
        ):
            raise ValueError("自动选点只接受有效的轴和偏移列表")
        if "offsets" in change:
            offsets = change["offsets"]
            _offsets(offsets)
            if not min(offsets) < 0 < max(offsets):
                raise ValueError("自动选点须同时提供正负偏移")
        _select(lines, change)
        return lines, None
    # Manual changes can intentionally probe a device's rejection boundary.
    return lines, _variants(lines, change)


def validate(commands, change):
    """Check all proposed changes without opening a simulator or modifying inputs."""
    _plan(commands, change)


def _prefix(rows, turn):
    if len(rows) < turn:
        raise ValueError("仿真在对照轮次之前已停止，无法复现起点")
    prefix = [
        {k: v for k, v in row.items() if k != "episode_id"} for row in rows[: turn - 1]
    ]
    start = rows[turn - 1]
    return (
        prefix,
        start["layout_id"],
        start["task"],
        start["before"],
        start.get("opening_mm"),
        start.get("gripper_measurement"),
    )


def _digest(states, index):
    return states[index]["state_hash"] if states else None


def _native_segments(
    nominal, trial, repair, *, change, offset, budget, recovery, suffix
):
    """Use the changed turn as F. The prefix up to F is replayed before R."""
    turn = change["turn"]
    base, initial = nominal
    rows, states = trial
    parent = base[0]["episode_id"]
    episode = rows[0]["episode_id"]
    common = {
        "fork_group_id": parent,
        "comparison_id": f"{parent}:{turn}:{offset}",
        "parent_episode_id": parent,
        "stage_id": f"turn_{turn}",
        "execution_source": "native",
        "verification_level": "physical" if states else "observed",
        "state_hash_profile": TROSSEN_PROFILE if states else None,
    }

    def segment(branch, role, snapshots, start, end, **kwargs):
        success = None
        if snapshots and role != "failure":
            success = snapshots[end]["task_success"]
        return ForkSegment(
            **common,
            branch_id=branch,
            branch_role=role,
            start_state_hash=_digest(snapshots, start),
            end_state_hash=_digest(snapshots, end),
            continuation_success=success,
            **kwargs,
        )

    a = segment(parent, "nominal", initial, turn - 1, -1)
    f = segment(
        episode + ":F",
        "failure",
        states,
        turn - 1,
        turn,
        intervention={**change, "offset": offset},
        termination_reason=rows[turn - 1]["feedback"].get("error"),
    )
    if repair is None:
        return [a, f]

    replay, restored = repair
    if _prefix(rows, turn)[0] != _prefix(replay, turn)[0] or any(
        rows[turn - 1][k] != replay[turn - 1][k]
        for k in ("action", "before", "after", "feedback")
    ):
        raise ValueError("Correction replay differs at the failed turn")
    if states[: turn + 1] != restored[: turn + 1]:
        raise ValueError("state_restore_mismatch")
    used = min(len(recovery), len(replay) - turn)
    end = turn + used
    repaired = replay[0]["episode_id"]
    remaining = plan_id([json.loads(line) for line in suffix])
    b = segment(
        episode + ":B",
        "continue",
        states,
        turn,
        -1,
        parent_branch_id=f.branch_id,
        remaining_plan_id=remaining,
    )
    r = bind_recovery(
        f,
        branch_id=repaired + ":R",
        budget=budget,
        used=used,
        original_after=rows[turn - 1]["after"],
        replay_before=replay[turn]["before"] if used else replay[turn - 1]["after"],
        start_hash=_digest(restored, turn),
        end_hash=_digest(restored, end),
        termination_reason="stopped_early" if used < len(recovery) else "completed",
    )
    c = segment(
        repaired + ":C",
        "recovered_continue",
        restored,
        end,
        -1,
        parent_branch_id=r.branch_id,
        remaining_plan_id=remaining,
    )
    return [a, f, b, r, c]


def compare(
    question,
    commands,
    change,
    out,
    bank_config=None,
    *,
    write_forks=False,
    verify_physical=False,
    continuation=None,
):
    """Publish branch windows only after exact replay and shared-prefix checks.

    same_observation compares only the last recorded after frame (including
    time, step, measured poses and image hashes). It is not a task verdict.
    Opt in to native B/C with continuation={"recovery_commands": [...],
    "recovery_budget": N}. Budget units are command turns. Only an explicit
    Trossen state check supplies task verdicts or upgrades observed evidence.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("请选择配套的题目")
    original, variants = _plan(commands, change)
    metadata = (
        {"selection": "auto", "requested_change": change} if variants is None else {}
    )
    branches, segments, repairs = [], [], []
    budget, recovery = 0, []
    if continuation is not None:
        if not isinstance(continuation, dict) or continuation.keys() - {
            "recovery_commands",
            "recovery_budget",
        }:
            raise ValueError("Expected recovery_commands and recovery_budget")
        requested = continuation.get("recovery_commands", [])
        recovery = collect.action_lines(requested) if requested != [] else []
        budget = continuation.get("recovery_budget", len(recovery))
        if type(budget) is not int or budget < 0 or len(recovery) > budget:
            raise ValueError("Invalid or exceeded recovery budget")
        for line in recovery:
            motion.waypoints(line, ARMS, opening=TARGET_LIMIT)
    capture = write_forks or verify_physical or continuation is not None

    def run(lines, directory, *, prefix=(), resume=False):
        states = []
        options = {}

        def observe(state):
            if (
                state.get("state_hash_profile") != TROSSEN_PROFILE
                or not valid_state_hash(state.get("state_hash"))
                or type(state.get("task_success")) is not bool
            ):
                raise ValueError("Incomplete physical state summaries")
            # Fail inside the replay, before the first action after the shared prefix.
            if len(states) < len(prefix) and state != prefix[len(states)]:
                raise ValueError("state_restore_mismatch")
            states.append(state)

        if verify_physical:
            options["state_observer"] = observe
        if resume:
            options["continue_on_error"] = True
        stats = collect.execute_actions(
            question, lines, directory, bank_config, **options
        )
        source = directory / "trajectory.jsonl"
        with source.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows) > len(lines) or any(
            row["turn"] != i
            or row["question_id"] != question
            or row["action"] != lines[i - 1]
            for i, row in enumerate(rows, 1)
        ):
            raise ValueError("仿真记录与指定的题目或动作不一致")
        if verify_physical and len(states) != len(rows) + 1:
            raise ValueError("Incomplete physical state summaries")
        return rows, stats, states

    def record(trial, rows, stats, offset, value, final, *, repaired=False):
        destination = repairs if repaired else branches
        destination.append(
            dict(
                stats,
                episode_id=rows[0]["episode_id"],
                offset=offset,
                value=value,
                same_observation=rows[-1]["after"] == final,
                stopped_early=len(rows)
                < len(original) + (len(recovery) if repaired else 0),
            )
        )
        if capture:
            destination[-1].update(
                verification_level="physical" if verify_physical else "observed",
                same_state_verified=verify_physical,
            )
        source = trial / "trajectory.jsonl"
        for row in rows:
            item = dict(row, offset=offset, **metadata)
            for phase in ("before", "after"):
                images = {
                    view: trajectory.image_path(source, name).read_bytes()
                    for view, name in row[phase]["images"].items()
                }
                item[phase] = dict(row[phase], images=images)
            yield item

    def windows():
        with tempfile.TemporaryDirectory() as tmp:
            trial = Path(tmp) / "trial"
            rows, stats, initial = run(original, trial)
            nominal = rows, initial
            selected = _select(original, change, rows) if variants is None else change
            options = variants or _variants(original, selected)
            baseline = _prefix(rows, selected["turn"])
            # Frame names from execute_actions are hashes of the encoded bytes.
            replay, _, repeated = run(original, Path(tmp) / "replay", prefix=initial)
            if initial != repeated:
                raise ValueError("state_restore_mismatch")
            if replay != rows:
                raise ValueError("原动作重放的画面、读数或回执不一致")
            metadata.update(parent_episode_id=rows[0]["episode_id"], change=selected)
            final = rows[-1]["after"]
            yield from record(trial, rows, stats, 0, options[0][1], final)
        for offset, value, lines in options[1:]:
            with tempfile.TemporaryDirectory() as tmp:
                trial = Path(tmp) / "trial"
                turn = selected["turn"]
                rows, stats, states = run(
                    lines, trial, prefix=initial[:turn], resume=continuation is not None
                )
                if _prefix(rows, turn) != baseline:
                    raise ValueError("对照分支的前缀或起点与原动作不一致")
                if capture:
                    repair = None
                    if continuation is not None:
                        repaired = Path(tmp) / "repair"
                        commands_c = lines[:turn] + recovery + lines[turn:]
                        replay, rec_stats, restored = run(
                            commands_c, repaired, prefix=states[: turn + 1], resume=True
                        )
                        repair = replay, restored
                    segments.extend(
                        _native_segments(
                            nominal,
                            (rows, states),
                            repair,
                            change=selected,
                            offset=offset,
                            budget=budget,
                            recovery=recovery,
                            suffix=lines[turn:],
                        )
                    )
                yield from record(trial, rows, stats, offset, value, final)
                if continuation is not None:
                    yield from record(
                        repaired, replay, rec_stats, offset, value, final, repaired=True
                    )

    trajectory.write_trajectory(
        out, windows(), fork_segments=segments if capture else None
    )
    if capture:
        metadata.update(
            verification_level="physical" if verify_physical else "observed",
            same_state_verified=verify_physical,
        )
    if continuation is not None:
        metadata.update(continuation=summarize_continuations(segments), repairs=repairs)
    return {
        "question_id": question,
        **metadata,
        "replay_verified": True,
        "branches": branches,
        "recorded": sum(b["recorded"] for b in branches + repairs),
    }
