"""Build separate blind questions, physical evidence and reviewed chat_files rows.

Run with --real (published training/cot_actions.jsonl), --sim (world_state_records.jsonl
with --render-outcomes), --online (serial online.jsonl) and/or --trajectory
(recorded sim or real action windows, posthoc only). Repeat options
for additional files. --holdout takes FAST audit/*.jsonl, Trossen
val/rlvr_manifest.jsonl or online.jsonl. --splits takes {"train":["layout:..."],"holdout":
["fineart:52"]}. Undeclared groups stay review-only. Reserve all evaluation
families before running. Aliases and exact layout matches are joined transitively.

Give each blind annotator only one describe.jsonl, decide.jsonl or predict.jsonl question
and the images it lists. Keep posthoc.jsonl for a separate retrospective pass.
evidence.jsonl links each posthoc input_id to measurements and reasons for
optional review. It is never included in any question or training example.
Optional --answers rows are {input_id,author,answer}
for descriptions and predictions. Use --posthoc separately for result annotations.
Repeat --answers, --posthoc or --reviews for independent files.
Only sft_posthoc.jsonl can contain post-action views. Actions come exclusively from the original
online public reply. Student turns, takeovers, retries and controls are evidence only.
episodes.jsonl counts autonomous recovery only after an executed error, continued control
in the same episode and simulator-confirmed success. Rejected requests stay separate.
Rerun to create review.jsonl for a separate reviewer.
Record {proposal_id,reviewer,verdict:"approved"|"rejected",evidence} in
--reviews and rerun with identical data, splits and answers in a new --out.
Each simulated parent contributes at most one approved prediction. Rotate
with --variant instead of giving a four-branch parent four times the weight.
Identity checks cannot establish independent sessions or semantic correctness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.dataset.cot.evidence import complete_views, evidence, number, valid_pose
from wmllm.dataset.fineart_fast import CAMERAS
from wmllm.env.bimanual_code.env import layout_key
from wmllm.workflow.native.motion import waypoints

from . import trajectory
from .records import actor_for, correction_trigger, public


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def read(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                yield number, json.loads(line)


def reviews_by_proposal(paths):
    values = {}
    for path in paths:
        for line_no, row in read(path):
            if row["proposal_id"] in values:
                raise ValueError(f"{path}:{line_no} duplicate proposal_id")
            values[row["proposal_id"]] = row
    return values


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def layout(name, state):
    return "trossen:" + digest(layout_key(name, state))


def aliases(kind, row):
    require(isinstance(row, dict), "expected a JSON object per record")
    if kind == "real":
        require(row["source"]["dataset_id"] == "FineART", "expected FineART action export")
        return ["fineart:" + str(int(row["source"]["episode_id"]))]
    if kind == "trajectory":
        return trajectory.aliases(row) or ["trajectory:" + digest(row)]
    keys = []
    if row.get("source_episode_index") is not None:
        keys.append("fineart:" + str(int(row["source_episode_index"])))
    if kind == "online":
        require(row["layout_id"] and row["episode_id"], "missing online group")
        if row.get("source_scene_id"):
            keys.append("scene:" + row["source_scene_id"])
        if row.get("source_layout_id"):
            keys.append("layout:" + row["source_layout_id"])
        if row.get("parent_episode_id"):
            keys.append("online:" + row["parent_episode_id"])
        return keys + ["layout:" + row["layout_id"], "online:" + row["episode_id"]]
    return keys + [layout(row["scenario_name"], row["before_state"]),
                   "scene:" + row["scene_id"], "fork:" + row["fork_group_id"]]


def split_groups(args, rows):
    splits = json.loads(args.splits.read_text()) if args.splits else {}
    require(not splits.keys() - {"train", "holdout"}, "unknown split")
    require(all(isinstance(values, list) and all(isinstance(v, str) and v for v in values)
                for values in splits.values()), "expected lists of group aliases")
    reserved = set(splits.get("holdout", []))
    for path in args.holdout:
        found = False
        for _, r in read(path):
            found = True
            if "episode" in r:
                reserved.add("fineart:" + str(int(r["episode"])))
            elif "environment" in r and "action" in r:
                reserved.update(aliases("trajectory", r))
            elif "layout_id" in r:
                reserved.update(aliases("online", r))
            else:
                kw = r["init_kwargs"]
                reserved.add(layout(kw["scenario_name"], kw["state_0"]))
                scene = (r.get("metadata") or {}).get("scene_id") or r.get("task_id")
                if scene:
                    reserved.add("scene:" + scene)
        require(found, f"empty holdout file: {path}")

    # A twin can bridge two already seen groups. Resolve all links before sampling.
    groups = {}
    for kind, path, line, row in rows:
        try:
            keys = aliases(kind, row)
        except (ValueError, TypeError) as exc:
            if kind == "trajectory":
                raise ValueError(f"{path.name} 第 {line} 行轨迹无效，{exc}") from exc
            raise
        if keys[0] in groups and groups[keys[0]].issuperset(keys):
            continue
        merged = set(keys).union(*(groups.get(k, ()) for k in keys))
        for k in merged:
            groups[k] = merged
    train = set(splits.get("train", []))
    states = {}
    for key, keys in groups.items():
        if key not in states:
            split = "holdout" if reserved & keys else "train" if train & keys else "review"
            group = {"aliases": sorted(keys), "split": split}
            states.update(dict.fromkeys(keys, group))
    return states


def select_real(rows, groups, limit):
    """Round-robin by episode, with a deterministic within-episode ordering."""
    episodes = defaultdict(dict)
    for kind, _, _, row in rows:
        if kind == "real":
            episode = aliases(kind, row)[0]
            if groups[episode]["split"] != "holdout":
                episodes[episode].setdefault(row["state_before"]["frame"], digest(row))
    ranked = [(n, digest(ep), windows[t]) for ep, windows in episodes.items()
              for n, t in enumerate(sorted(windows, key=digest))]
    return {key for _, _, key in sorted(ranked)[:limit]}


def image_set(root, source, paths, *, imported=False):
    require(paths and isinstance(paths, list), "missing images")
    images = []
    for path in paths:
        frame = trajectory.image_path(source, path) if imported else source.parent / path
        png = imported and frame.suffix.lower() == ".png"
        images.append(trajectory.save_frame(root, frame.read_bytes(), png=png))
    return images


def question(text, images, task, state):
    user = "<image>\n" * len(images) + encode({"task": public(task), **state})
    require(user.count("<image>") == len(images), "unexpected image tag")
    body = {"messages": [{"role": "system", "content": text}, {"role": "user", "content": user}],
            "images": images}
    return {"input_id": digest(body), **body}


DESCRIBE = "仅描述当前多视角画面中的物体位置、夹持、支撑与不确定之处。"
PREDICT = "根据当前证据和给定指令预测执行后的接触、支撑、位移及可能的失败。注明不能确认的事实。"
POSTHOC = ("先看动作前的画面，再看同组动作后的画面。只报告证据支持的夹持、支撑、位移与未确认变化，"
           "区分请求、实际执行和测量。不要从短暂末态推断长期稳定，也不要替执行者补写意图。")
NATIVE = ("输出三行公开记录。第一行写观察 当前证据和偏差，第二行写预期 本轮可检验的变化，"
          "第三行写动作 绝对目标点 JSON 数组。"
          "每点可含 left 和 right，世界系 [x,y,z,roll,pitch,yaw,开度]，单位毫米和度，null 保持。"
          "每轮 1 至 8 点。可加 line 或 ptp 前缀。")


def real_packet(row, images, record):
    before, result, action = row["state_before"], row["result"], row["action"]
    start, end = before["frame"], result["confirmed_frame"]
    require(start == action["start_frame"] and start < result["action_end_frame"] <= end,
            "inconsistent action times")
    require(all(m["confirmed_frame"] <= start for m in before["prior_memory"]), "future memory")

    def view(state, t):
        evidence = state["evidence"]
        require(evidence and all(item["frame"] == t for item in evidence), "mistimed evidence")
        return images([item["image"] for item in evidence])

    # The global writer saw later frames. Keep even their prior-memory prose out.
    arms = {}
    for side in ("left", "right"):
        grip = before["grippers"][side]
        pos, gap = grip["position_mm"], grip["carriage_mm"]
        require(len(pos) == 3 and all(map(number, [*pos, gap])), "invalid gripper measurement")
        arms[side] = {"position_mm": pos, "carriage_mm": gap}
    record.update(mode="posthoc", record_id=row["record_id"], frame=start, confirmed_frame=end,
                  outcome=result.get("outcome"), images_after=view(result, end))
    views = view(before, start)
    measured = {e["id"]: {k: v for k, v in e["parameters"].items() if k.startswith("observed_")}
                for e in action["effectors"]}
    evidence = {"before_count": len(views), "start_frame": start, "confirmed_frame": end, "arms": arms,
                "action_end_frame": result["action_end_frame"], "observed_motion": measured, "command": None}
    return {"describe": question(DESCRIBE, views, row["task"], {"arms": arms}),
            "posthoc": question(POSTHOC, views + record["images_after"], row["task"], evidence)}


def sim_packet(row, images, record):
    execution = row.get("ee_delta_execution") or {}
    unit = execution["position_unit"]
    steps = execution["requested_action"]["steps"]
    FineARTEeDeltaProtocol(position_unit=unit).parse_response(encode({"steps": steps}))
    count = execution["executed_steps"]
    require(type(count) is int and 0 <= count <= len(steps), "invalid execution count")
    require(len(row["images_before"]) == len(execution["images_after"]) == 4, "incomplete views")
    record.update(mode="scripted", branch=row["branch_id"], branch_type=row["branch_type"],
                  scene_id=row["scene_id"], fork_group_id=row["fork_group_id"], scenario_name=row["scenario_name"],
                  requested_steps=len(steps), executed_steps=count, task_success=execution.get("task_success"),
                  error=execution["error"], images_after=images(execution["images_after"]),
                  measured_state=execution.get("after_state"))
    arms = {}
    for side in ("left", "right"):
        arm = row["arms_before"][side]
        arms[side] = {key: arm[key] for key in ("position_mm", "quaternion_xyzw", "carriage_mm")}
        require(all(map(number, [*arm["position_mm"], *arm["quaternion_xyzw"], arm["carriage_mm"]])),
                "invalid arm state")
    state = {"arms": arms, "views": [name for name, _ in CAMERAS]}
    views = images(row["images_before"])
    plan = dict(state, command={"steps": steps, "move_unit": unit, "rotate_unit": "deg",
                                "grip_delta_unit": "mm"})
    # Object coordinates from the engine belong only to the independent reviewer.
    evidence = dict(plan, before_count=len(views), executed_steps=count, error=execution["error"])
    return {"predict": question(PREDICT, views, row["task"], plan),
            "posthoc": question(POSTHOC, views + record["images_after"], row["task"], evidence),
            "decide": question("根据当前画面和实测选择下一步，说明可见依据和预期变化。", views, row["task"], state)}


def original_question(packet, images, before, history):
    """Use only a captured, serial user request with known camera provenance."""
    require(packet["step"] == before["step"], "wrong request timestep")
    messages = packet["messages"]
    require(len(messages) == 1 and messages[0]["role"] == "user", "unexpected conversation")
    text = messages[0]["content"]
    paths = packet["images"]
    require(isinstance(paths, list) and text.count("<image>") == len(paths), "image placeholder mismatch")
    public(text.replace("<image>", ""))
    current = list(before["images"].values())
    require(paths in (current, history + current), "unverified request images or order")
    body = {"messages": [{"role": "user", "content": text}], "images": images(paths)}
    return {"input_id": digest(body), **body}


def online_packet(row, images, record, episodes):
    episode, turn = row["episode_id"], row["turn"]
    mode, previous, history = episodes.get(episode, ("autonomous", None, []))
    # A broken prefix must not turn a later command into a clean first turn.
    episodes[episode] = ("reference", row, [])
    levels = ["autonomous", "hinted", "takeover", "correction", "reset_retry", "counterfactual", "reference"]
    actor = actor_for(public(row["model"]), row.get("actor"))
    claimed = row["mode"]
    if claimed == "correction":
        require(row.get("parent_episode_id") and row.get("corrected_turn") and
                row.get("correction_reason") in ("rejection", "execution_error", "goal_failed"),
                "missing correction source")
        if previous is None:
            history = row.get("prior_images", [])
    if row.get("calibrated") or row.get("calibration") or row["feedback"].get("calibration"):
        mode = "reference"
    if row.get("reset") or row.get("history"):
        mode = max((mode, "reset_retry"), key=levels.index)
    elif row.get("guidance"):
        mode = max((mode, "hinted"), key=levels.index)
    if previous and (row["model"] != previous["model"] or
                     actor != actor_for(previous["model"], previous.get("actor"))):
        mode = max((mode, "takeover"), key=levels.index)
        if row.get("handoff_on_error") or previous.get("handoff_on_error"):
            reason = correction_trigger(previous["decision"]["action"], previous["feedback"])
            require(reason and actor == "teacher" and previous.get("actor") == "student"
                    and all(r.get("handoff_on_error") is True and not r.get("handoff_after")
                            and r.get("scheduled_teacher") == row["model"] for r in (previous, row)),
                    "missing evidence for teacher intervention")
            record["handoff"] = reason
        else:
            record["handoff"] = "scheduled" if row.get("handoff_after") == turn - 1 else "unscheduled"
    mode = max((mode, claimed), key=levels.index)
    record.update(mode=mode, reported_mode=claimed, turn=turn, model=row["model"], actor=actor,
                  episode_id=episode, parent_episode_id=row.get("parent_episode_id"), result=row.get("result"),
                  executed=row["executed"], feedback=row["feedback"])
    require(not row.get("parent_episode_id") or
            (row["parent_episode_id"] != episode and mode in ("correction", "reset_retry", "counterfactual", "reference")),
            "invalid parent episode")
    require(row.get("execution") == "serial", "nonserial")
    b, a, feedback = row["before"], row["after"], row["feedback"]
    require(type(turn) is int and (previous is not None or turn == 1), "missing first turn")
    unit = row.get("gripper_measurement") or "unknown"
    require(unit in ("single_finger", "total_opening", "unknown"), "unrecognized opening convention")
    state = {"step": b["step"], "grip_mm": b["grip"], "actual": b.get("actual"), "gripper_measurement": unit}
    require(type(b["step"]) is int and type(a["step"]) is int, "invalid control step")
    require(set(b["grip"]) == {"left", "right"} and all(map(number, b["grip"].values())),
            "bad gripper readings")
    if previous:
        require(previous["turn"] + 1 == turn and previous["after"] == b and not row.get("reset")
                and all(previous.get(k) == row.get(k) for k in ("layout_id", "task", "parent_episode_id")),
                "discontinuous turn")
        receipt = previous["feedback"]
        # Include the last public command and feedback, never a previous assistant message.
        state["previous"] = {"action": public(previous["decision"]["action"]),
                             "ticks": receipt["ticks"],
                             **{k: public(receipt[k]) for k in ("error", "warning", "diagnosis", "preview")
                                if isinstance(receipt.get(k), str) and receipt[k].strip()}}
        record["after_rejection"] = correction_trigger(state["previous"]["action"], receipt) == "rejection"
    require(set(b["images"]) == set(a["images"]) and b["images"], "missing online views")
    require(type(feedback["ticks"]) is int and feedback["ticks"] >= 0
            and a["step"] - b["step"] == feedback["ticks"]
            and row["executed"] is (feedback["ticks"] > 0), "inconsistent execution")
    camera_names = sorted(b["images"])
    state["views"] = camera_names
    record.update(images_after=images([a["images"][k] for k in camera_names]),
                  actual_after=a.get("actual"), end_step=a["step"])
    if row.get("terminal"):
        terminal = row["terminal"]
        require(terminal["step"] >= a["step"], "premature terminal frame")
        record["terminal_images"] = images([terminal["images"][k] for k in camera_names])
    views = images([b["images"][k] for k in camera_names])
    require(b.get("actual") is None or valid_pose(b["actual"]), "bad initial pose")
    if turn == 1 and b.get("actual"):
        record["start_evidence_id"] = digest([row.get("source_layout_id") or row["layout_id"], state, views])
    prior = list(b["images"].values()) if row["executed"] else history
    opening = row.get("opening_mm")
    if number(opening) and opening > 0:
        state["opening_mm"] = opening
    q = {"decide": question(NATIVE, views, row["task"], state)}
    if row.get("model_input"):
        original = original_question(row["model_input"], images, b, history)
        record["captured_request_id"] = original["input_id"]
        prompt = original["messages"][0]["content"]
        if "失败历史纠偏（已复现原记录）" in prompt:
            require(mode == "correction", "correction missing provenance")
        elif "上次尝试（已复位，仅供参考）" in prompt:
            mode = record["mode"] = max((mode, "reset_retry"), key=levels.index)
        elif "用户补充提示" in prompt or "用户标注参考图" in prompt:
            mode = record["mode"] = max((mode, "hinted"), key=levels.index)
        # Keep assisted requests in the source log, never in the blind question list.
        if mode == "autonomous":
            q["decide"] = original
            record["original_request"] = True
    decision = row["decision"]
    observation, expectation, action = (public(decision[k]) for k in ("observation", "expectation", "action"))
    preview = action.startswith(("check ", "plan ")) or bool(feedback.get("preview"))
    require(not ((preview or action == "stop") and row["executed"]), "nonmotion marked executed")
    record["preview"] = preview
    parts = [("复核", decision.get("previous_check") if previous else None), ("观察", observation),
             ("依据", decision.get("basis")), ("预期", expectation), ("动作", action)]
    terms = [(label, public(value)) for label, value in parts if value is not None]
    require(all(len(value.splitlines()) == 1 for _, value in terms), "multiline decision")
    record["reply"] = "\n".join(f"{label} {value}" for label, value in terms)
    evidence = dict(state, before_count=len(views), command=action, end_step=a["step"],
                    ticks=feedback["ticks"], error=feedback["error"], actual_after=a.get("actual"),
                    grip_after_mm=a.get("grip"))
    q["posthoc"] = question(POSTHOC, views + record["images_after"], row["task"], evidence)
    episodes[episode] = (mode, row, prior)
    if action == "stop" or preview or not row["executed"] or feedback["error"]:
        record["diagnostic"] = "nonmotion or rejected"
    elif mode != "autonomous":
        record["diagnostic"] = mode
    elif actor == "student":
        record["diagnostic"] = "student"
    elif feedback.get("failure_evidence"):
        record["diagnostic"] = "failure or uncertain outcome"
    elif (row.get("env_name") == "fineart_replay" or row["layout_id"].startswith("fineart_replay/")) and (
        row.get("source_episode_index") is None
    ):
        record["diagnostic"] = "missing source episode"
    elif not record.get("original_request"):
        record["diagnostic"] = "missing original request"
    elif not (valid_pose(b.get("actual")) and valid_pose(a.get("actual")) and "opening_mm" in state
              and unit != "unknown" and complete_views(row)):
        record["diagnostic"] = "incomplete readings"
    else:
        waypoints(action.partition(" ")[2] if action.startswith(("line ", "ptp ")) else action, b["grip"], opening)
        record["action_candidate"] = True
    return q


def episode_report(turns, online):
    """Conservative episode-level diagnosis, never an action label or a prompt."""
    first, _ = turns[0]
    last, record = turns[-1]
    mode = record.get("mode", "reference")
    result = last["result"] if isinstance(last.get("result"), dict) else {}
    verified = result.get("source") == "仿真检查" and result.get("label") in ("成功", "失败")
    success = result["label"] == "成功" if verified else None
    report = {
        "episode_id": first["episode_id"], "parent_episode_id": first.get("parent_episode_id"),
        "question_id": first.get("question_id"), "layout_id": first["layout_id"],
        "mode": mode, "turns": len(turns), "simulator_success": success,
        "handoffs": [r["turn"] for _, r in turns if r.get("handoff")],
        "handoff_reasons": [r["handoff"] for _, r in turns if r.get("handoff")],
        "handoff_after": first.get("handoff_after"),
        "handoff_on_error": first.get("handoff_on_error", False),
        "scheduled_teacher": first.get("scheduled_teacher"),
        "corrected_turn": first.get("corrected_turn"),
        "correction_reason": first.get("correction_reason"),
    }
    if mode == "counterfactual":
        parent = online.get(first.get("parent_episode_id"))
        start = turns[0][1].get("start_evidence_id")
        other = parent[0][1].get("start_evidence_id") if parent else None
        # Equal visible inputs do not prove equality of the hidden simulator state.
        report["same_observed_start"] = start == other if start and other else None
        report["same_state_verified"] = False
    # A dry run can fail without even issuing an action. A rejected command advances
    # no physical state. Neither is a demonstrated recovery from an executed error.
    failed, rejected, moved = [], [], []
    for row, r in turns:
        if "reply" not in r or r["preview"] or row["decision"]["action"].strip() == "stop":
            continue
        if row["feedback"]["error"]:
            (failed if row["executed"] else rejected).append(row["turn"])
        elif row["executed"]:
            moved.append(row["turn"])
    report.update(execution_errors=failed, rejections=rejected)
    if mode != "autonomous":
        category = mode
    elif success is False:
        category = "failed"
    elif success is None or not all(r.get("original_request") and "posthoc" in r["inputs"]
                                    and valid_pose(row["before"].get("actual"))
                                    and valid_pose(row["after"].get("actual")) for row, r in turns):
        category = "unverified"
    elif any(r["actor"] == "teacher" for _, r in turns):
        category = "teacher"
    elif failed and moved and failed[-1] < moved[-1]:
        category = "autonomous_recovery"
    elif rejected and moved and rejected[-1] < moved[-1]:
        category = "success_after_rejection"
    else:
        category = "no_verified_recovery"
    return dict(report, category=category)


def propose(record, questions, answers, reviews, approved):
    record["inputs"] = {kind: q["input_id"] for kind, q in questions.items()}
    candidates = []
    if record.get("action_candidate"):
        candidates.append(("decide", public(record["model"]), record["reply"]))
    for kind in ("describe", "predict", "posthoc"):
        if kind in questions:
            for author, answer in answers.get(record["inputs"][kind], {}).items():
                candidates.append((kind, author, answer))
    proposals = []
    for kind, author, answer in candidates:
        q = questions[kind]
        item = {"kind": kind, "author": author, "answer": answer}
        # Bind to the source contents and evidence, not their location on one machine.
        binding = {k: record[k] for k in ("source", "row_sha256", "inputs", "split")}
        key = item["proposal_id"] = digest([binding, item])
        review = reviews.pop(key, None)
        item["verdict"] = "pending"
        if review:
            reviewer = public(review["reviewer"])
            require(reviewer.casefold() != author.casefold(), "self-review")
            require(review["verdict"] in ("approved", "rejected"), "invalid verdict")
            item.update(reviewer=reviewer, verdict=review["verdict"], evidence=public(review["evidence"]))
            if item["verdict"] == "approved":
                require(record["split"] == "train", "approval outside training split")
                parent = record["inputs"]["decide"] if record["source"] == "sim" else q["input_id"]
                target = "sft_posthoc" if kind == "posthoc" else "sft_chat"
                approved[target][parent].setdefault(q["input_id"], {})[digest(answer)] = {
                    "messages": [*q["messages"], {"role": "assistant", "content": answer}],
                    "images": q["images"],
                }
        proposals.append(item)
    record["proposals"] = proposals


def rotate(inputs, variant):
    # Cycle through siblings before rotating independently approved teachers.
    cycle, i = divmod(variant, len(inputs))
    replies = inputs[sorted(inputs)[i]]
    return replies[sorted(replies)[cycle % len(replies)]]


def prepare(args, root):
    (root / "images").mkdir()
    rows = [(kind, path, i, row) for kind in ("real", "sim", "online", "trajectory")
            for path in getattr(args, kind, ()) for i, row in read(path)]
    require(rows, "no source records")
    groups = split_groups(args, rows)
    # Some importers attach the verdict only to the last turn. Earlier moves in
    # a failed run must not be promoted merely because their own receipt is clear.
    blocked = {
        row["episode_id"] for kind, _, _, row in rows
        if kind == "online" and row.get("result") is not None
        and (not isinstance(row["result"], dict) or row["result"].get("label") != "成功")
    }
    selected = select_real(rows, groups, args.real_limit) if args.real_limit else None
    early, late = defaultdict(dict), defaultdict(dict)
    for paths, answers in ((args.answers, early), (args.posthoc, late)):
        for path in paths:
            for _, answer in read(path):
                authors = answers[answer["input_id"]]
                name = public(answer["author"])
                require(name not in authors, "duplicate answer by same author")
                authors[name] = public(answer["answer"])
    reviews = reviews_by_proposal(args.reviews)
    answers = {**early, **late}
    approved = {name: defaultdict(dict) for name in ("sft_chat", "sft_posthoc")}
    episodes = {}
    online = defaultdict(list)
    prompts = {kind: {} for kind in ("decide", "describe", "predict", "posthoc")}
    stats = defaultdict(Counter)
    seen = set()
    forks = {}
    predictions = []

    def duplicate(kind, identity):
        if identity in seen:
            stats["duplicate_rows"][kind] += 1
            return True
        seen.add(identity)
        return False

    def write_evidence(row, record, following=None):
        if "posthoc" in record["inputs"]:
            item = evidence(row, record, following)
            evidence_stream.write(encode(item) + "\n")
            stats["evidence"][item["status"]] += 1
            stats["reasons"].update(item["reasons"])
            stats["output"]["evidence"] += 1

    with ((root / "review.jsonl").open("w", encoding="utf-8") as stream,
          (root / "evidence.jsonl").open("w", encoding="utf-8") as evidence_stream):
        stats["output"]["evidence"] = 0
        for kind, path, line, row in rows:
            stats["sources"][kind] += 1
            group = groups[aliases(kind, row)[0]]
            stats["splits"][group["split"]] += 1
            key = digest(row)
            if kind != "trajectory" and duplicate(kind, key):
                continue
            if group["split"] == "holdout":
                continue
            if kind == "real" and selected is not None and key not in selected:
                continue
            record = dict(group, source=kind, path=str(path.resolve()), line=line, row_sha256=key)

            def images(paths, path=path, imported=kind == "trajectory"):
                return image_set(root, path, paths, imported=imported)

            try:
                if kind == "online":
                    questions = online_packet(row, images, record, episodes)
                elif kind == "real":
                    questions = real_packet(row, images, record)
                elif kind == "trajectory":
                    views, state = trajectory.window(row, images, record)
                    # Two recordings can use identical local filenames for different images.
                    if duplicate(kind, (key, tuple(views))):
                        continue
                    questions = {"posthoc": question(POSTHOC, views, row["task"], state)}
                else:
                    questions = sim_packet(row, images, record)
            except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
                if kind == "trajectory":
                    raise ValueError(f"{path.name} 第 {line} 行轨迹无效，{exc}") from exc
                questions = {}
                record["diagnostic"] = str(exc)
            stats["selected"][kind] += 1
            if kind == "online":
                if row["episode_id"] in blocked and record.pop("action_candidate", False):
                    record["diagnostic"] = "failure or uncertain outcome"
                online[row["episode_id"]].append((row, record))
                stats["actors"][record.get("actor", "unknown")] += 1
            if kind == "sim" and questions:
                parent = questions["decide"]["input_id"]
                require(forks.setdefault(row["fork_group_id"], parent) == parent,
                        "sibling branches do not share a decision input")
            if kind == "sim":
                for field in ("parent_episode_id", "layout_id", "stage_id", "intervention_type"):
                    if field in row:
                        record[field] = row[field]
                # Use the public EE command and its own replay result, not the skill label.
                prediction = questions.get("predict")
                if prediction is None:
                    # Invalid packets still participate in leakage and missing-label checks.
                    execution = row.get("ee_delta_execution")
                    request = execution.get("requested_action") if isinstance(execution, dict) else None
                    prediction = {"task_type": "predict", "task": row.get("task"),
                                  "command": {"steps": request.get("steps") if isinstance(request, dict) else None}}
                predictions.append({**record, **prediction})
            for task, q in questions.items():
                prompts[task][q["input_id"]] = q
            propose(record, questions, answers, reviews, approved)
            if kind != "online":
                write_evidence(row, record)
            stats["modes"][record.get("mode", "unknown")] += 1
            if "diagnostic" in record:
                stats["diagnostics"][record["diagnostic"]] += 1
            for item in record["proposals"]:
                stats["proposals"][item["verdict"]] += 1
            stream.write(encode(record) + "\n")
        for turns in online.values():
            for i, (row, record) in enumerate(turns):
                following = turns[i + 1][1] if i + 1 < len(turns) else None
                write_evidence(row, record, following)
    require(not reviews, "unknown or stale proposal_id")
    require(not (early.keys() - (prompts["describe"].keys() | prompts["predict"].keys())),
            "unknown or unsupported answer input_id")
    require(not (late.keys() - prompts["posthoc"].keys()), "unknown or unsupported posthoc input_id")
    for name, parents in approved.items():
        prompts[name] = {key: rotate(variants, args.variant) for key, variants in parents.items()}
    prompts["episodes"] = {k: episode_report(v, online) for k, v in online.items()}
    stats["episodes"].update(r["category"] for r in prompts["episodes"].values())
    def write_outputs(outputs):
        for name, records in outputs.items():
            stats["output"][name] = len(records)
            with (root / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
                for row in records.values():
                    stream.write(encode(row) + "\n")

    exports = {name: prompts.pop(name) for name in approved}
    write_outputs(prompts)
    if getattr(args, "sim", None) or predictions:
        from wmllm.eval.blind_shortcut import BlindShortcutGate

        # rotate() can introduce a new bias even when every sibling pair was balanced.
        by_input = {}
        for prediction in predictions:
            key = prediction.get("input_id")
            previous = by_input.setdefault(key, prediction)
            if previous.get("task_success") != prediction.get("task_success"):
                by_input[key] = dict(prediction, task_success=None)
        selected = []
        for example in exports["sft_chat"].values():
            key = digest({"images": example["images"], "messages": example["messages"][:-1]})
            if key in by_input:
                selected.append(by_input[key])
        gate = BlindShortcutGate(getattr(args, "blind_gate_policy", None))
        result = gate.check(predictions, root, selected=selected,
                            formal_release=getattr(args, "formal_release", False))
        stats["blind_gate"] = {k: result[k] for k in ("status", "policy_version", "input_digest")}
    write_outputs(exports)
    report = json.dumps(stats, indent=2, ensure_ascii=False)
    (root / "summary.json").write_text(report + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("real", "sim", "online", "trajectory", "holdout", "answers", "posthoc", "reviews"):
        parser.add_argument("--" + name, type=Path, action="append", default=[])
    parser.add_argument("--formal-release", action="store_true")
    parser.add_argument("--blind-gate-policy", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--real-limit", type=int, help="Sample at most N windows round-robin by episode")
    parser.add_argument("--variant", type=int, default=0, help="Rotate approved siblings within each parent")
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    args = parser.parse_args(argv)
    require(args.real_limit is None or args.real_limit > 0, "expected positive --real-limit")
    require(args.variant >= 0, "expected nonnegative --variant")
    require(not args.out.exists(), "output already exists")
    # Our shared drive refuses directory renames. Reserve a new path exclusively
    # and write summary.json last so interrupted batches cannot look complete.
    args.out.mkdir(parents=True)
    print(prepare(args, args.out))
