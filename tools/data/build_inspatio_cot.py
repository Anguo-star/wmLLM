"""Collect paired PiPER lift examples. Run under inspatio-py312 with a local VLM endpoint."""

import argparse
import base64
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from wmllm.agent.backends.openai_api import OpenAICompatiblePolicyClient
from wmllm.api import (
    ActionChunk,
    BimanualSkill,
    FineARTEeDeltaProtocol,
    SimProbe,
    TaskSpec,
    ThinkMode,
    format_sim_probe,
    parse_causal_response,
    render_causal_response,
)

PROTO = FineARTEeDeltaProtocol(position_unit="mm", dynamic_views=True)
SIDES = ("left", "right")
GOAL = "本轮目标是把已对准的商品抓起并保持，暂不移向篮子。"
PROPOSE = """你在操作双臂仿真机器人。根据眼前画面和本体状态，给出一次抓取提案。
arm 选 left 或 right。close_mm 是夹爪从当前开度收拢的毫米数，取 5 到 80 的整数，越大收得越多。
lift 选 vertical（垂直上移 140 毫米）或 tilt（改变腕部姿态，向前并向上移动 140 毫米）。
只输出一个 JSON 对象，字段为 arm、close_mm、lift。"""
SENSOR = """静置后，实测开度减去目标开度是夹爪未能继续闭合的距离。
差值接近零说明夹爪已闭合到空载目标，可能抓空或滑落。明显正差可能有物体撑住。两种情况都要核对画面。"""
REVIEW = (
    SENSOR
    + """第一张为共同起点，后两张为 A 和 B 的静置结果。判断哪张图的商品仍被夹爪提离桌面。
若因遮挡难以辨别，请结合开度差复核。不要根据绝对开度或图片顺序判断。无法确认时选 uncertain。
只输出 JSON。object 取 red_can、green_bottle 或 uncertain，held 取 A、B 或 uncertain。"""
)


def ask(client, system, user, frames):
    raw = client.generate(
        [{"role": "system", "content": system}, {"role": "user", "content": user}], frames
    ).text
    try:
        reply = json.loads(raw)
    except ValueError:
        reply = None
    return reply if isinstance(reply, dict) else {"invalid": raw}


def prefix(batch, task):
    # Stop before the first closing command. Do not pass the continuation to the agent.
    with np.load(batch / "traces" / f"{task.seed}.npz") as trace:
        rows = trace["commands"]
    grips = rows.reshape(len(rows), len(SIDES), -1)[:, :, -1]
    closing = np.argwhere(grips < grips[0] - 1)
    if not len(closing) or closing[0, 0] == 0:
        raise ValueError("No pre-grasp checkpoint")
    i, side = closing[0]
    return ActionChunk.from_vectors(rows[:i]), SIDES[side]


def payload(arm, close, lift):
    if (
        arm not in SIDES
        or type(close) is not int
        or not 5 <= close <= 80
        or lift not in ("vertical", "tilt")
    ):
        raise ValueError("Invalid lift proposal")
    move = ["move z +140"]
    if lift == "tilt":
        # Mirrored PiPER workcell. The right base is offset and yawed.
        offset = ["rotate pitch +4", "move x -8"] if arm == "right" else []
        move = ["rotate roll +20", *offset, "move y +44", *move]

    def step(commands):
        return {"left": ["wait"], "right": ["wait"], arm: commands}

    return {"progress": "抓起并保持", "steps": [step([f"grip -{close}"]), step(move)]}


def outcome(peak, final, sustained):
    if sustained and final >= 80:
        return "progressed"
    if final < 5:
        if peak >= 30:
            return "slipped_or_dropped"
        if peak < 5:
            return "missed_grasp"
    return "uncertain"


def branch(worker, action, side, *, render=True):
    from wmllm.env.inspatio.audit import contacts
    from wmllm.env.inspatio.worker import _frame

    env = worker.env
    with contacts(env) as (contact, phase):
        phase[0] = "lift"
        worker.step(PROTO.parse_response(json.dumps(action)))
        grade = worker.rpc_finalize()
    # Native lift_ok remembers the best window. Require continued support after settling.
    final = 1000 * (env._bundle.item_aabb()[0][2] - env._item_z0)
    peak = grade["metrics"]["max_lift_mm"]
    held = grade["metrics"]["lift_ok"] and env._lift_run > 0
    result = outcome(peak, final, held)
    observed = env._make_obs()
    depth = abs(min(contact["contact_mm"].values()))
    if not grade["safety_passed"] or depth > 2:
        result = "uncertain"
    return {
        "action": action,
        "opening_mm": round(1000 * observed.gripper_pos[side], 2),
        "outcome": result,
        "peak_mm": peak,
        "final_mm": round(float(final), 2),
        "hold_s": grade["metrics"]["lift_hold_s"],
        "penetration_mm": depth,
        "violations": grade["violations"],
    }, _frame(observed, "front") if render else None


def save_frame(folder, name, frame):
    path = folder / f"{name}.png"
    path.write_bytes(base64.b64decode(frame.image_base64))
    return str(path.relative_to(folder.parent))


def select_pair(trials):
    # Match on arm and change only one decision. Prefer a comparison with the first proposal.
    pairs = []
    for i, a in enumerate(trials):
        for j, b in enumerate(trials):
            if a["outcome"] != "progressed" or b["outcome"] not in (
                "missed_grasp",
                "slipped_or_dropped",
            ):
                continue
            if sum(x != y for x, y in zip(a["plan"], b["plan"])) == 1:
                pairs.append((0 not in (i, j), b["outcome"] != "slipped_or_dropped", i, j))
    return min(pairs)[2:] if pairs else None


def episode(worker, client, batch, folder, task):
    commands, side = prefix(batch, task)

    def reset():
        worker.reset(replace(task, init_kwargs={**task.init_kwargs, "views": []}))
        worker.views = ["front"]
        return worker.step(commands).observation

    start = reset()
    user = PROTO.render_user(replace(task, instruction=task.instruction + GOAL), start, turn=1)
    question = user.split("Return one JSON object")[0]
    proposal = ask(client, PROPOSE, question, start.frames)
    record = {
        "seed": task.seed,
        "task_id": task.task_id,
        "split": task.init_kwargs["split"],
        "checkpoint": start.step_index,
        "image": save_frame(folder, f"{task.seed}-before", start.frames[0]),
        "proposal": proposal,
        "user": user,
        "arm": side,
        "trials": [],
        "pinch_cm": [round(x / 10, 2) for x in start.arms[side].position_mm],
    }

    def plan(reply):
        action = (reply.get("close_mm"), reply.get("lift"))
        try:
            payload(reply.get("arm"), *action)
        except ValueError:
            return None
        return action if reply["arm"] == side else None

    first = plan(proposal)
    if first is None:
        return {**record, "rejected": "invalid_proposal_or_arm"}
    pictures = []
    plans = {}

    def run(candidate):
        if candidate in plans:
            return plans[candidate]
        if plans:
            check = reset()
            if check.arms != start.arms or check.frames != start.frames:
                raise RuntimeError("Counterfactual initial observation mismatch")
        worker.views = []
        i = len(plans)
        result, frame = branch(worker, payload(side, *candidate), side)
        pictures.append(frame)
        record["trials"].append(
            {**result, "plan": list(candidate), "image": save_frame(folder, f"{task.seed}-{i}", frame)}
        )
        plans[candidate] = i
        return i

    def sensor(i):
        trial = record["trials"][i]
        target = start.arms[side].carriage_mm - trial["plan"][0]
        measured = trial["opening_mm"]
        return f"实测减目标 = {measured - target:+.1f} 毫米（实测 {measured:.1f}，目标 {target:.1f}）。"

    run(first)
    # Replan from the same checkpoint. Supply only observable feedback, never the judge.
    feedback = question + "\n刚才的动作 " + json.dumps(proposal, ensure_ascii=False)
    feedback += (
        "\n静置后的画面 <image> "
        + sensor(0)
        + "回到第一张图的起点再试。若商品已稳稳提起就保持方案，否则改变收拢量或抬升方式。"
    )
    feedback += SENSOR + "如已收拢却未保持住商品，可尝试另一种抬升方式。"
    retry = ask(client, PROPOSE, feedback, [*start.frames, pictures[0]])
    changed = plan(retry)
    record.update(retry=retry, second_index=run(changed) if changed else None)
    for control in ((75, "tilt"), (10, "tilt"), (75, "vertical")):
        run(control)
    pair = select_pair(record["trials"])
    if pair is None:
        return {**record, "rejected": "no_controlled_contrast"}
    win, lose = pair
    # Withhold scores, object state and task identifiers. Only images and gripper I/O are visible.
    order = [win, lose] if (task.seed // 4) % 2 else [lose, win]

    def judge(indices):
        return ask(
            client,
            REVIEW,
            f"起点<image> A<image> B<image>\nA 组 {sensor(indices[0])}\nB 组 {sensor(indices[1])}",
            [start.frames[0], *(pictures[i] for i in indices)],
        )

    review = judge(order)
    reverse = judge(order[::-1])
    record.update(order=order, review=review, reverse=reverse, win=win, lose=lose)
    if review.get("held") != "AB"[order.index(win)] or reverse.get("held") != "BA"[order.index(win)]:
        return {**record, "rejected": "disagree_on_lift"}
    expected = {"obj_000022": "red_can", "obj_000010": "green_bottle"}.get(task.task_id.split("-")[0])
    if not expected or not all(answer.get("object") == expected for answer in (review, reverse)):
        return {**record, "rejected": "unconfirmed_object"}
    return record


def verify_trials(worker, batch, task, record):
    """Recheck proposals and controls. Only the chosen pair determines whether to export."""
    commands, side = prefix(batch, task)
    for index, trial in enumerate(record["trials"]):
        worker.reset(replace(task, init_kwargs={**task.init_kwargs, "views": []}))
        worker.step(commands)
        worker.env._bundle.model.opt.timestep *= 0.5
        check, _ = branch(worker, trial["action"], side, render=False)
        trial["half_step"] = check
        if index in (record.get("win"), record.get("lose")) and check["outcome"] != trial["outcome"]:
            record.setdefault("rejected", "step_sensitive")


def run_group(opts, tasks):
    from wmllm.env.inspatio.worker import PiperWorker

    client = OpenAICompatiblePolicyClient(
        base_url=opts.base_url,
        model_name=opts.model,
        stream=False,
        temperature=0,
        max_tokens=100,
        timeout_s=150,
        extra_body={"response_format": {"type": "json_object"}},
    )
    worker = PiperWorker()
    try:
        for task in tasks:
            result = episode(worker, client, opts.batch, opts.out / "images", task)
            verify_trials(worker, opts.batch, task, result)
            (opts.out / "audit" / f"{task.seed}.json").write_text(json.dumps(result, ensure_ascii=False))
            print(
                task.seed,
                result["proposal"],
                [r["outcome"] for r in result["trials"]],
                result.get("review"),
                result.get("rejected", "accepted"),
                flush=True,
            )
    finally:
        worker.close()


def paired_rows(record):
    """Write only verified, matched action targets. Future images stay in the audit directory."""
    if record.get("rejected") or record["split"] != "train":
        return
    arm = record["arm"]
    name = "红罐" if record["review"]["object"] == "red_can" else "绿瓶"
    hand = "左臂" if arm == "left" else "右臂"
    win, lose = (record["trials"][record[k]] for k in ("win", "lose"))
    if any(t.get("half_step", {}).get("outcome") != t["outcome"] for t in (win, lose)):
        raise ValueError("Missing or inconsistent half-step check")

    def describe(t):
        close, lift = t["plan"]
        move = "垂直上提" if lift == "vertical" else "带倾角向前上方提起"
        return f"收拢 {close} 毫米后{move}"

    failure = "没有明显抬起" if lose["outcome"] == "missed_grasp" else "一度抬起，随后掉回桌面"
    lines = [
        f"{hand}已对准{name}，目标是让商品随手抬起并保持。",
        f"若{describe(lose)}，商品{failure}。",
        f"选择{describe(win)}，再检查商品是否一直离开桌面。",
    ]
    for style, mode in [("free", ThinkMode.SLOW_FREE), ("sim", ThinkMode.SLOW)]:
        text = lines.copy()
        if style == "sim":
            for idx, t, verdict in [(1, lose, "reject"), (2, win, "commit")]:
                cmds = t["action"]["steps"][1][arm]
                move = {c.split()[1]: float(c.split()[2]) / 10 for c in cmds if c.startswith("move")}
                skill = BimanualSkill(
                    kind="grasp",
                    arm=arm,
                    target=name,
                    pos_cm=tuple(record["pinch_cm"]),
                    delta_cm=tuple(move.get(axis, 0.0) for axis in "xyz"),
                )
                probe = SimProbe(
                    skill=skill,
                    pred_outcome=t["outcome"],
                    verdict=verdict,
                    from_step=0,
                    steps_mm=t["action"]["steps"],
                )
                text[idx] += "\n" + format_sim_probe(probe)
        answer = render_causal_response("\n".join(text), win["action"])
        parsed = parse_causal_response(answer, protocol=PROTO, require_reasoning=True)
        if parsed.action.steps != PROTO.parse_response(json.dumps(win["action"])).steps:
            raise ValueError("Action target changed during formatting")
        yield (
            style,
            {
                "sample_id": f"{record['task_id']}-lift-{style}",
                "scene_id": record["task_id"],
                "cot_style": style,
                "sample_type": "lift_contrast",
                "images": [record["image"]],
                "messages": [
                    {"role": "system", "content": PROTO.render_system(think_mode=mode)},
                    {"role": "user", "content": record["user"]},
                    {"role": "assistant", "content": answer},
                ],
            },
        )


def export(opts, tasks):
    records = [json.loads((opts.out / "audit" / f"{t.seed}.json").read_text()) for t in tasks]
    pairs = [r for r in records if not r.get("rejected")]
    if opts.split == "train":
        rows = {"free": [], "sim": []}
        for r in pairs:
            for style, row in paired_rows(r):
                rows[style].append(row)
        for style, data in rows.items():
            with (opts.out / f"sft_{style}_cot.jsonl").open("w") as f:
                for row in data:
                    print(json.dumps(row, ensure_ascii=False), file=f)
    summary = {
        "model": opts.model,
        "split": opts.split,
        "tasks": len(tasks),
        "trials": sum(len(r["trials"]) for r in records),
        "first_held": sum(
            1 for r in records if r["trials"] and r["trials"][0]["outcome"] == "progressed"
        ),
        "second_held": sum(
            1
            for r in records
            if r.get("second_index") is not None
            and r["trials"][r["second_index"]]["outcome"] == "progressed"
        ),
        "contrasts": sum("review" in r for r in records),
        "verified": len(pairs),
    }
    (opts.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    opts = parser.parse_args()
    tasks = [
        TaskSpec.from_dict(json.loads(line))
        for line in (opts.batch / f"{opts.split}.jsonl").read_text().splitlines()
    ]
    if not tasks or opts.workers < 1 or len({t.seed for t in tasks}) != len(tasks):
        parser.error("Expected unique tasks and positive worker count")
    if any(t.init_kwargs["split"] != opts.split or not t.init_kwargs.get("batch") for t in tasks):
        parser.error("Use a verified manifest from this split")
    opts.out.mkdir(parents=True, exist_ok=False)
    (opts.out / "images").mkdir()
    (opts.out / "audit").mkdir()
    n = min(len(tasks), opts.workers)
    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(run_group, opts, tasks[i::n]) for i in range(n)]
        for job in jobs:
            job.result()
    export(opts, tasks)


if __name__ == "__main__":
    main()
