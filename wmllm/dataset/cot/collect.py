"""Collect serial, native VL turns through the console or read its saved HTML offline.

Use --question ID --correct-from online.jsonl --parent-episode-id ID --failure-turn N to continue a failed trial.
Use --actor student --teacher MODEL --handoff-on-error for intervention after an error.
Use --handoff-after N instead for a scheduled switch on turn N+1.
Use --mode reset_retry|counterfactual --parent-episode-id ID for separate runs.
"""

import argparse
import base64
import json
from copy import copy
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path

from .correction import Continuation, episode_id, load_failure
from .records import actor_for, correction_trigger, public, validate_handoff


def _check_selection(selection):
    if selection.get("purpose") in ("official", "trial", "verify") or "evaluation" in selection:
        raise ValueError("受控评测回放不可导入 CoT 采集")


def replay(path):
    # Parse the inert data block only. Never execute the page or reconnect to its API.
    tag = '<script id="record" type="application/json">'
    _, found, payload = path.read_text(encoding="utf-8").partition(tag)
    if not found:
        raise ValueError(f"{path} 不是操作台回放")
    data = json.loads(payload.partition("</script>")[0])["data"]
    _check_selection(data.get("selection", {}))
    return data


def frame_path(raw):
    return f"frames/{sha256(raw).hexdigest()}.jpg"


def snapshot(frame, actual, root):
    images = {}
    for view, image in frame["images"].items():
        raw = base64.b64decode(image, validate=True)
        # Camera names and episode IDs from an imported page never enter file paths.
        path = root / frame_path(raw)
        if not path.exists():
            path.write_bytes(raw)
        images[view] = path.relative_to(root).as_posix()
    return {
        "step": frame["step"],
        "time": frame.get("time"),
        "grip": frame.get("grip"),
        "images": images,
        "actual": actual,
    }


def turns(data, root, *, reference=False):
    """Join an accepted action to the picture BEFORE its turn and the resulting receipt."""
    selection = data["selection"]
    _check_selection(selection)
    if selection.get("programming") or selection["model"] == "script":
        raise ValueError("策略代码不能标成原生决策")
    if selection.get("execution", "serial") != "serial" or any(
        e["kind"] == "duplex" for e in data["events"]
    ):
        raise ValueError(
            "在途预判与交接观测时间不同，请单独保留回放。采集普通决策请选择执行完再想"
        )
    model = selection["model"]
    if model == "api":
        model = "api:" + selection["name"]
    actor = actor_for(model, selection.get("actor"))
    effort = selection.get("effort")
    mode = selection.get("mode", "autonomous")
    if selection.get("reset") or selection.get("history"):
        mode = "reset_retry"
    parent = selection.get("parent_episode_id")
    if selection.get("mode") in ("reset_retry", "counterfactual") and not parent:
        raise ValueError("独立重试或对照须记录原始 episode_id")
    lineage = {
        k: selection[k]
        for k in (
            "parent_episode_id",
            "corrected_turn",
            "correction_reason",
            "prior_images",
            "source_layout_id",
            "handoff_after",
            "handoff_on_error",
            "scheduled_teacher",
            "question_id",
            "task_family",
            "difficulty",
            "grading",
        )
        if selection.get(k)
    }
    (root / "frames").mkdir(exist_ok=True)
    rows, guidance = [], []
    frame = actual = action = before = receipt_frame = None
    calibrated = bool(selection.get("calibration"))
    instrument = {}
    request = None
    result = None
    text = ""
    for event in data["events"]:
        kind = event["kind"]
        if kind == "calibration":
            calibrated = True
        elif kind in ("history", "hint"):
            guidance.append(event.get("text", ""))
            if kind == "history":
                mode = "reset_retry"
            elif mode == "autonomous":
                mode = "hinted"
        elif kind == "frame":
            frame = event
            if "actual" in frame:
                actual = frame["actual"]
            if not instrument:
                instrument = {
                    "opening_mm": frame.get("opening_mm"),
                    "gripper_measurement": frame.get("gripper_measurement", "unknown"),
                    "expected_views": list(
                        frame.get("views") or selection.get("views") or []
                    ),
                }
        elif kind == "turn":
            if frame is None or action is not None:
                raise ValueError("决策前缺少画面或上一动作缺少回执")
            name = event.get("model", model)
            role = actor_for(name, event.get("actor", actor if name == model else None))
            if (name, role) != (model, actor):
                if mode in ("autonomous", "hinted"):
                    mode = "takeover"
                effort = None
            model, actor = name, role
            effort = event.get("effort", effort)
            before = snapshot(frame, actual, root)
            request = event.get("model_input")
            if request:
                messages = request["messages"]
                if len(messages) != 1 or messages[0]["role"] != "user":
                    raise ValueError("原生决策只接受单轮用户图文输入")
                content = messages[0]["content"]
                public(content.replace("<image>", ""))
                request = {
                    "step": request["step"],
                    "messages": [{"role": "user", "content": content}],
                    "images": request["images"],
                }
            text = ""
        elif kind == "text":
            text = event["text"]
        elif kind == "action":
            if action is not None or before is None:
                raise ValueError("动作与决策轮次不匹配")
            action = event["name"]
        elif kind == "feedback" and action is not None:
            if (
                frame is None
                or frame["step"] != event["step"]
                or event["step"] < before["step"]
            ):
                raise ValueError("反馈与画面步号不一致")
            actual = event["actual"]
            receipt_frame = frame
            fields = (
                {s[:2]: s[2:].strip(" ：:") for s in public(text).splitlines()}
                if text
                else {}
            )
            feedback = {
                k: event[k]
                for k in (
                    "ticks",
                    "contacts",
                    "diagnosis",
                    "error",
                    "warning",
                    "hold",
                    "calibration_alert",
                    "command_mm",
                    "joints_deg",
                    "delta",
                    "preview",
                    "calibration",
                    "via",
                    "error_mm",
                    "failure_evidence",
                )
                if k in event
            }
            rows.append(
                {
                    "layout_id": selection["scene"],
                    "env_name": selection.get("env_name"),
                    "source_episode_index": selection.get("source_episode_index"),
                    "source_scene_id": selection.get("source_scene_id"),
                    **instrument,
                    "turn": len(rows) + 1,
                    "task": selection["instruction"],
                    "model": model,
                    "actor": actor,
                    "effort": effort,
                    "calibrated": calibrated,
                    **lineage,
                    "execution": "serial",
                    "mode": "reference" if reference else mode,
                    "guidance": guidance.copy(),
                    "before": before,
                    "model_input": request,
                    "decision": {
                        "observation": fields.get("观察", ""),
                        "expectation": fields.get("预期", ""),
                        **({"basis": fields["依据"]} if fields.get("依据") else {}),
                        **(
                            {"previous_check": fields["复核"]}
                            if rows and fields.get("复核")
                            else {}
                        ),
                        "action": public(action),
                    },
                    "executed": event["ticks"] > 0,
                    "feedback": feedback,
                    "after": snapshot(frame, actual, root),
                }
            )
            action = before = None
        elif kind == "result":
            # The judge sees the end state. Never include its prompt or prose in a turn.
            result = {"source": event.get("source"), "label": event.get("label")}
    if not rows or action is not None:
        raise ValueError("没有完整决策，或最后一个动作缺少回执")
    for row in rows:
        row["result"] = result
    # Post-roll evidence stays separate from the immediate action outcome.
    if frame is not receipt_frame and before is None:
        rows[-1]["terminal"] = snapshot(frame, frame.get("actual"), root)
    key = episode_id(rows)
    return [dict(episode_id=key, **row) for row in rows]


class Recorder:
    """Freeze only the real decision request. No provider output or post-task judge input."""

    collect_decisions = True

    def __init__(self, model):
        self.model = model
        self.identity = {}
        self.events = []
        self.step = None

    def set_actor(self, model, name, actor):
        """Change the sender before generate() without resetting the simulator."""
        self.identity = {
            "model": name,
            "actor": actor_for(name, actor),
            "effort": getattr(model, "effort", None),
        }
        self.model = model

    def emit(self, kind, **fields):
        if kind == "frame":
            self.step = fields["step"]
        if (
            kind in ("text", "frame")
            and self.events
            and self.events[-1]["kind"] == kind
        ):
            self.events.pop()
        self.events.append(dict(kind=kind, **fields))

    def generate(self, messages):
        if self.events[-1]["kind"] == "turn":
            if len(messages) != 1 or messages[0]["role"] != "user":
                raise ValueError("原生决策只接受单轮用户图文输入")
            parts, images = [], []
            for block in messages[0]["content"]:
                if block["type"] == "text":
                    public(block["text"])
                    parts.append(block["text"])
                elif block["type"] == "image_url":
                    parts.append("<image>")
                    data = block["image_url"]["url"].split(",", 1)[1]
                    images.append(frame_path(base64.b64decode(data, validate=True)))
                else:
                    raise ValueError("未知的模型输入类型")
            self.events[-1].update(self.identity)
            self.events[-1]["model_input"] = {
                "step": self.step,
                "messages": [{"role": "user", "content": "\n".join(parts)}],
                "images": images,
            }
        yield from self.model.generate(messages)


def provider(args):
    from wmllm.agent.backends import accounts
    from wmllm.workflow.native import episode

    if getattr(args, "endpoint", None):
        model = episode.api_model(args.endpoint, args.model)
    else:
        vendor = args.model.partition(":")[0]
        providers = (
            accounts.discover(vendor)[1]
            if vendor in ("codex", "agy")
            else episode.models()
        )
        model = providers.get(args.model)
    if not model:
        raise ValueError("未找到视觉模型，请用 --list 检查登录和模型名")
    if args.effort:
        if args.effort not in getattr(model, "efforts", ()):
            raise ValueError("模型不支持该 effort")
        model = replace(model, effort=args.effort)
    return model


def selections(args, tasks):
    """Resolve a fixed list of scenes, question IDs or a seeded bank sample."""
    if args.scene:
        if not set(args.scene) <= tasks.keys():
            raise ValueError("找不到场景，请用 --list 查看场景名")
        return [
            {"scene": k, "instruction": args.instruction or tasks[k].instruction}
            for k in args.scene
        ]
    from wmllm.workflow.native import bank

    items = bank.catalog(tasks, config=args.bank_config)["items"]
    if args.question or args.question_file:
        by_id = {item["id"]: item for item in items}
        if args.question_file:
            with args.question_file.open(encoding="utf-8") as stream:
                picked = [json.loads(line) for line in stream if line.strip()]
            if not picked or any(
                not isinstance(q, dict) or by_id.get(q.get("id")) != q for q in picked
            ):
                raise ValueError("抽样题单与当前题库不符，请核对配置和题号")
            if args.parent_episode_id and len(picked) != 1:
                raise ValueError("重试或对照每次只能指定一道题")
            return picked
        missing = set(args.question) - by_id.keys()
        if missing:
            raise ValueError(f"找不到题目 {sorted(missing)}")
        return [by_id[k] for k in args.question]
    sampling = {"balance": args.balance} if args.balance else {}
    return bank.sample(
        items, count=args.count or 1, task=args.task, seed=args.seed or 0, **sampling
    )


def model_name(args):
    return "api:" + args.model if getattr(args, "endpoint", None) else args.model


def live(args):
    from wmllm.agent.backends import accounts
    from wmllm.workflow.native import episode

    tasks = episode.scenes(args.manifest)
    if args.list:
        for key, task in tasks.items():
            print(key, task.instruction)
        for vendor in ("codex", "agy"):
            status, providers = accounts.discover(vendor)
            print(vendor, status, *providers)
        print(*(key for key, model in episode.models().items() if model))
        return
    cases = selections(args, tasks)
    if not cases:
        raise ValueError("没有符合条件的题目")
    if args.correct_from:
        (args.out / "frames").mkdir(exist_ok=True)
        reason, prefix = load_failure(
            args.correct_from, args.parent_episode_id, args.failure_turn, cases[0]
        )
    model = provider(args)
    name = model_name(args)
    actor = actor_for(name, args.actor)
    if args.teacher:
        config = copy(args)
        config.model, config.effort, config.endpoint = (
            args.teacher,
            args.teacher_effort,
            args.teacher_endpoint,
        )
        teacher = None
        teacher_name = model_name(config)
    for case in cases:
        scene, goal = case["scene"], case["instruction"]
        task = tasks[scene]
        recorder = Recorder(model)
        recorder.set_actor(model, name, actor)

        action, trigger = None, None

        def emit(kind, recorder=recorder, **fields):
            nonlocal action, trigger, teacher
            if args.teacher and recorder.identity["actor"] == "student":
                if kind == "action":
                    action = fields["name"]
                elif kind == "feedback" and args.handoff_on_error:
                    trigger = correction_trigger(action, fields)
                elif kind == "turn" and (
                    trigger or fields["number"] - 1 == args.handoff_after
                ):
                    # A last-turn error or a stopped episode must never call a teacher.
                    if teacher is None:
                        teacher = provider(config)
                    recorder.set_actor(teacher, teacher_name, "teacher")
            return recorder.emit(kind, **fields)

        correction = None
        rounds, views = args.rounds, args.views
        if args.correct_from:
            correction = Continuation(
                prefix, reason, recorder, partial(snapshot, root=args.out)
            )
            rounds += correction.replay_turns
            views = list(prefix[0]["before"]["images"])
        episode.run(
            task,
            goal,
            correction or recorder,
            correction.emit if correction else emit,
            lambda: None,
            stride=25,
            rounds=rounds,
            views=views,
        )
        if correction and not correction.ready:
            raise ValueError("仿真未能恢复到指定轮次")

        yield {
            "selection": {
                "scene": scene,
                "question_id": case.get("id"),
                "source_layout_id": case.get("layout"),
                "task_family": case.get("task"),
                "difficulty": case.get("difficulty"),
                "grading": case.get("grading"),
                "env_name": task.env_name,
                "source_episode_index": (task.metadata or {}).get(
                    "source_episode_index"
                ),
                "source_scene_id": f"{task.init_kwargs['scenario_name']}_s{task.seed:04d}"
                if task.env_name == "bimanual_code"
                else None,
                "model": name,
                "actor": actor,
                "mode": "correction" if correction else args.mode,
                "corrected_turn": args.failure_turn,
                "correction_reason": correction.reason if correction else None,
                "prior_images": correction.prior if correction else None,
                "parent_episode_id": args.parent_episode_id,
                "handoff_after": args.handoff_after,
                "handoff_on_error": args.handoff_on_error,
                "scheduled_teacher": teacher_name if args.teacher else None,
                "instruction": goal,
                "effort": getattr(model, "effort", None),
            },
            "events": recorder.events,
        }


def execute_actions(
    question,
    commands,
    out,
    bank_config=None,
    *,
    state_observer=None,
    continue_on_error=False,
):
    """Run native commands in a registered simulator, with no model or simulated prose."""
    from wmllm.workflow.native import bank, episode

    tasks = episode.scenes(None)
    items = bank.catalog(tasks, config=bank_config)["items"]
    case = next((q for q in items if q["id"] == question), None)
    if not case:
        raise ValueError("找不到动作序列对应的题目")
    task = tasks[case["scene"]]
    commands = action_lines(commands)
    recorder = Recorder(None)
    options = {}
    if state_observer is not None:
        if task.env_name != "bimanual_code":
            raise ValueError("Physical state verification requires a Trossen simulator")
        options["state_observer"] = state_observer
    if continue_on_error:
        options["continue_on_error"] = True
    episode.run(
        task,
        case["instruction"],
        None,
        recorder.emit,
        lambda: None,
        stride=25,
        actions=commands,
        **options,
    )
    out.mkdir()
    selection = {
        "scene": case["scene"],
        "model": "commands",
        "instruction": case["instruction"],
        "question_id": question,
        "source_layout_id": case["layout"],
        "source_scene_id": (
            f"{task.init_kwargs['scenario_name']}_s{task.seed:04d}"
            if task.env_name == "bimanual_code"
            else None
        ),
        "env_name": task.env_name,
    }
    rows = turns({"selection": selection, "events": recorder.events}, out)
    with (out / "trajectory.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            item = {
                k: row[k]
                for k in (
                    "episode_id",
                    "layout_id",
                    "task",
                    "turn",
                    "before",
                    "after",
                    "executed",
                    "feedback",
                    "question_id",
                    "source_scene_id",
                    "source_layout_id",
                    "opening_mm",
                    "gripper_measurement",
                )
            }
            item.update(environment="sim", action=row["decision"]["action"])
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {
        "requested": len(commands),
        "recorded": len(rows),
        "executed": sum(r["executed"] for r in rows),
        "error": rows[-1]["feedback"].get("error"),
    }


def action_lines(commands):
    if not isinstance(commands, list) or not 1 <= len(commands) <= 999:
        raise ValueError("请提供 1 至 999 轮动作，每轮一行目标点数组")
    result = []
    for cmd in commands:
        line = (
            cmd.strip()
            if isinstance(cmd, str)
            else json.dumps(cmd, ensure_ascii=False, allow_nan=False)
        )
        if not line.startswith("[") or len(line) > 16000 or len(line.splitlines()) != 1:
            raise ValueError("每轮只接受一行 JSON 目标点数组")
        try:
            points = json.loads(line)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"第 {len(result) + 1} 轮动作 JSON 格式有误") from exc
        if not 1 <= len(points) <= 8 or not all(
            isinstance(point, dict) for point in points
        ):
            raise ValueError("每轮需要 1 至 8 个目标点对象")
        result.append(line)
    return result


def question_messages(question, root):
    """Read a self-contained question, never the review file or its answers."""
    from wmllm.agent.backends.openai_api import build_openai_messages
    from wmllm.api.types import CameraFrame

    messages, paths = question["messages"], question["images"]
    body = {"messages": messages, "images": paths}
    encoded = json.dumps(
        body, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    if sha256(encoded.encode()).hexdigest() != question["input_id"]:
        raise ValueError("问题与编号不符")
    if [m["role"] for m in messages] != ["system", "user"] or not paths:
        raise ValueError("请使用未作答的多视角问题包")
    frames = []
    for name in paths:
        path = (root / name).resolve()
        mime = {".jpg": "image/jpeg", ".png": "image/png"}.get(path.suffix)
        if path.parent != root.resolve() / "images" or not mime:
            raise ValueError("问题图片必须在包内")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != path.stem:
            raise ValueError("问题图片已改变")
        frames.append(
            CameraFrame(
                camera=path.stem,
                mime_type=mime,
                image_base64=base64.b64encode(raw).decode(),
            )
        )
    text = "\n".join(m["content"] for m in messages)
    return build_openai_messages([{"role": "user", "content": text}], frames)


def annotate(args):
    path = args.questions
    if path.name not in {"predict.jsonl", "describe.jsonl", "posthoc.jsonl"}:
        raise ValueError("只接收 predict、describe 或 posthoc 问题文件")
    chosen = model = None
    if path.name == "posthoc.jsonl":
        from wmllm.dataset.cot.posthoc import choose

        chosen, summary = choose(
            path,
            selection=getattr(args, "selection", None),
            percent=getattr(args, "percent", None),
            seed=getattr(args, "seed", None),
            skip_answers=getattr(args, "skip_answers", ()),
            limit=args.limit,
        )
        (args.out / "selection.json").write_text(
            json.dumps(dict(summary, questions=str(path.resolve())), ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
    output = "posthoc_drafts.jsonl" if chosen is not None else "answers.jsonl"
    with (
        path.open(encoding="utf-8") as src,
        (args.out / output).open("x", encoding="utf-8") as out,
    ):
        written = 0
        for line in src:
            if not line.strip():
                continue
            if (chosen is not None and not chosen) or written == args.limit:
                break
            q = json.loads(line)
            if chosen is not None:
                if q["input_id"] not in chosen:
                    continue
                chosen.remove(q["input_id"])
            request = question_messages(q, path.parent)
            if model is None:
                model = provider(args)
            answer = public("".join(model.generate(request)).rsplit("</think>", 1)[-1])
            row = {
                "input_id": q["input_id"],
                "author": model_name(args),
                "answer": answer,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            print(written, output, row["input_id"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay", type=Path, nargs="+", help="Saved serial console HTML files"
    )
    mode.add_argument("--scene", nargs="+", help="Scene keys as returned by --list")
    mode.add_argument("--question", nargs="+", help="Ordered question bank IDs")
    mode.add_argument(
        "--question-file", type=Path, help="Exact questions.jsonl from bank sampling"
    )
    mode.add_argument("--task", help="Sample a task family from the question bank")
    parser.add_argument("--balance", choices=("task", "difficulty", "backend"))
    parser.add_argument("--bank-config", type=Path)
    parser.add_argument(
        "--count", type=int, help="Questions to sample without replacement"
    )
    parser.add_argument("--seed", type=int, help="Question sampling seed")
    mode.add_argument("--list", action="store_true")
    mode.add_argument(
        "--questions",
        type=Path,
        help="Send only this question file and its views to --model",
    )
    parser.add_argument("--limit", type=int, help="Answer at most N questions")
    parser.add_argument(
        "--selection",
        choices=("all", "flagged", "sample"),
        help="Posthoc questions only. Default: all, for compatibility.",
    )
    parser.add_argument(
        "--percent", type=int, help="Sample 1–100 percent of posthoc questions"
    )
    parser.add_argument(
        "--skip-answers",
        type=Path,
        action="append",
        default=[],
        help="Exclude already answered posthoc input IDs. Repeat for multiple files.",
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--model", help="codex:…, agy:…, local:… or configured API model"
    )
    parser.add_argument("--effort")
    parser.add_argument("--endpoint", help="Use this API base URL with --model")
    parser.add_argument("--actor", choices=("student", "teacher"))
    parser.add_argument("--correct-from", type=Path, help="Original online.jsonl")
    parser.add_argument(
        "--failure-turn", type=int, help="Original failed decision number"
    )
    parser.add_argument("--teacher", help="Teacher model for an in-place handoff")
    parser.add_argument(
        "--handoff-on-error",
        action="store_true",
        help="Switch after rejection or execution error",
    )
    parser.add_argument("--teacher-effort")
    parser.add_argument("--teacher-endpoint")
    parser.add_argument(
        "--handoff-after", type=int, help="Student turns before the teacher takes over"
    )
    parser.add_argument(
        "--mode",
        choices=("autonomous", "reset_retry", "counterfactual"),
        default="autonomous",
    )
    parser.add_argument(
        "--parent-episode-id", help="Original run for a retry or control"
    )
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--views", nargs="+")
    parser.add_argument("--instruction")
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Mark test runs as ineligible for imitation",
    )
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args(argv)
    if args.balance and (
        args.question
        or args.question_file
        or args.scene
        or args.replay
        or args.list
        or args.questions
    ):
        parser.error("--balance 只适用于题库抽样，可与 --task 一起使用")
    bank = args.question or args.question_file or args.task or args.balance
    if not (bank or args.scene or args.replay or args.list or args.questions):
        parser.error("请选择题库、场景、回放、问题文件或 --list")
    if (args.bank_config and not bank) or (
        bank and (args.instruction or args.manifest)
    ):
        parser.error(
            "请用 --question 或 --task 选择题库原题，勿同时指定 --instruction 或 --manifest"
        )
    from wmllm.dataset.cot.posthoc import validate

    try:
        validate(
            args.questions,
            args.selection,
            args.percent,
            args.seed if args.questions else None,
            args.skip_answers,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if ((args.seed is not None and not args.questions) or args.count is not None) and (
        not (args.task or args.balance) or (args.count is not None and args.count < 1)
    ):
        parser.error("--seed 与正整数 --count 仅适用于 --task 或 --balance 抽样")
    if not (args.scene or bank) and any(
        (
            args.actor,
            args.teacher,
            args.teacher_effort,
            args.handoff_after is not None,
            args.handoff_on_error,
            args.mode != "autonomous",
            args.parent_episode_id,
        )
    ):
        parser.error("角色、接手和对照参数仅适用于在线采集")
    try:
        validate_handoff(vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    count = len(args.scene or args.question or []) or args.count or 1
    if (args.mode != "autonomous" or args.correct_from is not None) != bool(
        args.parent_episode_id
    ) or (args.parent_episode_id and count != 1):
        parser.error("重试或对照须指定一个场景及 --parent-episode-id")
    if args.list:
        list(live(args))
        return
    if args.limit is not None and (not args.questions or args.limit < 1):
        parser.error("--limit 仅适用于问题打标，且必须大于零")
    if (
        not args.out
        or (not args.replay and not args.model)
        or not 1 <= args.rounds <= 999
    ):
        parser.error("请指定 --out，在线采集需 --model，轮数范围 1 至 999")
    args.out.mkdir(parents=True)
    if args.questions:
        return annotate(args)
    runs = (replay(p) for p in args.replay) if args.replay else live(args)
    seen = set()
    with (args.out / "online.jsonl").open("x", encoding="utf-8") as out:
        for data in runs:
            rows = turns(data, args.out, reference=args.reference)
            key = rows[0]["episode_id"]
            if key not in seen:
                seen.add(key)
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(key, rows[0]["model"], rows[0]["layout_id"], len(rows))
