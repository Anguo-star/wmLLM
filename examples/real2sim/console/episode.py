"""Multi-view PiPER episodes. All camera sampling stays outside training workers."""

import base64
import io
import json
import math
import os
import subprocess
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit

from PIL import Image

from wmllm.agent.backends.openai_api import build_openai_messages
from wmllm.api.types import CameraFrame, TaskSpec
from wmllm.env.inspatio import SCENES, public_tasks
from wmllm.env.inspatio.skills import skill
from wmllm.env.inspatio.trace import ContactTrace

VIEWS = {"front": "正面", "left_wrist": "左腕", "right_wrist": "右腕"}
ACTIONS = {
    "left": "左臂接近",
    "right": "右臂接近",
    "grasp": "夹紧商品",
    "loose": "轻夹商品",
    "carry": "搬到目标位置并调整姿态",
    "release": "松开夹爪",
    "park": "双臂归位",
    "stop": "结束操作",
}
REJECTIONS = {
    "skill_precondition": "前置条件不满足，指令未执行",
    "no_target": "尚未定位到商品或篮子",
    "unsupported_shape": "当前夹爪不适合该物体的尺寸或初始姿态",
    "unreachable": "从当前姿态无法安全到达目标，请调整位置或姿态",
    "outside_table": "目标超出可操作桌面，已保留当前位置",
    "joint_speed": "规划路径超过关节速度限制，已取消执行",
    "no_target_on_selected_side": "所选一侧没有定位到商品",
}
PROMPT = """你操作双臂仿真机器人。根据用户的最新要求、画面、上一段的实际反馈逐步操作。
你负责决定左右手、全部路径点、朝向和夹爪动作。系统只解逆运动学、限速和执行，不会替你抓取、保持直立、搬运、松爪或回位。
每个点用世界系绝对值 [x,y,z,roll,pitch,yaw,开度]，单位 mm 和度，固定轴依次绕 X/Y/Z。正面图向右为+x，向远为+y，向上为+z，桌面约 z=0。位置是两指间夹持点，工具局部+Z为伸出方向，局部Y为开合轴。
每轮第三行写一行 JSON 数组，1到8个点顺序执行，同一个点内的双臂同步。键 left 或 right，省略一只手表示维持。null 表示保持该项，开度0为闭合。不指定开度会延续前一开合指令。接触记录使用全局步号，先后顺序不能证明因果。不要把未执行的预期当作已完成。逆解失败时整段未动，请参考回执调整姿态或缩小位移。靠近物体、潜在碰撞和接触变化时分段核对。有风险时先停。结束写动作 stop。
只写三行公开操作记录。格式示例仅展示语法，不要照抄数值。
观察 当前画面或实测反馈
预期 这段执行后预期看到什么
动作 [{"left":[null,null,185,null,null,null,60]}]"""


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    key_env: str
    provider: str

    def generate(self, messages):
        payload = {"model": self.name, "messages": messages, "stream": True}
        if self.provider == "本地":
            payload.update(temperature=0, max_tokens=512)
        headers = {"Content-Type": "application/json"}
        if key := os.getenv(self.key_env):
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(
            self.url, json.dumps(payload).encode(), headers
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            if response.headers.get_content_type() != "text/event-stream":
                yield json.load(response)["choices"][0]["message"]["content"]
                return
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                for choice in json.loads(data).get("choices", []):
                    yield choice["delta"].get("content") or ""


def api_model(base, name):
    """A custom endpoint never inherits credentials belonging to another endpoint."""
    if not isinstance(base, str) or not isinstance(name, str):
        raise TypeError("请填写 API 地址和模型名")
    base, name = base.strip().rstrip("/"), name.strip()
    parts = urlsplit(base)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
        or parts.port == 0
        or any(c.isspace() or c == "\\" for c in base)
        or not 0 < len(name) <= 160
    ):
        raise ValueError(
            "请填写 HTTP(S) 服务地址和模型名，地址中不要包含密钥或查询参数"
        )
    url = base.removesuffix("/chat/completions") + "/chat/completions"
    for model in models().values():
        if model and model.url == url:
            return Model(name, url, model.key_env, model.provider)
    return Model(name, url, "", "API")


def models():
    """Configured endpoints and credentials stay paired on the server."""
    local = os.getenv("WM_VL_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    result = {"script": None}
    for name in os.getenv(
        "WM_VL_MODELS", "Qwen4-35B-A3B" if os.getenv("WM_VL_URL") else ""
    ).split(","):
        if not name.strip():
            continue
        result["local:" + name] = Model(
            name.strip(), local + "/chat/completions", "WM_VL_KEY", "本地"
        )
    for vendor, url in [
        ("OPENAI", "https://api.openai.com/v1/chat/completions"),
        (
            "GEMINI",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
    ]:
        for name in os.getenv(vendor + "_MODEL", "").split(","):
            if name.strip() and os.getenv(vendor + "_API_KEY"):
                result[vendor + ":" + name] = Model(
                    name.strip(), url, vendor + "_API_KEY", vendor
                )
    return result


def scenes(manifest):
    tasks = (
        TaskSpec.iter_manifest(manifest)
        if manifest
        else (
            task
            for path in sorted(SCENES.glob("*.yaml"))
            for task in public_tasks(path, views=[])
        )
    )
    return {task.init_kwargs["scene_ref"] + "/" + task.task_id: task for task in tasks}


def capture(obs):
    from .marks import camera_map

    images = {}
    rays = {}
    for role in VIEWS:
        rays[role] = camera_map(obs.get_camera(role))
        buffer = io.BytesIO()
        Image.fromarray(obs.get_camera(role).rgb).save(
            buffer, format="JPEG", quality=84
        )
        images[role] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "images": images,
        "rays": rays,
        "step": obs.step,
        "time": round(obs.sim_time_s, 3),
        "grip": {k: round(v * 1000, 1) for k, v in obs.gripper_pos.items()},
    }


def image_messages(prompt, frame, reference=None):
    frames = [
        CameraFrame(camera=k, mime_type="image/jpeg", image_base64=v)
        for k, v in frame["images"].items()
    ]
    prompt = prompt.replace("<image>", "〈image〉") + "\n"
    prompt += "\n".join(VIEWS[k] + " <image>" for k in frame["images"])
    if reference:
        title = VIEWS[reference["view"]]
        prompt += (
            f"\n用户标注参考图（{title}，第 {reference['step']} 步）<image>\n"
            "蓝框或蓝线标出关注对象，绿圈是目标点，橙箭头指向目标。"
            "标记是人工提示，不是场景物体或运动轨迹。以未标记的实时图核对当前位置，"
            "标记用于表达意图，不会自动移动机械臂。"
        )
        frames.append(
            CameraFrame(
                camera="reference",
                mime_type="image/jpeg",
                image_base64=reference["image"],
            )
        )
    return build_openai_messages([{"role": "user", "content": prompt}], frames)


def decide(model, instruction, frame, history, emit, guidance=()):
    text = "任务目标 " + instruction.replace("<image>", "〈image〉") + "\n"
    for event in guidance:
        prefix = (
            "上次尝试（已复位，仅供参考）"
            if event["kind"] == "history"
            else "用户补充提示"
        )
        text += prefix + "\n" + event["text"].replace("<image>", "〈image〉") + "\n"
    text += f"\n此前执行记录 {history}\nactual 为实测，delta 为本轮实际位移 xyz 毫米，step 是结束步号，via 是中途各点实测，error_mm 是最后指令位置 xyz 的绝对误差（毫米）。每步是手臂到绝对目标 [x,y,z,roll,pitch,yaw,开度] 的映射。第三行以“动作 ”开头，后面只写单行 JSON 数组或 stop。"
    reference = guidance[-1].get("reference") if guidance else None
    messages = image_messages(PROMPT + "\n" + text + "\n本轮实时画面", frame, reference)
    output = visible = ""
    for chunk in model.generate(messages):
        output += chunk
        if len(output) > 8192:
            raise ValueError("模型输出过长")
        # Display only the requested public fields, never provider reasoning tokens.
        public = output.rsplit("</think>", 1)[-1]
        if "<think>" in public:
            continue
        lines = [line.strip() for line in public.splitlines()]
        display = "\n".join(line for line in lines if line.startswith(("观察", "预期")))
        if display != visible:
            visible = display
            emit("text", text=visible)
    if not output or "<think>" in public:
        raise ValueError("模型没有返回完整的操作记录，未执行")
    fields = {}
    for line in lines:
        if line[:2] in ("观察", "动作", "预期"):
            if line[:2] in fields:
                raise ValueError("同一轮出现重复字段，未执行")
            fields[line[:2]] = line[2:].strip(" ：:。\t`")
    if not all(fields.get(k) for k in ("动作", "观察", "预期")) or not (
        fields["动作"] == "stop" or fields["动作"].startswith("[")
    ):
        raise ValueError("模型回复缺少观察、预期或合法动作，未执行")
    return fields["动作"], {k: fields[k][:180] for k in ("观察", "预期")}


def contact_summary(trace, side):
    facts = []
    if trace.closed.get(side):
        facts.append("全程指令为闭爪")
    pads = trace.contacts.get(side + "_pad_item")
    if pads:
        if len(pads) > 1:
            facts.append(f"手指与商品有 {len(pads)} 段接触记录")
        facts.append(f"第 {pads[-1][1]} 步最后测到手指接触商品")
    if basket := trace.contacts.get("item_bin"):
        facts.append(f"第 {basket[0][0]} 步首次测到商品碰篮")
    arm = trace.contacts.get("arm_bin")
    facts.append(f"第 {arm[0][0]} 步测到机械臂碰篮" if arm else "未测到机械臂碰篮")
    return "按控制步采样，" + "，".join(facts)


def feedback(worker, action, outcome, before, after, trace):
    error = REJECTIONS.get(outcome.execution_error, outcome.execution_error)
    cmd = worker.skills.pending
    meta = cmd.metadata if cmd else {}
    phase = meta.get("phase")
    if outcome.execution_error == "skill_precondition":
        required = {
            "approach": "当前要先接近商品，夹爪尚未到位",
            "close": "当前处于夹取阶段，须先闭合夹爪",
            "carry": "当前已夹紧，控制器正在等待搬运指令",
            "release": "当前已搬到目标，松爪前可再次搬运，松手后不能重抓",
            "retract": "当前已松爪，控制器只支持撤回归位",
        }
        error = required.get(phase, error)
    warning = diagnosis = ""
    if action == "carry" and outcome.executed_steps:
        for side, start in before["grip"].items():
            width = after["grip"][side]
            guarded = (
                side == meta.get("arm")
                and meta.get("status") == "drop_guard_open_in_place"
            )
            if start >= 15 and (width < 5 or guarded):
                arm = "左" if side == "left" else "右"
                warning = f"搬运时{arm}爪开度从 {start} 变为 {width} 毫米，疑似滑落。"
                diagnosis = contact_summary(trace, side)
    return error, warning, diagnosis


def assess(model, instruction, frame, history, notes, angle, reference=None):
    prompt = f"""请检查任务是否完成，只输出两行，禁止发出动作。
结果 成功、失败或无法确认（三选一）
原因 一句话指出决定结论的事实
任务目标 {instruction}
操作提示 {notes}
执行记录 {history}
按实测复核。若要求相对移动 D 毫米且容差 T，实际位移在 [D-T,D+T] 区间内即达标。error_mm 是每轴实际与指令位置的绝对差。
最终夹爪开度（毫米）{frame["grip"]}。物体起初朝上的方向与最终朝向相差 {angle} 度。
用户最新补充优先于原目标。仅核对用户要求的属性，不能默认必须入篮或保持直立。预期不是结果，拒绝的指令没有执行。任何一项明确未满足就判失败。
只有全部条件有证据才判成功。证据不足时写无法确认。以下是执行后的画面。"""
    try:
        reply = "".join(
            model.generate(image_messages(prompt, frame, reference))
        ).rsplit("</think>", 1)[-1]
        rows = [s.strip() for s in reply.strip().splitlines() if s.strip()]
        if len(rows) == 2 and rows[0].startswith("结果") and rows[1].startswith("原因"):
            label, reason = (line[2:].strip(" ：:。") for line in rows)
            if label in ("成功", "失败", "无法确认") and reason:
                return label, reason[:220]
    except (OSError, KeyError, ValueError, TypeError, subprocess.TimeoutExpired):
        pass
    return "无法确认", "模型没有返回有效的复核结果，已保留执行记录"


def verdict(worker, task, instruction, model, history, guidance, emit, peak, initial):
    from wmllm.env.inspatio.trace import evidence

    from . import motion

    grade = worker.rpc_finalize()
    settled = worker.env._make_obs()
    final = capture(settled)
    emit("frame", **final)
    if not grade["safety_passed"] or grade["violations"]:
        return (
            "失败",
            "仿真安全检查未通过 " + "、".join(grade["violations"]),
            "仿真检查",
        )
    notes = [e["text"] for e in guidance if e["kind"] == "hint"]
    reference = guidance[-1].get("reference") if guidance else None
    detail, angle, xy = evidence(worker, peak)
    if instruction == task.instruction and not notes:
        from wmllm.env.inspatio.judges import HOLD

        if worker.judge == HOLD:
            if grade["task_success"]:
                return "成功", "已抬起并持续夹持　" + detail, "仿真检查"
            return "失败", "未满足最终抬升高度或持续夹持时间　" + detail, "仿真检查"
        if grade["task_success"]:
            return "成功", "已抬起、入篮、松爪并归位　" + detail, "仿真检查"
        checks = {
            "lift_ok": "未稳定抬起",
            "placed_in_bin": "商品未留在篮内",
            "park_ok": "双臂未归位或夹爪未打开",
        }
        missing = [why for k, why in checks.items() if not grade["metrics"][k]]
        return (
            "失败",
            "，".join(missing or ["未满足场景目标"]) + "　" + detail,
            "仿真检查",
        )
    point = mark_xy(reference, worker)
    if point is not None:
        detail += f" · 距标注投影 {math.dist(xy, point):.1f} mm"
    emit("review")
    final_pose = motion.state({s: worker._arm(s, settled) for s in worker.sides})
    notes += [
        f"双臂 [x,y,z,roll,pitch,yaw,开度]（毫米、度）初始 {initial}，最后实测 {final_pose}，相对起点实际位移 xyz 毫米 {motion.displacement(initial, final_pose)}。",
        "独立仿真测量 " + detail,
    ]
    label, reason = assess(model, instruction, final, history, notes, angle, reference)
    return label, reason + "　" + detail, "模型复核，仅供参考"


def mark_xy(reference, worker):
    from .marks import project

    if not reference or not reference.get("point") or not reference.get("rays"):
        return None
    z = worker.env.task_info()["task"]["workspace_roi"]["table_nominal_z_m"]
    try:
        xy = project(reference["rays"], reference["point"], z)
    except ValueError:
        return None
    return [round(float(v * 1000), 1) for v in xy]


def run(task, instruction, model, emit, checkpoint, stride):
    from wmllm.env.inspatio.trace import contact_changes, describe_contacts
    from wmllm.env.inspatio.worker import PiperWorker, Unreachable

    from . import motion

    min_up = 1.0

    def on_tick(env, command, obs):
        nonlocal min_up
        impacts = len(trace.impacts)
        trace(env, command, obs)
        b = env._bundle
        min_up = min(min_up, b.data.xmat[b.item_bid, 8])
        index = command.metadata.get("waypoint")
        if index and index > len(samples):
            samples.append(
                {
                    "step": obs.step,
                    "actual": motion.state({s: worker._arm(s) for s in worker.sides}),
                }
            )
        if obs.step % stride == 0 or len(trace.impacts) > impacts:
            emit("frame", **capture(obs))
        checkpoint()

    worker = PiperWorker(on_tick=on_tick, high_rate=model is not None)
    try:
        observed = worker.reset(task)
        stride = max(1, round(stride * worker.hz / 50))
        worker.views = []
        frame = capture(worker.obs)
        emit("frame", **frame)
        history = []
        held = {}
        last_touch = {}
        initial = None
        refusals = 0
        if model:
            scene = motion.tabletop(worker)
            initial = motion.state(observed.arms)
        for turn in range(1, 13):
            checkpoint()
            guidance = emit("turn", number=turn) or []
            trace = ContactTrace()
            error = warning = diagnosis = ""
            plan = {}
            receipt = {}
            samples = []
            rows = None
            ticks = 0
            ended = False
            if model:
                reference = guidance[-1].get("reference") if guidance else None
                point = mark_xy(reference, worker)
                start = motion.state(observed.arms)
                context = (
                    f"{instruction}\n初始视觉估计（毫米）{scene}。初始双臂 {initial}。\n"
                    f"第 {frame['step']} 步双臂实测 {start}，开度范围 0 到 {worker.opening:g} mm。"
                )
                if point is not None:
                    context += f"用户标记在桌面平面上的投影 xy 约 {point} mm。请结合画面和当前要求决定如何操作。"
                try:
                    action, plan = decide(
                        model, context, frame, history, emit, guidance
                    )
                except ValueError as exc:
                    action = "无有效指令"
                    error = str(exc)
                checkpoint()
                if action == "stop":
                    emit("action", name="stop", label="结束操作")
                    ended = True
                else:
                    if not error:
                        try:
                            rows = motion.waypoints(
                                action, worker.sides, worker.opening
                            )
                        except ValueError as exc:
                            error = str(exc)
                    emit(
                        "action",
                        name=action[:650],
                        targets=rows,
                        label=motion.summary(rows) if rows else "动作格式有误",
                    )
                    if rows:
                        try:
                            batch, desired = motion.batch(rows, observed.arms, held)
                            outcome = worker.step(batch)
                        except ValueError as exc:
                            if worker.obs.step != frame["step"]:
                                raise
                            error = str(exc)
                            if isinstance(exc, Unreachable):
                                arm = {"left": "左", "right": "右"}.get(
                                    exc.side, exc.side
                                )
                                error = f"第 {exc.index} 个目标点的{arm}臂逆解失败，整段未执行。请调整位置或姿态"
                        else:
                            held = desired
                            ticks = outcome.executed_steps
                            observed = outcome.observation
                            ended = outcome.terminated or outcome.truncated
                            warning = contact_changes(
                                trace, last_touch, worker.obs.step, held
                            )
            else:
                side = worker.cases[task.seed]["side"]
                action = [side, "grasp", "carry", "release", "park"][turn - 1]
                emit("action", name=action, label=ACTIONS[action])
                outcome = worker.step(skill(action))
                ticks = outcome.executed_steps
                error, warning, diagnosis = feedback(
                    worker, action, outcome, frame, capture(worker.obs), trace
                )
                ended = (
                    outcome.terminated
                    or outcome.truncated
                    or action == "park"
                    or bool(error)
                )
            if ticks:
                frame = capture(worker.obs)
            emit("frame", **frame)
            if model:
                actual = motion.state(observed.arms)
                diagnosis = describe_contacts(trace, worker.hz)
                receipt = {
                    "actual": actual,
                    "delta": motion.displacement(start, actual),
                    "step": frame["step"],
                }
                if samples:
                    receipt["via"] = samples[:-1]
                    receipt["error_mm"] = motion.residual(rows, actual)
                refusals = (refusals % 3) + 1 if error else 0
            emit(
                "feedback",
                ticks=ticks,
                contacts=trace.contacts,
                diagnosis=diagnosis,
                error=error or None,
                warning=warning,
                hold=refusals == 3 and not ended and turn < 12,
                **receipt,
            )
            history.append(
                {
                    "动作": rows or action[:650],
                    **plan,
                    "结果": error or warning or f"执行 {ticks} 步",
                    "接触": diagnosis,
                    **receipt,
                }
            )
            if ended:
                break
        checkpoint()
        peak = round(math.degrees(math.acos(max(-1, min(1, min_up)))), 1)
        label, reason, source = verdict(
            worker, task, instruction, model, history, guidance, emit, peak, initial
        )
        emit("result", label=label, reason=reason, source=source)
    finally:
        worker.close()
