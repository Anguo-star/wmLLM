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
from wmllm.env.inspatio.skills import PLACEMENTS, SKILLS, skill
from wmllm.env.inspatio.trace import ContactTrace

VIEWS = {"front": "正面", "left_wrist": "左腕", "right_wrist": "右腕"}
ACTIONS = {
    "left": "左臂接近",
    "right": "右臂接近",
    "grasp": "夹紧商品",
    "loose": "轻夹商品",
    "carry": "搬到篮中",
    "release": "松开夹爪",
    "park": "双臂归位",
    "stop": "结束操作",
}
REJECTIONS = {
    "skill_precondition": "前置条件不满足，指令未执行",
    "no_target": "尚未定位到商品或篮子",
    "unsupported_shape": "稳放只支持能被夹住的直立商品，请切换原版对照",
    "unreachable": "当前姿态下无法安全到达目标，请换落点或切换原版",
    "joint_speed": "规划路径超过关节速度限制，已取消执行",
    "no_target_on_selected_side": "所选一侧没有定位到商品",
}
PROMPT = """你操作双臂机器人。
根据当前图像和夹爪读数决定下一段动作。核对上次预期，抓空或滑落时不要声称成功。
如果指令被拒绝，检查缺少的前置条件，不要原样重复。
搬运按本局控制器预先规划的路径入篮。不能在篮内重新抓取。
遇到当前技能无法完成的要求，要说明限制，不得把预期当作结果。
每次只选一个可用指令。接近只定位，不闭爪。夹紧只闭爪，不移动。搬运不松爪。
输出三行公开操作记录，每行简短，不写其他内容。
观察 说明当前可见证据和选择依据
预期 说明执行后应该看到什么
动作 填一个英文指令名"""


ZONES = {
    "篮心": PLACEMENTS["center"],
    "左前": PLACEMENTS["front_left"],
    "右前": PLACEMENTS["front_right"],
}
CONTROLLERS = {
    "auto": "稳放 · 按指令",
    **{k: "稳放 · " + k for k in ZONES},
    "native": "InSpatio 原版",
}


def zone_for(controller, instruction):
    if controller == "native":
        return None
    if controller not in CONTROLLERS:
        raise ValueError("请选择有效的控制器")
    targets = [k for k in ZONES if k in instruction]
    if len(targets) > 1 or any(k in instruction for k in ("左后", "右后")):
        raise ValueError("每次请选择篮心、左前或右前中的一个目标")
    if controller == "auto":
        return targets[0] if targets else "篮心"
    if targets and targets[0] != controller:
        raise ValueError("指令与所选落点不一致，请选「按指令」或修改目标")
    return controller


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
    images = {}
    for role in VIEWS:
        buffer = io.BytesIO()
        Image.fromarray(obs.get_camera(role).rgb).save(
            buffer, format="JPEG", quality=84
        )
        images[role] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "images": images,
        "step": obs.step,
        "time": round(obs.sim_time_s, 3),
        "grip": {k: round(v * 1000, 1) for k, v in obs.gripper_pos.items()},
    }


def image_messages(prompt, frame):
    frames = [
        CameraFrame(camera=k, mime_type="image/jpeg", image_base64=v)
        for k, v in frame["images"].items()
    ]
    prompt = prompt.replace("<image>", "〈image〉") + "\n"
    prompt += "\n".join(VIEWS[k] + " <image>" for k in frame["images"])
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
    text += f"\n夹爪开度（毫米）{frame['grip']}\n已执行记录 {history}\n可用指令\n"
    text += "\n".join(f"{name} = {label}" for name, label in ACTIONS.items())
    text += (
        "\n第三行必须是“动作 ”后跟以下原词之一，禁止组合或添加后缀。\n"
        + " | ".join(ACTIONS)
    )
    messages = image_messages(PROMPT + "\n" + text + "\n本轮实时画面", frame)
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
    if (
        fields.get("动作") not in SKILLS
        or not fields.get("观察")
        or not fields.get("预期")
    ):
        raise ValueError("模型回复缺少观察、预期或唯一合法动作，未执行")
    return fields["动作"], fields["预期"]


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
            "release": "当前在篮子上方，只能先松爪，控制器不支持在篮内重新抓取",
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


def assess(model, instruction, frame, history, notes, angle):
    prompt = f"""请检查任务是否完成，只输出两行，禁止发出动作。
结果 成功、失败或无法确认（三选一）
原因 一句话指出决定结论的事实
任务目标 {instruction}
操作提示 {notes}
执行记录 {history}
最终夹爪开度（毫米）{frame["grip"]}。物体起初朝上的方向与最终朝向相差 {angle} 度。
按原目标逐项检查。预期不是结果，拒绝的指令没有执行。任何一项明确未满足就判失败。
只有全部条件有证据才判成功。证据不足时写无法确认。以下是执行后的画面。"""
    try:
        reply = "".join(model.generate(image_messages(prompt, frame))).rsplit(
            "</think>", 1
        )[-1]
        rows = [s.strip() for s in reply.strip().splitlines() if s.strip()]
        if len(rows) == 2 and rows[0].startswith("结果") and rows[1].startswith("原因"):
            label, reason = (line[2:].strip(" ：:。") for line in rows)
            if label in ("成功", "失败", "无法确认") and reason:
                return label, reason[:220]
    except (OSError, KeyError, ValueError, TypeError, subprocess.TimeoutExpired):
        pass
    return "无法确认", "模型没有返回有效的复核结果，已保留执行记录"


def verdict(worker, task, instruction, model, history, notes, start_up, emit, zone):
    grade = worker.rpc_finalize()
    final = capture(worker.env._make_obs())
    emit("frame", **final)
    if not grade["safety_passed"] or grade["violations"]:
        return "失败", "仿真安全检查未通过", "仿真检查"
    measured = grade["metrics"].get("placement")
    detail = ""
    if measured:
        held = "夹到松手" if measured["held_until_release"] else "未持续夹到松手"
        detail = (
            f"{zone}区 · {held} · 最大倾角 {measured['max_tilt_deg']}°"
            f" · 最终 {measured['final_tilt_deg']}° · 落点偏差 {measured['error_mm']} mm"
        )
        if worker.review.carried and not measured["passed"]:
            return "失败", detail, "稳放检查"
        if instruction == task.instruction and grade["task_success"]:
            return "成功", detail + " · 双臂已归位", "稳放检查"
    if instruction == task.instruction:
        if grade["task_success"]:
            return "成功", "商品曾抬起，最终在篮内，夹爪已打开，双臂已归位", "仿真检查"
        checks = {
            "lift_ok": "未稳定抬起",
            "placed_in_bin": "商品未留在篮内",
            "park_ok": "双臂未归位或夹爪未打开",
        }
        missing = [why for key, why in checks.items() if not grade["metrics"][key]]
        return "失败", "，".join(missing) or "商品未稳定放入篮内", "仿真检查"
    bundle = worker.env._bundle
    cosine = float(start_up @ bundle.data.xmat[bundle.item_bid, 6:9])
    angle = round(math.degrees(math.acos(min(1.0, max(-1.0, cosine)))))
    emit("review")
    if detail and worker.review.carried:
        notes = [*notes, "独立仿真测量 " + detail]
    label, reason = assess(model, instruction, final, history, notes, angle)
    if detail and worker.review.carried:
        return label, f"{reason}　{detail}", "模型复核与稳放检查"
    return label, reason, f"模型复核 · 物体倾角变化 {angle}°"


def run(task, instruction, model, emit, checkpoint, stride, controller="native"):
    from wmllm.env.inspatio.worker import PiperWorker

    def on_tick(env, command, obs):
        trace(env, command, obs)
        if obs.step % stride == 0:
            emit("frame", **capture(obs))
        checkpoint()

    zone = zone_for(controller, instruction)
    control = (
        f"稳放模式，目标为{zone}区，前方指靠近正面相机的一侧。目标点与篮心偏移（右、后为正，米）{ZONES[zone]}，不能紧贴篮壁。"
        if zone
        else "原版模式，只能按固定轨迹入篮，不能指定落点或姿态。"
    )
    worker = PiperWorker(on_tick=on_tick, placement=ZONES.get(zone))
    try:
        worker.reset(task)
        stride = max(1, round(stride * worker.hz / 50))
        bundle = worker.env._bundle
        start_up = bundle.data.xmat[bundle.item_bid, 6:9].copy()
        worker.views = []
        frame = capture(worker.obs)
        emit("frame", **frame)
        history = []
        for turn in range(1, 13):
            checkpoint()
            guidance = emit("turn", number=turn)
            if model:
                action, expected = decide(
                    model,
                    instruction + "\n控制器 " + control,
                    frame,
                    history,
                    emit,
                    guidance or (),
                )
            else:
                side = worker.cases[task.seed]["side"]
                action = [side, "grasp", "carry", "release", "park"][turn - 1]
                expected = ""
            checkpoint()
            emit("action", name=action, label=ACTIONS[action])
            trace = ContactTrace()
            outcome = worker.step(skill(action), retry_rejected=True)
            before = frame
            if outcome.executed_steps:
                frame = capture(worker.obs)
            emit("frame", **frame)
            error, warning, diagnosis = feedback(
                worker, action, outcome, before, frame, trace
            )
            ended = (
                outcome.terminated
                or outcome.truncated
                or (action == "park" and not error)
                or (not model and bool(error))
            )
            hold = bool(model and (error or warning) and not ended and turn < 12)
            emit(
                "feedback",
                ticks=outcome.executed_steps,
                contacts=trace.contacts,
                diagnosis=diagnosis,
                error=error,
                warning=warning,
                hold=hold,
            )
            history.append(
                {
                    "动作": action,
                    "预期": expected,
                    "执行后开度": frame["grip"],
                    "结果": error or warning or "已执行，请看图核对",
                }
            )
            if ended:
                break
        checkpoint()
        notes = [e["text"] for e in guidance or () if e["kind"] == "hint"]
        label, reason, source = verdict(
            worker, task, instruction, model, history, notes, start_up, emit, zone
        )
        emit("result", label=label, reason=reason, source=source)
    finally:
        worker.close()
