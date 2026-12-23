"""Multi-view simulation episodes. All camera sampling stays outside training workers."""

import base64
import io
import json
import math
import os
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from functools import partial
from urllib.parse import urlsplit

from PIL import Image

from wmllm.agent.backends.openai_api import build_openai_messages
from wmllm.api.types import CameraFrame, TaskSpec
from wmllm.env.inspatio import SCENES, public_tasks
from wmllm.env.inspatio.retail import EXTRA_SCENE, extra_tasks
from wmllm.env.inspatio.skills import skill
from wmllm.env.inspatio.trace import ContactTrace

from . import cameras, duplex, stations
from .cameras import VIEWS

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
"""
PIPER = """每个点用世界系绝对值 [x,y,z,roll,pitch,yaw,开度]，单位 mm 和度，固定轴依次绕 X/Y/Z。坐标固定在工作台，桌面约 z=0，+z 朝上。各相机方向可能不同，请以当前提供的视角为准。位置是两指间夹持点，工具局部+Z为伸出方向，局部Y为开合轴。roll=0° 时，pitch 从 0° 到 90° 到 180° 对应指尖从朝上到水平再到朝下。水平时 yaw=0° 指向 +x，yaw=90° 指向 +y。
每轮 1 到 8 个点，按顺序执行，同一点内双臂同步。省略手臂维持原指令。开度 0 为闭合。物体可撑开夹爪，实测开度与指令不同。开度填 null 延续上次指令。默认纯平移按直线、纯旋转绕夹持点，位置和朝向同时改变时按关节插值，末端可能走弧线。接触不等于夹住。任何一点逆解失败，整段不动。位置有解仍可能因手腕角度或臂长限制被拒绝。末端角与关节角含义不同，调整时须遵守用户约束。试算只检查运动学和时间预算，不能预言碰撞或任务结果。
"""
WAYPOINTS = """世界系绝对值 [x,y,z,roll,pitch,yaw,开度]，位置为末端毫米，角度为固定轴依次绕 X/Y/Z 的度数。+z 朝上。开度是单指行程，0 为闭合，null 保留上次开度指令。
每轮 1 至 8 个点，按顺序逐点执行。同一点可同时给双臂目标。未指定的位置与角度沿用实测。若某点失败，前面的点可能已经执行，按实测继续。未提供接触传感数据。check 和程序预检只检查格式与开度，不验证可达性或碰撞。"""
OUTPUT = """可直接操作。也可自行小步试探，结合动作前后同视角画面、实测位移和误差修正下一步。腕部相机会随手运动。
输出公开操作记录。第一行“观察 当前画面或实测反馈”，第二行“预期 本轮要验证什么”，第三行“动作 ”后按以下规则写。每轮只能有一行以“动作”开头。决定结束整局时，仅用 stop 代替本轮指令，不可在其他动作后追加 stop。"""
COLLECT_OUTPUT = """逐行给出简短的公开操作记录。只写可验证的事实和操作依据。
复核 上一轮预期与当前读数或画面是否相符，第一轮省略。看不清就说无法确认
观察 当前看见了什么
依据 哪个物体关系或实测值支持本次选择
预期 执行后应观察到什么变化
动作 按以下规则写一行指令，结束时只写 stop。不要追加第二条动作。"""
NATIVE = """直接执行时输出一行 JSON 数组。数组从左到右按时间执行，一个对象是一个时间点，双手同时动作必须在同一对象中并列写 left 和 right，分成两个对象会先后执行。只写要动的手。每只手恰好七项 [x,y,z,roll,pitch,yaw,开度]，不变的项用 null。以下只演示格式，先双手同步，再单动一只手：
动作 [{"left":[null,null,230,null,null,null,42],"right":[null,null,null,null,null,null,30]},{"left":[null,null,null,null,null,null,25]}]
仅检查时，在最前加 check 和空格。不要照抄数值，每轮只选一种，写完 JSON。"""
PATHS = """可在数组前写 line 强制整段按直线和最短转角插值，或 ptp 仅指定各终点、按关节插值（途中位置和姿态可能偏离）。"""
PREDICT = """全双工预判。机械臂仍在执行上一段，实时画面是中途采样。根据实测进展推测交接时手和物体的状态，不要把在途目标当成已到达，也不要为正常在途偏差重复补偿。
在“预期”里说明交接条件和何时要改计划，动作行后另写一行“接续 空载”、“接续 持物”或“接续 复看”。
仅当两段均不改变开度指令和接触状态，且对比前后画面、实测和历史后确信无需再看，才可选空载或持物并给出下一段绝对目标，开度填 null。持物还需同一只手双指持续接触、开度稳定受阻，且看清物体随手运动。双指持续接触也可能沿指面滑动。
本段或下段涉及夹取、松手、改变接触，或有遮挡、疑似滑动、缺少持物证据、需核对结果时，选复看。可预拟下一段动作，交接后须根据新图和实际反馈重新决定。"""
POLICIES = {"inspatio": "InSpatio · 入篮归位", "upright": "wmLLM · 直立入篮归位"}


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    key_env: str
    provider: str
    effort: str = ""

    def generate(self, messages):
        payload = {"model": self.name, "messages": messages, "stream": True}
        if self.effort:
            payload["reasoning_effort"] = self.effort
        if self.provider == "本地":
            payload.update(temperature=0, max_tokens=4096)
        headers = {"Content-Type": "application/json"}
        if key := os.getenv(self.key_env):
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(
            self.url, json.dumps(payload).encode(), headers
        )

        def content(choice, field):
            if choice.get("finish_reason") == "length":
                raise ValueError(
                    "模型服务截断了输出，未执行。请缩短描述或减少本轮目标点"
                )
            return choice.get(field, {}).get("content") or ""

        timeout = 600 if self.provider == "本地" else 180
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                yield content(json.load(response)["choices"][0], "message")
                return
            complete = False
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                for choice in json.loads(data).get("choices", []):
                    yield content(choice, "delta")
                    complete |= choice.get("finish_reason") == "stop"
            if not complete:
                raise ConnectionError("模型流式响应中断，未执行不完整的决定")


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


def policies(task):
    from wmllm.env.inspatio.judges import PLACE

    cfg = task.init_kwargs
    return POLICIES if cfg.get("judge_ref") == PLACE and not cfg.get("batch") else {}


def scenes(manifest):
    if manifest:
        tasks = TaskSpec.iter_manifest(manifest)
    else:
        tasks = [
            task
            for path in sorted(SCENES.glob("*.yaml"))
            if path != EXTRA_SCENE
            for task in public_tasks(path, views=[])
        ]
        tasks.extend(extra_tasks())
        tasks.extend(stations.available())
    return {
        t.init_kwargs.get("scene_ref", t.env_name) + "/" + t.task_id: t for t in tasks
    }


def capture(obs, mounts=None):
    from .marks import camera_map

    images = {}
    rays = {}
    roles = cameras.layout(obs) if mounts is None else mounts
    for role in roles:
        cam = cameras.read(obs, role)
        if cam is None:
            continue
        if cameras.calibrated(cam):
            rays[role] = camera_map(cam)
        buffer = io.BytesIO()
        Image.fromarray(cam.rgb).save(buffer, format="JPEG", quality=84)
        images[role] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "images": images,
        "views": {k: VIEWS.get(k, k) for k in roles},
        "rays": rays,
        "step": obs.step,
        "time": round(obs.sim_time_s, 3),
        "grip": {k: round(v * 1000, 1) for k, v in obs.gripper_pos.items()},
    }


def image_messages(prompt, frame, reference=None, prior=None):
    frames = [
        CameraFrame(camera=k, mime_type="image/jpeg", image_base64=v)
        for k, v in frame["images"].items()
    ]
    prompt = prompt.replace("<image>", "〈image〉") + "\n"
    labels = frame.get("views", VIEWS)
    missing = [k for k in frame.get("views", {}) if k not in frame["images"]]
    if missing:
        prompt += "当前没有画面的相机 " + "、".join(missing) + "。不要沿用旧画面。\n"
    if prior:
        before = {
            k: prior["images"][k] for k in frame["images"] if k in prior["images"]
        }
        prompt += f"上次实际动作前（第 {prior['step']} 步，仅供对照）\n"
        prompt += "\n".join(labels.get(k, k) + " <image>" for k in before) + "\n"
        frames[:0] = [
            CameraFrame(camera=k, mime_type="image/jpeg", image_base64=v)
            for k, v in before.items()
        ]
    prompt += "本轮实时画面\n" + "\n".join(
        labels.get(k, k) + " <image>" for k in frame["images"]
    )
    if reference:
        title = labels.get(reference["view"], reference["view"])
        prompt += (
            f"\n用户标注参考图（{title}，第 {reference['step']} 步）<image>\n"
            "蓝框或蓝线可标物体或区域，绿圈和橙箭头提示位置，含义以用户指令为准。"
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


def decision_messages(
    model,
    instruction,
    frame,
    history,
    guidance=(),
    *,
    programming=False,
    waypoints=False,
    prior=None,
    predicting=False,
):
    from . import program

    text = "任务目标 " + instruction.replace("<image>", "〈image〉") + "\n"
    for event in guidance:
        prefix = {
            "history": "上次尝试（已复位，仅供参考）",
            "correction": "失败历史纠偏（已复现原记录）",
        }.get(event["kind"], "用户补充提示")
        text += prefix + "\n" + event["text"].replace("<image>", "〈image〉") + "\n"
    text += f"\n此前执行记录 {history}\nactual 为实测，delta 为本轮实际位移 xyz 毫米，step 是结束步号，via 是中途各点实测，error_mm 是最后指令位置 xyz 的绝对误差（毫米）。"
    reference = guidance[-1].get("reference") if guidance else None
    rules = program.PROMPT if programming else NATIVE
    if not programming and not waypoints:
        rules += PATHS
    if predicting:
        rules += "\n" + PREDICT
    output_format = COLLECT_OUTPUT if getattr(model, "collect_decisions", False) else OUTPUT
    prompt = PROMPT + (WAYPOINTS if waypoints else PIPER) + output_format
    return image_messages(
        prompt + "\n" + rules + "\n" + text, frame, reference, prior
    )


def decide(
    model,
    instruction,
    frame,
    history,
    emit,
    guidance=(),
    *,
    programming=False,
    waypoints=False,
    prior=None,
    predicting=False,
    cancelled=None,
):
    messages = decision_messages(
        model, instruction, frame, history, guidance,
        programming=programming, waypoints=waypoints, prior=prior, predicting=predicting,
    )
    output = visible = ""
    if cancelled is not None and cancelled.is_set():
        raise InterruptedError("模型请求已撤销")
    for chunk in model.generate(messages):
        if cancelled is not None and cancelled.is_set():
            raise InterruptedError("模型请求已撤销")
        output += chunk
        if len(output) > 65536:
            raise ValueError("模型输出过长")
        # Display only the requested public fields, never provider reasoning tokens.
        public = output.rsplit("</think>", 1)[-1]
        if "<think>" in public:
            continue
        lines = [line.strip() for line in public.splitlines()]
        display = "\n".join(line for line in lines if line.startswith(("观察", "预期", "依据", "复核")))
        if display != visible:
            visible = display
            emit("text", text=visible)
    if not output or "<think>" in public:
        raise ValueError("模型没有返回完整的操作记录，未执行")
    fields = {}
    for line in lines:
        if line[:2] in ("观察", "动作", "预期", "依据", "复核") or (
            predicting and line.startswith("接续")
        ):
            if line[:2] in fields:
                if line.startswith("动作"):
                    raise ValueError(
                        "一轮只允许一条动作，整轮未执行。stop 只能单独用于结束整局"
                    )
                raise ValueError(f"本轮重复填写「{line[:2]}」，未执行")
            fields[line[:2]] = line[2:].strip(" ：:。\t`")
    if not all(fields.get(k) for k in ("动作", "观察", "预期")):
        raise ValueError("模型回复缺少观察、预期或动作，未执行")
    cmd = fields["动作"]
    if programming and cmd == "plan":
        source = public.splitlines()
        index = next(
            i for i, line in enumerate(source) if line.strip().startswith("动作")
        )
        code = "\n".join(source[index + 1 :]).strip()
        if code.startswith("```") and code.endswith("```"):
            code = code.partition("\n")[2][:-3].strip()
        fields["动作"] = "plan\n" + code
    elif not (
        cmd == "stop"
        or cmd.startswith("check ")
        or (cmd == "run" if programming else cmd.startswith(("[", "ptp ", "line ")))
    ):
        raise ValueError(
            "请使用 check、plan、run 或 stop"
            if programming
            else "请用一行 JSON 目标点数组、check 或 stop"
        )
    plan = {k: fields[k][:180] for k in ("观察", "预期")}
    if predicting:
        plan["接续"] = fields.get("接续")
    return fields["动作"], plan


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
    orientation = (
        "" if angle is None else f"物体起初朝上的方向与最终朝向相差 {angle} 度。"
    )
    prompt = f"""请检查任务是否完成，只输出两行，禁止发出动作。
结果 成功、失败或无法确认（三选一）
原因 一句话指出决定结论的事实
任务目标 {instruction}
操作提示 {notes}
执行记录 {history}
按实测复核。若任务要求同步或先后，须核对执行顺序，不能仅凭最终位置判定。若要求相对移动 D 毫米且容差 T，实际位移在 [D-T,D+T] 区间内即达标。error_mm 是每轴实际与指令位置的绝对差。
最终夹爪开度（毫米）{frame["grip"]}。{orientation}
用户最新补充优先于原目标。仅核对用户要求的属性，不能默认必须入篮或保持直立。预期不是结果，被拒绝的点未执行，此前各点以实测记录为准。任何一项明确未满足就判失败。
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
    except subprocess.TimeoutExpired:
        return "无法确认", "动作已结束，模型复核超时。请查看实测记录"
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return "无法确认", "模型没有返回有效的复核结果，已保留执行记录"


def degrees(q):
    return [round(math.degrees(x), 2) for x in q]


def park_requirements(opening, metrics=None):
    """Read the same tolerances as the PiPER backend, without choosing a pose."""
    from inspect import signature

    from r2s2r.code_policy.sim_helpers import check_end_of_episode_park

    limits = signature(check_end_of_episode_park).parameters
    degrees = limits["max_joint_err_deg"].default
    gap = opening * limits["min_open_ratio"].default
    text = f"归位要求每臂相对起始或停放关节角的最大误差 ≤ {degrees:g}°，两爪开度均 ≥ {gap:.2f} mm"
    if metrics is not None:
        arms = []
        for side, label in (("left", "左"), ("right", "右")):
            error = metrics[f"park_err_deg_{side}"]
            grip = metrics[f"final_grip_mm_{side}"]
            arms.append(f"{label}臂 {error:g}°、开度 {grip:g} mm")
        text += "。实测" + "，".join(arms)
    return text


def verdict(
    worker, task, instruction, model, history, guidance, emit, peak, initial, audit
):
    from wmllm.env.inspatio.trace import evidence

    from . import motion

    before_grade = worker.env._bundle.data.time
    grade = worker.rpc_finalize()
    settled = worker.env._make_obs()
    final = capture(settled, getattr(worker, "console_mounts", None))
    elapsed = round(worker.env._bundle.data.time - before_grade, 3)
    final["time"] = round(final["time"] + elapsed, 3)
    emit("frame", **final)
    detail, angle, xy = evidence(worker, peak)
    if not grade["safety_passed"] or grade["violations"]:
        return (
            "失败",
            "仿真安全检查未通过 " + "、".join(grade["violations"]) + "　" + detail,
            "仿真检查",
        )
    notes = [e["text"] for e in guidance if e["kind"] == "hint"]
    reference = guidance[-1].get("reference") if guidance else None
    if instruction == task.instruction and not notes:
        if worker.placement is not None:
            review = grade["metrics"]["placement"]
            detail += f" · 目标误差 {review['error_mm']:.1f} mm"
            if not review["passed"]:
                return (
                    "失败",
                    "未通过直立放置的夹持、姿态或落点检查　" + detail,
                    "仿真检查",
                )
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
        }
        missing = [why for k, why in checks.items() if not grade["metrics"][k]]
        if not grade["metrics"]["park_ok"]:
            if not missing:
                missing.append("商品已入篮")
            missing.append(park_requirements(worker.opening, grade["metrics"]))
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
        f"双臂 [x,y,z,roll,pitch,yaw,开度]（毫米、度）初始 {initial}，结束后再保持 {elapsed:g} 秒，最终实测 {final_pose}，相对起点实际位移 xyz 毫米 {motion.displacement(initial, final_pose)}。",
        *audit,
        "独立仿真测量 " + detail,
    ]
    label, reason = assess(model, instruction, final, history, notes, angle, reference)
    return (
        label,
        reason + "　" + detail,
        f"保持 {elapsed:g} 秒后模型复核，仅供参考" if elapsed else "模型复核，仅供参考",
    )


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


class Superseded(Exception):
    """A newer hint arrived before the first control step."""


def submit(emit, guidance, action, rows=None, *, expected_revision=None):
    op = action.split(maxsplit=1)[0]
    label = {"plan": "程序试算 · ", "check": "位姿试算 · ", "run": "执行程序 · "}.get(
        op, ""
    )
    if rows:
        from .motion import summary

        label += {"line": "直线 · ", "ptp": "关节插值 · "}.get(path_mode(action), "")

        label += summary(rows)
    else:
        label = "结束操作" if action == "stop" else "指令有误"
    revision = emit(
        "action",
        name=action,
        targets=rows,
        code=action[5:] if op == "plan" else None,
        label=label,
        **(
            {"expected_revision": expected_revision}
            if expected_revision is not None
            else {}
        ),
    )
    if revision == -1:
        raise Superseded("控制状态或提示已变，旧决定未执行。")
    if revision is not None and revision != len(guidance):
        raise Superseded("提示已变，旧决定未执行。按新提示重新决策。")


def path_mode(action):
    mode = action.removeprefix("check ").strip().partition(" ")[0]
    return mode if mode in ("line", "ptp") else "auto"


def prepare(action, worker, start, previous, guidance, readings=None):
    """Parse a single decision. A program is executable only on its next unchanged turn."""
    from . import motion, program

    op = action.split(maxsplit=1)[0]
    if op == "plan":
        rows = program.compile_steps(action[5:], start, worker.opening, readings)
    elif op == "run":
        if previous is None or previous[0] != len(guidance):
            raise ValueError("没有有效预览或提示已变，请重新提交程序")
        rows = previous[1]
    else:
        raw = action.removeprefix("check ").strip()
        if path_mode(action) != "auto":
            raw = raw.partition(" ")[2]
        rows = motion.waypoints(raw, worker.sides, worker.opening)
    return op, rows


def execution_error(exc):
    from wmllm.env.inspatio.worker import Unreachable

    if not isinstance(exc, Unreachable):
        return str(exc)
    arm = {"left": "左", "right": "右"}.get(exc.side, exc.side)
    why = (
        "只检查位置有解，加入指定朝向后未找到解"
        if exc.position_ok
        else "只检查位置也未找到解"
    )
    if exc.limits:
        why += "。逆解迭代中触及关节限位 " + "、".join(exc.limits)
    if exc.direction:
        why += f"。所请求的指尖伸出方向 xyz 为 {exc.direction}，z 正朝上、负朝下"
    return f"第 {exc.index} 个目标点的{arm}臂逆解失败，整段未执行。{why}"


def run(
    task,
    instruction,
    model,
    emit,
    checkpoint,
    stride,
    *,
    programming=False,
    policy=None,
    rounds=12,
    profile=None,
    views=None,
    execution="serial",
    overlap=duplex.DEFAULT_OVERLAP,
    delay_ms=duplex.DEFAULT_DELAY_MS,
    revision=None,
    actions=None,
    controlled=None,
    audit_observation=None,
    state_observer=None,
    continue_on_error=False,
):
    if (state_observer is not None or continue_on_error) and (controlled or actions is None):
        raise ValueError("Fork capture requires an uncontrolled command replay")
    if controlled is not None:
        if (
            task != controlled.task
            or instruction != controlled.instruction
            or tuple(views or ()) != controlled.views
            or rounds != controlled.rounds
            or programming
            or policy is not None
            or profile is not None
            or execution != "serial"
            or (actions is not None) != (controlled.purpose == "verify")
            or (audit_observation is not None and controlled.purpose != "verify")
        ):
            raise ValueError("受控配置与运行计划不一致")
        limit = controlled.spec["execution"]["max_waypoints_per_round"]
    if actions is not None:
        if (
            model is not None
            or policy
            or programming
            or execution != "serial"
            or not actions
        ):
            raise ValueError("给定动作只支持独立的串行仿真")
        if controlled and len(actions) > rounds:
            raise ValueError("验题回放超过轮数上限")
        rounds = len(actions)
    native = model is not None or actions is not None
    duplex.validate(
        execution, overlap, delay_ms, native=model is not None and not programming
    )
    parallel = execution == "duplex"
    revision = revision or (lambda: None)
    if profile is not None and model is None:
        raise ValueError("已有策略代码不读取试动标定记录")
    if not native and policy is None:
        raise ValueError("模型不可用，请选择模型或显式指定已有策略代码")
    if not native and (
        programming or policy not in policies(task) or instruction != task.instruction
    ):
        raise ValueError("已有策略代码只执行对应场景的默认任务")
    if model is not None and policy is not None:
        raise ValueError("模型决策与已有策略代码不能混用")

    waypoints = stations.uses_rpc(task)
    if waypoints and (profile is not None or not native):
        raise ValueError("该场景支持直接操作和生成策略代码，不支持载入标定或已有策略")

    from wmllm.env.inspatio.judges import PLACE
    from wmllm.env.inspatio.trace import contact_changes, describe_contacts

    from . import motion

    placement = (0.0, 0.0) if model is None and policy == "upright" else None
    min_up = 1.0
    max_travel = 0.0
    prediction = abandoned = None

    def describe(shot, arms, pose, number, issued):
        estimate = "" if waypoints else f"初始视觉估计（毫米）{scene}。"
        text = (
            f"{instruction}\n{estimate}初始双臂 {initial}。\n"
            f"第 {shot['step']} 步双臂实测 {pose}，开度范围 0 到 {worker.opening:g} mm。"
            f"已下发开度指令（毫米）{issued}。"
        )
        if waypoints and worker.robotwin:
            text += "本轮最后一个点执行后，保持指令 0.4 秒再采样。读数仍可能变化。"
        if not waypoints:
            joints = {s: degrees(arm.qpos) for s, arm in arms.items()}
            text += (
                f"当前关节角（度）{joints}，逐轴下限和上限 {limits}。"
                f"本局剩余仿真时间 {(worker.max_steps - shot['step']) / worker.hz:.2f} 秒。"
            )
            if (
                worker.judge == PLACE
                and instruction == task.instruction
                and not any(e["kind"] == "hint" for e in guidance)
            ):
                text += (
                    park_requirements(worker.opening)
                    + f"。起始关节角 {degrees(worker.startup)}，停放关节角 {degrees(worker.park)}。"
                    + f"停放关节角对应的末端位姿（全开时）{rest}。同一末端位姿可能有多组关节解。"
                )
        if profile is not None:
            text += "\n" + monitor.context(arms)
        if point is not None:
            text += f"用户标记在桌面平面上的投影 xy 约 {point} mm。请结合画面和当前要求决定如何操作。"
        return text + f"本局第 {number}/{rounds} 轮。"

    def on_planned(total):
        nonlocal planned, sample_at
        planned = total
        sample_at = duplex.trigger(total, overlap)

    def commit():
        submit(emit, guidance, action, rows, expected_revision=version)
        if profile is not None:
            monitor.note = ""

    def dispatch():
        nonlocal grip
        commit()
        if selected:
            selected.report(emit, "used", "交接核验通过，采用预判")
        if lookahead:
            grip = duplex.Grip(
                start, held, rows, frame["step"], last_contacts, worker.opening
            )
            if waypoints:
                on_planned(len(rows))
            if sample_at is None:
                emit(
                    "duplex",
                    status="skipped",
                    turn=turn + 1,
                    step=frame["step"],
                    reason="本段没有中途观测点",
                )

    def sample(position, shot, obs, command=None):
        nonlocal prediction
        if position != sample_at:
            return
        info = {
            "turn": turn + 1,
            "revision": version,
            "step": shot["step"],
            "time": shot["time"],
            "planned": planned,
            "position": position,
            "completed": len(samples),
            "guidance_count": len(guidance),
            "unit": "waypoint" if waypoints else "step",
            "views": shot["views"].copy(),
            "sides": None
            if waypoints
            else duplex.bilateral(trace.contacts, shot["step"]),
        }
        reason = ""
        if revision() != version:
            reason = "控制状态或提示已变"
        elif grip.fault:
            reason = grip.fault
        elif abandoned and not abandoned.done.is_set():
            reason = "上次撤销的预判请求尚未结束"
        elif not duplex.updated(shot, frame):
            reason = "视角已变或缺少同步的新画面"
        elif profile is not None and monitor.alerts():
            reason = "现场标定告警，等执行后复看"
        if reason:
            emit("duplex", status="skipped", reason=reason, **info)
            return
        if waypoints:
            arms, issued = obs.arms, held
        else:
            arms = {s: worker._arm(s, obs) for s in worker.sides}
            issued = {
                **held,
                **{s: round(v * 1000, 2) for s, v in command.gripper_targets.items()},
            }
        prompt = describe(shot, arms, motion.state(arms), turn + 1, issued)
        expected = duplex.endpoint(start, rows)
        unit = "目标点" if waypoints else "控制步"
        prompt += (
            f"\n第 {turn} 轮仍在执行，已走 {position}/{planned} 个{unit}，"
            f"采样时刻 {shot['time']} 仿真秒。已完成的目标点实测 {samples}。"
            f"本段指令 {action}，未完成的目标点 {rows[len(samples) :]}。"
            f"本段指令预计终点 {expected}，尚非实测。下一段位姿的 null 以交接后的实测为准，开度的 null 延续原指令。"
            f"执行前观察和预期 {plan}。"
        )
        if grip.review:
            prompt += grip.review + "，请选复看。"
        if not waypoints:
            prompt += (
                f"预计第 {frame['step'] + planned} 步发完，末尾最多另等 0.4 仿真秒收稳。"
                f"截至采样的接触记录 {describe_contacts(trace, worker.hz) or '无'}。"
                f"当前双指同时接触的手 {info['sides']}。"
            )
        # Materialize the snapshot on the physics thread. Nothing in the inference
        # thread may read live robot state, mutate the history, or post UI events.
        predict = partial(
            decide,
            model,
            prompt,
            shot,
            history.copy(),
            guidance=guidance,
            waypoints=waypoints,
            prior=frame,
            predicting=True,
        )
        prediction = duplex.Prediction(predict, expected, **info)
        prediction.report(emit, "started", "已取执行中的画面，预判下一轮")

    def poll():
        nonlocal prediction, abandoned
        if revision() != version or grip.fault:
            prediction.cancelled.set()
            prediction.report(emit, "discarded", grip.fault or "控制状态或提示已变")
            abandoned, prediction = prediction, None
        else:
            prediction.poll(emit)

    def on_waypoint(index, shot):
        grip.observe(shot["grip"])
        sample(index, shot, worker.obs)
        if prediction:
            poll()

    def handover():
        nonlocal abandoned
        reason = ""
        sides = duplex.bilateral(last_contacts, frame["step"])
        prediction.info["sides"] = sides
        if ended or error or ticks < planned or len(samples) != len(rows):
            reason = "本段未完整执行或仿真已结束"
        elif not duplex.updated(frame, prediction.info):
            reason = "交接时视角已变或缺少更新的完整画面"
        elif not waypoints and not outcome.info.get("settled"):
            reason = "机械臂尚未收稳，按新画面复看"
        elif profile is not None and (
            monitor.alerts() or sum(monitor.strikes.values()) > strikes
        ):
            reason = "现场标定告警，按新画面复看"
        else:
            reason = grip.fault or duplex.check_pose(
                prediction.expected, held, actual, sides or ()
            )
        result = prediction.resolve(emit, checkpoint, revision, delay_ms, reason)
        if result is None:
            if not prediction.done.is_set():
                abandoned = prediction
            return None
        proposal, notes = result
        if proposal == "stop" or proposal.startswith("check "):
            reason = "结束或试算须按最新画面决定"
        else:
            try:
                _, targets = prepare(proposal, worker, actual, None, guidance)
                if waypoints and path_mode(proposal) != "auto":
                    reason = "该场景不支持候选插值方式"
                else:
                    reason = grip.authorize(notes.get("接续"), targets, held)
                    if not reason and prediction.mode != "复看":
                        reason = duplex.check_angles(
                            prediction.expected, actual, targets
                        )
            except ValueError:
                reason = "预判未通过目标点校验"
        if reason:
            prediction.report(emit, "discarded", reason)
            return None
        return prediction

    def on_tick(env, command, obs):
        nonlocal min_up, max_travel
        impacts = len(trace.impacts)
        trace(env, command, obs)
        if grip is not None:
            grip.observe(obs.gripper_pos, scale=1000)
        b = env._bundle
        min_up = min(min_up, b.data.xmat[b.item_bid, 8])
        max_travel = max(max_travel, math.dist(item_start, b.data.xipos[b.item_bid]))
        index = command.metadata.get("waypoint")
        if index and index > len(samples):
            samples.append(
                {
                    "step": obs.step,
                    "actual": motion.state({s: worker._arm(s) for s in worker.sides}),
                }
            )
        due = sample_at is not None and obs.step - frame["step"] == sample_at
        if due or obs.step % stride == 0 or len(trace.impacts) > impacts:
            shot = capture(obs, mounts)
            emit("frame", **shot)
            if due:
                sample(sample_at, shot, obs, command)
        if prediction:
            poll()
        checkpoint()

    if waypoints:
        worker = stations.Station(task)
    else:
        from wmllm.env.inspatio.worker import PiperWorker

        worker = PiperWorker(
            on_tick=on_tick, high_rate=native, placement=placement
        )
    try:
        observed = worker.reset(task)
        if state_observer is not None:
            state_observer(worker.env.physical_state_summary())
        if controlled and audit_observation:
            audit_observation("reset", worker.env.privileged_state())
        prior = None
        if waypoints:
            frame = worker.frame(views)
        else:
            mounts = cameras.layout(worker.obs, task)
            if views is not None:
                if not views or not set(views) <= mounts.keys():
                    raise ValueError("视角已变化，请重新选择")
                mounts = {k: mounts[k] for k in views}
            worker.console_mounts = mounts
            if model is not None and not any(
                cameras.read(worker.obs, k) is not None for k in mounts
            ):
                raise ValueError(
                    "未收到任何初始画面，视觉模型未执行。仍可单独测量控制响应。"
                )
            if profile is not None:
                from . import calibration

                if (
                    profile.get("scene")
                    and profile["scene"]
                    != task.init_kwargs["scene_ref"] + "/" + task.task_id
                ):
                    raise ValueError("场景已变化，本局未执行，请重新标定")
                if profile["signature"] != calibration.signature(worker):
                    raise ValueError("机器或起始状态已变化，本局未执行，请重新标定")
                monitor = calibration.Monitor(profile, mounts)
                # Pin the exact evidence once. Replays must not reload a newer calibration.
                emit(
                    "calibration",
                    quality=profile["quality"],
                    signature=profile["signature"],
                    profile=profile,
                )
            # Simulator measurements stay out of the policy input, until the final review.
            bundle = worker.env._bundle
            item_start = bundle.data.xipos[bundle.item_bid].copy()
            schedule = []
            stride = max(1, round(stride * worker.hz / 50))
            worker.views = []
            frame = capture(worker.obs, mounts)
        initial = motion.state(observed.arms) if native else None
        emit(
            "frame",
            **frame,
            actual=initial,
            opening_mm=worker.opening,
            contact_sensing=not waypoints,
            gripper_measurement="single_finger" if waypoints else "total_opening",
        )
        history = []
        held = {}
        last_touch = {}
        last_contacts = None if waypoints else {}
        refusals = 0
        if native and not waypoints:
            scene = motion.tabletop(worker, mounts)
            kin = worker.kin[worker.sides[0]]
            limits = [degrees(kin.q_min), degrees(kin.q_max)]
            rest = motion.state(
                {s: worker.arm_at(s, worker.park, worker.opening) for s in worker.sides}
            )
        pending = upcoming = None
        turn = 0
        while turn < rounds:
            turn += 1
            lookahead = parallel and turn < rounds
            cancelled = False
            rejected = False
            checkpoint()
            version = revision() if parallel else None
            guidance = emit("turn", number=turn) or []
            if controlled:
                guidance = []
            selected, upcoming = upcoming, None
            prediction = planned = sample_at = grip = None
            if selected and (
                selected.info["revision"] != version
                or revision() != version
                or selected.info["turn"] != turn
                or selected.info["guidance_count"] != len(guidance)
            ):
                selected.report(emit, "discarded", "场次、控制状态或提示已变")
                selected = None
            trace = ContactTrace()
            error = warning = diagnosis = ""
            plan = {}
            receipt = {}
            samples = []
            rows = None
            op = ""
            preview = ""
            ticks = 0
            submitted = False
            ended = False
            if native:
                if not frame["images"]:
                    raise ValueError("当前没有同步的相机画面，未下发动作")
                reference = guidance[-1].get("reference") if guidance else None
                point = None if waypoints else mark_xy(reference, worker)
                start = motion.state(observed.arms)
                readings = None
                if profile is not None:
                    monitor.observe(worker.obs, observed.arms, frame)
                context = describe(frame, observed.arms, start, turn, held)
                if controlled:
                    context += f"每轮最多 {limit} 个目标点，须在预算内单独用一轮 stop 结束。"
                if selected and selected.mode == "复看":
                    proposal, notes = selected.result
                    context += (
                        f"\n第 {selected.info['step']} 步在途草稿，仅供本轮参考，未执行。"
                        f"当时预期 {notes['预期']}。备选动作 {proposal}。"
                        "对照交接后的实时画面和上一段实测，重新判断条件是否成立。"
                        "可以修改或放弃草稿，请重新输出完整决定。"
                    )
                    selected.report(
                        emit, "review", "草稿未执行，由模型按交接新图重新决定"
                    )
                    selected = None
                if profile is not None and programming:
                    readings = monitor.values(observed.arms)
                    context += (
                        "\n程序可按下标读七项标定量，origin 为基准位姿和开度。"
                        "若提供 plus / minus，数值为正向 / 反向的局部实测变化与指令之比，"
                        f"角增益按世界轴旋转向量计算，None 不可用。{readings}"
                    )
                previous, pending = pending, None
                if programming:
                    ready = previous is not None and previous[0] == len(guidance)
                    context += (
                        "上一轮程序已通过试算，可以 run 或改写。"
                        if ready
                        else "当前无可执行程序，请试算或编写 plan。"
                    )
                if controlled and audit_observation:
                    # Build exactly the native model input, even on offline replay.
                    messages = decision_messages(
                        None, context, frame, history, waypoints=True, prior=prior
                    )
                    audit_observation("messages", messages)
                try:
                    if actions is not None:
                        action = actions[turn - 1]
                    elif selected:
                        action, plan = selected.result
                        emit("text", text=f"观察 {plan['观察']}\n预期 {plan['预期']}")
                    else:
                        decide_now = partial(
                            decide,
                            model,
                            context,
                            frame,
                            history.copy() if parallel else history,
                            guidance=guidance,
                            programming=programming,
                            waypoints=waypoints,
                            prior=prior,
                        )
                        if parallel:
                            request = duplex.Request(decide_now)
                            decision = request.read(
                                emit, checkpoint, revision, version, abandoned
                            )
                            if decision is None:
                                if not request.done.is_set():
                                    abandoned = request
                                cancelled = True
                            else:
                                action, plan = decision
                        else:
                            action, plan = decide_now(emit)
                except ValueError as exc:
                    action = "无有效指令"
                    error = "模型回复无效，未执行" if controlled else str(exc)
                checkpoint()
                try:
                    if cancelled:
                        raise Superseded("控制状态或提示已变，旧决定未执行。")
                    try:
                        if not error and action != "stop":
                            if controlled and not action.startswith(("[", "check ")):
                                raise ValueError("评测仅接受目标点、check 或 stop")
                            op, rows = prepare(
                                action, worker, start, previous, guidance, readings
                            )
                            if controlled and len(rows) > limit:
                                raise ValueError("目标点超过评测上限")
                            if waypoints:
                                if path_mode(action) != "auto":
                                    raise ValueError(
                                        "此场景只支持目标点，请去掉 line 或 ptp"
                                    )
                                if op not in ("plan", "check"):
                                    dispatch()
                                    submitted = True
                                    error, ended = worker.execute(
                                        rows,
                                        held,
                                        checkpoint,
                                        samples,
                                        emit,
                                        views,
                                        on_waypoint=on_waypoint if lookahead else None,
                                    )
                                    if prediction:
                                        prediction.boundary = time.monotonic()
                                    ticks = len(samples)
                                    observed = worker.obs
                                    if ended and error:
                                        error += "，已达到仿真步数上限"
                            else:
                                batch, desired = motion.batch(rows, observed.arms, held)
                                if op in ("plan", "check"):
                                    duration, endpoint = worker.preview(
                                        batch, path=path_mode(action), with_joints=True
                                    )
                                else:
                                    outcome = worker.step(
                                        batch,
                                        path=path_mode(action),
                                        before_execute=dispatch,
                                        on_planned=on_planned if lookahead else None,
                                    )
                                    if prediction:
                                        prediction.boundary = time.monotonic()
                                    ticks = outcome.executed_steps
                    except ValueError as exc:
                        if submitted or (
                            not waypoints and worker.obs.step != frame["step"]
                        ):
                            raise
                        error = ("目标点指令无效，未执行" if controlled else
                                 str(exc) if waypoints else execution_error(exc))
                        if selected:
                            raise Superseded(
                                "预判未通过执行校验，按新画面重算。" + error
                            ) from exc
                    if not ticks and not submitted:
                        commit()
                except Superseded as exc:
                    if selected:
                        selected.report(emit, "discarded", str(exc))
                    cancelled = True
                    error, warning = "", str(exc)
                if ticks and not waypoints:
                    held = desired
                    schedule.extend(
                        "+".join(sorted(row)) for row in rows[: len(samples)]
                    )
                    if profile is not None:
                        strikes = sum(monitor.strikes.values())
                        monitor.compare(
                            batch,
                            observed.arms,
                            outcome.observation.arms,
                            trace.contacts,
                        )
                    observed = outcome.observation
                    ended = outcome.terminated or outcome.truncated
                    last_contacts = trace.contacts
                    warning = contact_changes(trace, last_touch, worker.obs.step, held)
                elif not (ticks or cancelled or error):
                    ended = action == "stop"
                    if op in ("plan", "check"):
                        if waypoints:
                            preview = "格式和开度通过。机械臂未动，未验证可达性或碰撞。"
                        else:
                            target_q = {s: degrees(q) for s, q in endpoint.items()}
                            preview = (
                                f"试算通过，指令段 {duration / worker.hz:.2f} 秒，末尾最多另等 0.4 秒收稳。"
                                f"预计终点关节角（度）{target_q}。机械臂未动，未检查碰撞。"
                            )
                        if op == "check" and history and history[-1].get("preview"):
                            preview += " 上一轮也只做了试算，实测没有变化。请核对最新指令，已满足可用 stop 结束。"
                        if op == "plan":
                            pending = (len(guidance), rows)
            else:
                side = worker.cases[task.seed]["side"]
                action = [side, "grasp", "carry", "release", "park"][turn - 1]
                emit("action", name=action, label=ACTIONS[action])
                outcome = worker.step(skill(action))
                ticks = outcome.executed_steps
                error, warning, diagnosis = feedback(
                    worker, action, outcome, frame, capture(worker.obs, mounts), trace
                )
                ended = (
                    outcome.terminated
                    or outcome.truncated
                    or action == "park"
                    or bool(error)
                )
            if ticks:
                prior = frame
            if waypoints and submitted:
                # Even a rejected planning attempt can advance the backend step counter.
                frame = worker.frame(views)
            elif ticks:
                frame = capture(worker.obs, mounts)
            emit("frame", **frame)
            if native:
                actual = motion.state(observed.arms)
                diagnosis = (
                    "此后端未提供接触读数"
                    if waypoints
                    else describe_contacts(trace, worker.hz)
                )
                if grip and ticks and not error:
                    grip.fault = grip.check(last_contacts, frame["step"], actual, held)
                    if grip.fault:
                        warning = "。".join(filter(None, [warning, grip.fault]))
                receipt = {
                    "actual": actual,
                    "command_mm": held.copy(),
                    "joints_deg": {
                        s: degrees(arm.qpos)
                        for s, arm in observed.arms.items()
                        if arm.qpos is not None
                    },
                    "delta": motion.displacement(start, actual),
                    "step": frame["step"],
                }
                if profile is not None:
                    monitor.observe(worker.obs, observed.arms, frame)
                    receipt["calibration"] = monitor.status()
                if preview:
                    receipt["preview"] = preview
                if samples:
                    receipt["via"] = (
                        samples[:-1]
                        if waypoints or len(samples) == len(rows)
                        else samples
                    )
                    receipt["error_mm"] = motion.residual(
                        rows[:ticks] if waypoints else rows, actual
                    )
                # An infeasible dry run is useful feedback, not a failed execution.
                rejected = bool(
                    error and not ticks and not (op in ("check", "plan") and rows)
                )
                if ticks:
                    refusals = 0
                elif rejected:
                    refusals = (refusals % 3) + 1
            emit(
                "feedback",
                ticks=ticks,
                contacts=trace.contacts,
                diagnosis=diagnosis,
                error=error or None,
                warning=warning,
                hold=not controlled and rejected and refusals == 3 and not ended and turn < rounds,
                calibration_alert=monitor.alerts() if profile is not None else "",
                **receipt,
            )
            if cancelled:
                turn -= 1
                continue
            history.append(
                {
                    "动作": action[:2505],
                    **({"展开目标": rows} if op in ("plan", "run") and rows else {}),
                    **plan,
                    "结果": error or warning or preview or f"执行 {ticks} 步",
                    "接触": diagnosis,
                    **receipt,
                }
            )
            if prediction:
                upcoming = handover()
            if state_observer is not None:
                state_observer(worker.env.physical_state_summary())
            if ended or (actions is not None and error and not controlled and not continue_on_error):
                break
        checkpoint()
        if controlled:
            physical = worker.finalize()
            if (physical.get("evaluated") is not True or physical.get("judge_ref") != controlled.judge_ref
                    or type(physical.get("task_success")) is not bool):
                raise RuntimeError("终局判分无效")
            if controlled.purpose == "verify" and worker.finalize() != physical:
                raise RuntimeError("重复结算改变了物理时间或判分结果")
            stopped = action == "stop" and ended and not error
            met = physical["task_success"]
            timed_out = not stopped and turn == controlled.rounds
            return dict(
                physical,
                explicit_stop=stopped,
                end_reason="stop" if stopped else "timeout" if timed_out else "truncated",
                rounds_used=turn,
                physical_goal_met=met,
                physical_goal_met_at_timeout=timed_out and met,
                task_success=stopped and met,
            )
        if actions is not None:
            return
        if waypoints:
            emit("review")
            notes = [e["text"] for e in guidance if e["kind"] == "hint"]
            notes.append(
                f"初始双臂 {initial}，最后实测 {actual}，位移（毫米）{motion.displacement(initial, actual)}。开度为单指行程。"
            )
            label, reason = assess(
                model, instruction, frame, history, notes, None, reference
            )
            if not ended:
                reason = f"已用完 {rounds} 轮。" + reason
            elif action != "stop":
                reason = "已达到仿真步数上限。" + reason
            emit("result", label=label, reason=reason, source="模型复核，仅供参考")
            return
        peak = round(math.degrees(math.acos(max(-1, min(1, min_up)))), 1)
        audit = [
            f"执行阶段物体中心相对起点最大位移 {max_travel * 1000:.2f} mm。",
            f"已走完的目标点顺序 {schedule}。+ 表示同点下发，是否同步运动须看实测。",
        ]
        label, reason, source = verdict(
            worker,
            task,
            instruction,
            model,
            history,
            guidance,
            emit,
            peak,
            initial,
            audit,
        )
        if model is not None and not ended:
            reason = f"已用完 {rounds} 轮。" + reason
        emit("result", label=label, reason=reason, source=source)
    finally:
        if prediction:
            prediction.cancelled.set()
        worker.close()
