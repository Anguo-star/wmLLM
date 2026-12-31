"""Run python3 -m apps.console.server from the project root."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import traceback
import urllib.error
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import benchmark_api

PAGE = Path(__file__).with_name("index.html")
PICKER = ("scene_picker.css", "scene_picker.js", "benchmark_picker.css", "benchmark_picker.js",
          "episode_timeline.css", "episode_timeline.js", "nero_pour.js")
MAX_ROUNDS = 999
TIMING_FIELDS = ("execution", "overlap", "delay_ms")


def validate_rounds(rounds):
    if type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError(f"决策上限请输入 1 至 {MAX_ROUNDS} 的整数")


def load_page():
    """Keep the served page self-contained for srcdoc and exported recordings."""
    page = PAGE.read_text(encoding="utf-8")
    for name in PICKER:
        marker = "/*__" + name.replace(".", "_").upper() + "__*/"
        page = page.replace(marker, PAGE.with_name(name).read_text(encoding="utf-8"))
    return page.encode("utf-8")


def revision():
    """Fingerprint the running console's sources, independent of Git and mtimes."""
    package = PAGE.parents[2] / "wmllm"
    from wmllm.real2sim import inspatio_runtime

    files = [PAGE, package / "calibration.py", package / "real2sim.py"]
    files.extend(PAGE.with_name(name) for name in PICKER)
    files.extend(sorted((package / "eval").glob("catalog*.py")))
    files.extend(sorted((package / "eval/benchmarks").rglob("*.py")))
    files.extend(sorted((package.parent / "configs/eval/manifests").glob("*.json")))
    files.append(package.parent / "configs/eval/track_b/robots.yaml")
    files.extend([package / "paths.py", package.parent / "configs/eval/assets.json"])
    files.append(package / "eval/benchmark.py")
    files.extend(package / "eval" / name for name in ("runner.py", "verification.py"))
    files.extend(
        [package / "_yaml.py", package.parent / "configs/eval/scene_profiles.yaml"]
    )
    extra = inspatio_runtime() / "assets/inspatio/extra/public.sha256"
    if extra.is_file():
        files.append(extra)
    files.extend(
        sorted(
            path for path in (package / "dataset/cot").rglob("*.py")
            if "__pycache__" not in path.parts
        )
    )
    for path in (
        PAGE.parent,
        package / "workflow/native",
        package / "agent/rua",
        package / "api",
        package / "env/inspatio",
        package / "env/robotwin",
        package / "env/bimanual_code",
    ):
        files.extend(sorted(path.glob("*.py")))
    files.extend(
        sorted((package.parent / "configs/real2sim/scenes/inspatio").glob("*.yaml"))
    )
    for p in (
        "configs/data/cot/tasks/default.yaml",
        "wmllm/agent/backends/accounts.py",
        "wmllm/env/kinematics.py",
        "wmllm/env/nero_twin.py",
        "configs/real2sim/nero_lab.json",
        "configs/real2sim/nero_camera.json",
        "configs/real2sim/nero_pour.json",
        "tools/sim/nero_pour.py",
        "tools/sim/nero_trial.py",
        "tools/sim/nero_review.py",
        "examples/real_robot/nero_edge.py",
        "tools/sim/nero_table.py",
        "tools/sim/nero_physics.py",
        "wmllm/env/nero_pour.py",
        "wmllm/env/nero_ik.py",
        "tools/sim/nero_lab.py",
        "tools/sim/nero_eval.py",
        "tools/sim/nero_records.py",
        "configs/real2sim/profiles.json",
        "configs/real2sim/robots/nero_dual.urdf",
        "tools/sim/nero_rua.py",
        "tools/sim/audit_real2sim.py",
        "tools/sim/sample_real2sim.py",
    ):
        files.append(package.parent / p)
    files.append(package.parent / "environments/sim/console/uv.lock")
    digest = sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes() if path.is_file() else b"<missing>")
    return digest.hexdigest()


class Stopped(Exception):
    pass


def attempt_summary(events):
    """Keep evidence and command receipts, without replaying images as current input."""
    lines = []
    grip = {}
    text = ""
    for event in events:
        kind = event["kind"]
        if kind == "frame":
            grip = event["grip"]
        elif kind == "calibration":
            lines.append(
                f"该局使用过现场标定 {event['signature'][:10]}，以本局读数为准"
            )
        elif kind == "text":
            text = event["text"].replace("\n", " ")[:180]
        elif kind == "action":
            command = event.get("code") or event["name"]
            if event.get("targets") and not event.get("code"):
                # Keep path and preview semantics even when names are truncated.
                prefix = command.partition("[")[0]
                command = f"{prefix}{event['targets']}"
            lines.append(f"{command} · {text}")
            text = ""
        elif kind == "feedback":
            result = (
                event["error"]
                or event.get("warning")
                or event.get("preview")
                or f"{event['ticks']} 步"
            )
            pose = (
                f"实测 {event['actual']}" if event.get("actual") else f"夹爪毫米 {grip}"
            )
            if event.get("via"):
                pose += f"，途经点 {event['via']}"
            if event.get("command_mm"):
                pose += f"，开度指令 {event['command_mm']}"
            lines.append(f"执行反馈 {result}，{pose}。{event.get('diagnosis', '')}")
        elif kind == "result":
            lines.append(f"本局{event['label']}，{event['reason']}")
        elif kind in ("hint", "error"):
            lines.append(("用户提示 " if kind == "hint" else "中断 ") + event["text"])
    return "\n".join(lines)


class Session:
    def __init__(self, execute):
        self.execute = execute
        self.lock = threading.Condition()
        self.state = "idle"
        self.events = []
        self.id = 0
        self.selection = {}
        self.reference = None
        self.ending = False
        self.turn_revision = self.turn_number = 0
        self.control_version = 0

    def version(self):
        with self.lock:
            return self.control_version

    def save(self, path):
        """Only hand off a settled run. Live simulation state stays in this process."""
        with self.lock:
            if self.state not in ("idle", "finished", "error", "stopped"):
                return False
            if self.id:
                record = {
                    "id": self.id,
                    "state": self.state,
                    "selection": self.selection,
                    "events": self.events,
                }
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    "w", dir=path.parent, delete=False, encoding="utf-8"
                ) as tmp:
                    json.dump(record, tmp, ensure_ascii=False)
                Path(tmp.name).replace(path)
            return True

    def restore(self, path):
        if path.exists():
            record = json.loads(path.read_bytes())
            self.id, self.state = record["id"], record["state"]
            self.selection, self.events = record["selection"], record["events"]
            path.unlink()

    def control(self, command, data):
        with self.lock:
            if command != "run" and data.get("id") != self.id:
                raise ValueError("场次已切换，请刷新")
            source = data if command == "run" else self.selection
            if "evaluation" in source or source.get("purpose") in (
                "trial",
                "verify",
                "official",
            ):
                if command in ("pause", "resume"):
                    raise ValueError("受控评测不支持暂停，如需中断请停止")
                if (
                    command in ("hint", "retry", "marks")
                    or "marks" in data
                    or "hint" in data
                ):
                    raise ValueError("受控评测禁止提示、重试或标注")
            marks = data.get("marks")
            if marks is not None:
                from wmllm.workflow.native.marks import validate

                if command == "run" and data.get("model") == "script":
                    raise ValueError(
                        "已有策略代码不读取标注，请选择原生操控或生成策略代码"
                    )
                if command == "hint" and self.state != "paused":
                    raise ValueError("请暂停后标注最新帧")
                idx = (
                    sum(e["kind"] == "frame" for e in self.events) - 1
                    if command == "hint"
                    else 0
                )
                if command == "run":
                    available = (
                        data.get("views") or [marks.get("view")]
                        if isinstance(marks, dict)
                        else []
                    )
                else:
                    frames = [e for e in self.events if e["kind"] == "frame"]
                    available = frames[idx]["images"] if 0 <= idx < len(frames) else []
                validate(marks, idx, available)
            if command in ("hint", "retry"):
                note = data.get("hint")
                if marks and not note:
                    note = "请参考画面标注"
                if self.selection.get("model") in (None, "script"):
                    raise ValueError("请先选择视觉模型")
                if not isinstance(note, str) or not 1 <= len(note.strip()) <= 500:
                    raise ValueError("请输入 1 至 500 字的提示")
                turn = 1 + sum(e["kind"] == "turn" for e in self.events)
                hint = {
                    "kind": "hint",
                    "text": note.strip(),
                    "turn": turn if command == "hint" else 1,
                }
                if marks:
                    hint["marks"] = marks
                if command == "hint":
                    if (
                        self.state not in ("running", "paused")
                        or self.ending
                        or any(e["kind"] in ("review", "result") for e in self.events)
                    ):
                        raise ValueError("本局没有剩余决策，请用带记录重试")
                    if marks:
                        self.reference = None
                    self.control_version += 1
                    self.events.append(hint)
                    self.state = "running"
                    self.lock.notify_all()
                    return
            if command in ("run", "retry"):
                if self.state in ("running", "paused", "stopping"):
                    raise ValueError("已有任务运行中")
                if command == "retry":
                    timing = {k: data[k] for k in TIMING_FIELDS if k in data}
                    validate_timing({**self.selection, **timing})
                    if "rounds" in data:
                        validate_rounds(data["rounds"])
                        self.selection["rounds"] = data["rounds"]
                    self.selection.update(timing)
                    if "calibration" in data:
                        if data["calibration"] is None:
                            self.selection.pop("calibration", None)
                        else:
                            self.selection["calibration"] = data["calibration"]
                    previous = [e for e in self.events if e["kind"] == "history"][-1:]
                    previous.append(
                        {
                            "kind": "history",
                            "run": self.id,
                            "text": attempt_summary(self.events),
                        }
                    )
                    self.events = [*previous, hint]
                else:
                    self.selection = {k: v for k, v in data.items() if k != "marks"}
                    self.events = []
                    if marks:
                        self.events.append(
                            {
                                "kind": "hint",
                                "text": "请参考画面标注",
                                "marks": marks,
                                "turn": 1,
                            }
                        )
                self.reference = None
                self.ending = False
                self.id += 1
                self.control_version += 1
                self.state = "running"
                threading.Thread(target=self._run, daemon=True).start()
                return
            transition = {
                ("running", "pause"): "paused",
                ("paused", "resume"): "running",
                ("running", "stop"): "stopping",
                ("paused", "stop"): "stopping",
            }
            if (self.state, command) not in transition:
                raise ValueError("当前状态不支持此操作")
            self.control_version += 1
            self.state = transition[self.state, command]
            self.lock.notify_all()

    def checkpoint(self):
        with self.lock:
            self.lock.wait_for(lambda: self.state != "paused")
            if self.state == "stopping":
                raise Stopped

    def emit(self, kind, **data):
        with self.lock:
            self.checkpoint()
            if kind == "action":
                if (
                    data.pop("expected_revision", self.control_version)
                    != self.control_version
                ):
                    return -1
                revision = sum(e["kind"] in ("hint", "history") for e in self.events)
                if revision != self.turn_revision:
                    return revision
                self.ending = data.get(
                    "name"
                ) == "stop" or self.turn_number >= self.selection.get("rounds", 12)
            self.events.append(dict(kind=kind, **data))
            if kind == "feedback" and data.get("hold") and "evaluation" not in self.selection:
                self.control_version += 1
                self.state = "paused"
            if kind == "turn":
                notes = [e for e in self.events if e["kind"] in ("hint", "history")]
                self.turn_revision = len(notes)
                self.turn_number = data["number"]
                if self.reference is None:
                    marks = next(
                        (e["marks"] for e in reversed(notes) if "marks" in e), None
                    )
                    if marks:
                        from wmllm.workflow.native.marks import reference

                        frames = [e for e in self.events if e["kind"] == "frame"]
                        shot = frames[marks["frame"]]
                        if marks["view"] not in shot["images"]:
                            raise ValueError("标注视角缺帧，请重新标注")
                        self.reference = reference(marks, shot)
                if self.reference:
                    notes[-1] = dict(notes[-1], reference=self.reference)
                return notes

    def _run(self):
        end = "finished"
        try:
            self.execute(self.selection, self.emit, self.checkpoint)
        except Stopped:
            end = "stopped"
        except Exception as exc:  # noqa: BLE001 - always release the session on worker failure
            traceback.print_exc()
            end = "error"
            message = "仿真异常，请检查终端日志"
            if isinstance(exc, urllib.error.HTTPError):
                message = f"模型服务返回 HTTP {exc.code}，请检查模型名、密钥和调用额度"
            elif isinstance(exc, subprocess.TimeoutExpired):
                message = "模型响应超时，未继续执行动作"
            elif isinstance(exc, OSError):
                message = "连接失败，请检查模型服务地址和仿真依赖"
            elif isinstance(exc, ValueError):
                message = str(exc)[:180]
            with self.lock:
                self.events.append({"kind": "error", "text": message})
        with self.lock:
            self.state = "stopped" if self.state == "stopping" else end

    def read(self, run_id=0, offset=0):
        with self.lock:
            # While editing the next run, only fetch frames if another tab starts it.
            if offset == -1:
                offset = len(self.events)
            start = (
                offset if self.id == run_id and 0 <= offset <= len(self.events) else 0
            )
            return {
                "id": self.id,
                "state": self.state,
                "start": start,
                "selection": self.selection,
                "events": self.events[start : start + 80],
                "more": start + 80 < len(self.events),
            }


class CalibrationStore:
    """Run probes in an isolated scene. Publish only complete, immutable snapshots."""

    def __init__(self, tasks, folder, measure):
        self.tasks, self.folder, self.measure = tasks, folder, measure
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.job = {}

    def _file(self, scene):
        if scene not in self.tasks:
            raise ValueError("请选择可用场景")
        return self.folder / (sha256(scene.encode()).hexdigest() + ".json")

    def read(self, scene, job_id=None, offset=None):
        path = self._file(scene)
        with self.lock:
            info = dict(self.job) if self.job.get("scene") == scene else {}
            # Only the open inspector requests images. A new job resets its cursor.
            trace = info.pop("trace", [])
            if offset is not None and info.get("job_id"):
                start = (
                    offset
                    if job_id == info["job_id"] and 0 <= offset <= len(trace)
                    else 0
                )
                info.update(start=start, trace=trace[start:])
        if info.get("running"):
            return info
        try:
            raw = path.read_bytes()
            report = json.loads(raw)
            if report["scene"] != scene or not report["signature"]:
                raise ValueError
        except FileNotFoundError:
            return info
        except (KeyError, ValueError, TypeError):
            return dict(info, message="本地记录无效，请重新标定")
        return dict(info, revision=sha256(raw).hexdigest(), profile=report)

    def resolve(self, scene, revision):
        record = self.read(scene)
        if not revision or record.get("revision") != revision:
            raise ValueError("标定记录已变化，请重新查看后选择")
        return record["profile"]

    def control(self, scene, stop=False):
        path = self._file(scene)
        with self.lock:
            if stop:
                if self.job.get("scene") != scene or not self.job.get("running"):
                    raise ValueError("当前场景没有正在进行的标定")
                self.cancel.set()
                return
            if self.job.get("running"):
                raise ValueError("已有标定在运行，请等待完成或先取消")
            self.cancel.clear()
            self.job = {
                "scene": scene,
                "running": True,
                "job_id": uuid.uuid4().hex,
                "trace": [],
                "label": "正在创建独立仿真副本",
            }
            threading.Thread(target=self._run, args=(scene, path), daemon=True).start()

    def _run(self, scene, path):
        def progress(done, total, entry):
            with self.lock:
                self.job.update(done=done, total=total)
                if isinstance(entry, str):
                    self.job["label"] = entry
                else:
                    self.job["trace"].append(entry)
                    self.job["label"] = ""

        def checkpoint():
            if self.cancel.is_set():
                raise Stopped

        error = None
        try:
            profile = self.measure(self.tasks[scene], progress, checkpoint)
            raw = json.dumps(
                dict(profile, scene=scene), ensure_ascii=False, allow_nan=False
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                draft = Path(tmp) / path.name
                draft.write_text(raw, encoding="utf-8")
                with self.lock:
                    checkpoint()
                    draft.replace(path)
                    self.job["running"] = False
            return
        except Stopped:
            error = "标定已取消，未覆盖原记录"
        except Exception as exc:  # noqa: BLE001 - end the job even on simulator failure
            traceback.print_exc()
            error = (
                str(exc)[:150]
                if isinstance(exc, ValueError)
                else "标定失败，请检查运行日志"
            )
        with self.lock:
            self.job.update(running=False, message=error)


def validate_timing(data):
    from wmllm.workflow.native.duplex import validate

    native = data.get("model") != "script" and not data.get("programming")
    validate(native=native, **{k: data[k] for k in TIMING_FIELDS if k in data})


def configure_mode(data, catalog):
    """Policy selection is explicit. Never dispatch based on a goal or an image."""
    validate_timing(data)
    if data.get("model") == "script":
        policy = data.setdefault("policy", "inspatio")
        if (
            "calibration" in data
            or "programming" in data
            or "rounds" in data
            or not isinstance(policy, str)
            or policy not in catalog["policies"].get(data.get("scene"), {})
        ):
            raise ValueError("请选择场景支持的已有策略代码")
    elif "policy" in data or type(data.get("programming", False)) is not bool:
        raise ValueError("模型决策不能指定已有策略代码")
    else:
        validate_rounds(data.get("rounds", 12))


def image_measurement(data):
    """No worker, joint state, depth, external model or camera calibration required."""
    import base64
    from io import BytesIO

    import numpy as np
    from PIL import Image, ImageOps

    from . import visual

    if data.get("mode") == "print":
        buf = BytesIO()
        Image.fromarray(visual.marker_image(data.get("marker_id", 0))).save(
            buf, format="PNG"
        )
        return {"png": base64.b64encode(buf.getvalue()).decode()}

    def image(key):
        try:
            with Image.open(
                BytesIO(base64.b64decode(data.get(key, ""), validate=True)),
                formats=("PNG", "JPEG", "WEBP"),
            ) as pic:
                if pic.width * pic.height > 12_000_000:
                    raise ValueError("单帧最多 1200 万像素")
                return np.asarray(ImageOps.exif_transpose(pic).convert("RGB"))
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("请上传有效的 PNG、JPEG 或 WebP 画面") from exc

    # Detect duplicate evidence even if the same pixels were re-encoded.
    after = image("after")
    result = visual.measure(
        image("before"),
        after,
        data.get("mode"),
        data.get("roi"),
        data.get("marker_id"),
    )
    result["after_id"] = sha256(after).hexdigest()
    return result


def fit_record(data):
    """Accept measurements only. Imported reports can never authorize motion."""
    from wmllm.calibration import fit

    if set(data) != {"axes", "channels", "samples", "holdouts", "tolerances"}:
        raise ValueError(
            "请导入含 axes、channels、samples、holdouts、tolerances 的测量记录"
        )
    if not all(
        isinstance(data[k], dict) for k in ("axes", "channels", "tolerances")
    ) or not all(isinstance(data[k], list) for k in ("samples", "holdouts")):
        raise ValueError("请核对轴、输出通道、误差限以及样本列表格式")
    axes, groups = len(data["axes"]), len(data["tolerances"])
    n = len(data["channels"])
    checks = len(data["holdouts"])
    if (
        not data["samples"]
        or (axes + checks) * (n + groups) > 100000
        or checks * axes > 1000000
    ):
        raise ValueError("需要单轴样本，较大的记录请直接调用 wmllm.calibration.fit")
    return fit(**data)


def evaluation_selection(data, catalog, evaluations):
    from wmllm.eval.catalog import CatalogError, fields, require, string
    from wmllm.eval.runner import API_EFFORTS
    from wmllm.workflow.native.episode import api_model

    request = data["evaluation"]
    if (
        not isinstance(request, dict)
        or not {"item_id", "purpose", "revision"} <= request.keys()
    ):
        raise CatalogError(
            "EVALUATION_UNAVAILABLE", "需要题目、评测用途和目录版本", 422
        )
    fields(request, ("item_id", "purpose", "revision"))
    require(request["purpose"] in ("official", "trial"), "未知运行用途")
    model = data.get("model")
    custom = model == "api"
    fields(
        data,
        ("evaluation", "model", "endpoint", "name")
        if custom
        else ("evaluation", "model"),
        ("effort",),
    )
    require(
        isinstance(model, str)
        and model in catalog["models"]
        and model not in ("script", "program"),
        "请选择有效的视觉模型",
    )
    if custom:
        api_model(data["endpoint"], data["name"])
    levels = catalog["efforts"].get(model)
    if levels:
        data.setdefault("effort", levels["default"])
    if "effort" in data:
        choices = API_EFFORTS if custom else levels["choices"] if levels else ()
        require(data["effort"] in choices, "推理强度不支持")
    plan = evaluations.resolve(
        request["item_id"],
        purpose=request["purpose"],
        expected_revision=string(request["revision"], "revision"),
    )
    require(plan.spec["scene"] in catalog["scenes"], "评测场景不可用")
    return dict(
        data,
        evaluation={**request, **plan.to_dict()},
        purpose=plan.purpose,
        scene=plan.spec["scene"],
        instruction=plan.instruction,
        seed=plan.seed,
        views=list(plan.views),
        rounds=plan.rounds,
        execution="serial",
    )


def create_server(
    port,
    catalog,
    session,
    preview,
    refresh,
    calibrations=None,
    handoff=None,
    production=None,
    *,
    eval_catalog=None,
    tasks=None,
    benchmarks=None,
):
    from wmllm.eval import catalog_views
    from wmllm.eval.catalog import CatalogError, EvalCatalog, fields, string

    logins = {}
    version, page = revision(), load_page()
    evaluations = eval_catalog or EvalCatalog(actor="console")
    benchmarks = benchmark_api.BenchmarkAPI(benchmarks)
    jobs = {}

    def verify(job_id, plan):
        from wmllm.eval.verification import verify_item

        def progress(stage):
            with session.lock:
                jobs[job_id]["stage"] = stage

        try:
            report = verify_item(
                plan,
                catalog=evaluations,
                emit=progress,
                native_root=getattr(production, "root", None),
            )
            outcome = {
                "status": "passed" if report["passed"] else "failed",
                "passed": report["passed"],
                "message": report.get("error", "验题通过"),
            }
        except Exception as exc:  # noqa: BLE001 - finish the asynchronous job on worker failure
            outcome = {"status": "failed", "passed": False, "message": str(exc)}
        with session.lock:
            jobs[job_id].update(outcome)

    if handoff is not None:
        catalog["console_id"] = os.urandom(12).hex()
        catalog["launcher"] = True

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, value, status=200, *, nero_zip=False):
            html = isinstance(value, bytes)
            data = value if html else json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            if nero_zip:
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", 'attachment; filename="nero.zip"')
            else:
                self.send_header(
                    "Content-Type",
                    ("text/html" if html else "application/json") + "; charset=utf-8",
                )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def allowed(self):
            host = self.headers.get("Host", "")
            return (
                host.split(":")[0] in ("127.0.0.1", "localhost")
                and self.headers.get("Origin", "http://" + host) == "http://" + host
            )

        def catalog_request(self, path, data=None):
            try:
                if self.server.restarting:
                    raise CatalogError("RESTARTING", "操作台正在升级，请稍后重试", 503)
                registry = tasks if tasks is not None else catalog.get("scenes", {})
                info = catalog.get("scene_info")
                if path == "/catalog/verify":
                    fields(data, ("item_id", "revision"))
                    plan = evaluations.resolve(
                        data["item_id"],
                        purpose="verify",
                        expected_revision=string(data["revision"], "revision"),
                    )
                    with session.lock:
                        if self.server.restarting or any(
                            j["status"] == "running" for j in jobs.values()
                        ):
                            raise CatalogError("BUSY", "操作台正在升级或验题中", 409)
                        if len(jobs) >= 100:
                            jobs.pop(next(iter(jobs)))
                        key = uuid.uuid4().hex
                        result = {
                            "job": key,
                            "item_id": plan.item_id,
                            "status": "running",
                            "stage": "reset",
                        }
                        jobs[key] = result.copy()
                        threading.Thread(
                            target=verify, args=(key, plan), daemon=True
                        ).start()
                elif path == "/catalog/verification":
                    with session.lock:
                        key = data.get("job", [""])[0]
                        if key not in jobs:
                            raise CatalogError("JOB_NOT_FOUND", "找不到验题任务", 404)
                        result = jobs[key].copy()
                elif path == "/catalog/coverage":
                    result = catalog_views.coverage(getattr(production, "root", None))
                elif path == "/catalog":
                    result = catalog_views.snapshot(
                        evaluations, registry, scene_info=info
                    )
                else:
                    options = {
                        "expected_revision": string(
                            data.pop("revision", None), "revision"
                        ),
                        "reason": data.pop("reason", ""),
                        "dry_run": data.pop("dry_run", False),
                    }
                    if path == "/catalog/add":
                        result = catalog_views.add(
                            evaluations, data, registry, scene_info=info, **options
                        )
                    else:
                        fields(data, ("item_id", "from", "to"))
                        result = evaluations.move(
                            data["item_id"],
                            source=data["from"],
                            target=data["to"],
                            **options,
                        )
                return self.reply(result)
            except CatalogError as exc:
                return self.reply(exc.response(), exc.status)
            except (OSError, ImportError) as exc:
                return self.reply(
                    {"error": str(exc), "code": "CATALOG_UNAVAILABLE"}, 503
                )

        def do_GET(self):
            if not self.allowed():
                return self.reply({}, 403)
            url = urlsplit(self.path)
            params = parse_qs(url.query)
            if url.path == "/":
                return self.reply(page)
            if url.path in benchmark_api.READ:
                return self.reply(*benchmarks.handle(
                    url.path, parse_qs(url.query, keep_blank_values=True),
                    server=self.server, lock=session.lock
                ))
            if catalog.get("benchmark_only") and url.path != "/config":
                return self.reply({}, 404)
            if url.path == "/catalog/verification":
                return self.catalog_request(url.path, params)
            if url.path in ("/catalog", "/catalog/coverage"):
                return self.catalog_request(url.path)
            if url.path == "/production" and production:
                if "timeline" in params:
                    try:
                        args = {k: values[0] for k, values in params.items() if k != "timeline"}
                        return self.reply(production.timeline(params["timeline"][0], **args))
                    except (KeyError, IndexError, OSError, ValueError, TypeError, RuntimeError):
                        return self.reply({"error": "无法读取轨迹，请检查批次、分支和图片。"}, 400)
                if "real2sim" in params:
                    from . import recordings

                    try:
                        if "result" in params:
                            if "pour_case" in params:
                                return self.reply(recordings.pour_frames(production.root, params["result"][0], params["pour_case"][0]))
                            if params.get("download") == ["nero"]:
                                return self.reply(
                                    recordings.nero_archive(production.root, params["result"][0]),
                                    nero_zip=True,
                                )
                            return self.reply(
                                recordings.result(production.root, params["result"][0])
                            )
                        return self.reply(recordings.catalog(production.root))
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                        OSError,
                        RuntimeError,
                    ) as exc:
                        return self.reply(
                            {"error": f"请检查 Real2Sim 配置或记录。{exc}"}, 400
                        )
                if "coverage" in params or "comparison" in params:
                    try:
                        if "coverage" in params:
                            return self.reply(production.coverage())
                        return self.reply(
                            production.comparison(
                                params["comparison"][0],
                                int(params["turn"][0]),
                                params.get("view", [""])[0],
                            )
                        )
                    except (
                        KeyError,
                        IndexError,
                        OSError,
                        ValueError,
                        TypeError,
                    ) as exc:
                        return self.reply({"error": f"无法读取数据。{exc}"}, 400)
                if "cot" in params:
                    from .cot import published

                    try:
                        return self.reply(
                            published(
                                params.get("dataset", [None])[0],
                                params.get("episode", [None])[0],
                            )
                        )
                    except ValueError as exc:
                        return self.reply({"error": str(exc)}, 400)
                if "trajectories" in params:
                    from .production import trajectory_catalog

                    root, datasets = trajectory_catalog()
                    return self.reply({"root": str(root), "datasets": list(datasets)})
                if "failures" in params:
                    return self.reply(
                        [
                            {
                                k: r[k]
                                for k in (
                                    "id",
                                    "batch",
                                    "model",
                                    "question",
                                    "turn",
                                    "reason",
                                    "detail",
                                )
                            }
                            for r in production.failed_trials()
                        ]
                    )
                if "history" in params:
                    return self.reply(
                        [
                            {
                                "id": key,
                                "count": p["count"],
                                "evidence": p["evidence"],
                                "answered": bool(p["answers"]),
                                **({"compare": p["compare"]} if "compare" in p else {}),
                            }
                            for key, p in production.history().items()
                        ]
                    )
                return self.reply(production.read())
            if url.path == "/config":
                return self.reply(catalog)
            if url.path == "/calibration" and calibrations:
                try:
                    return self.reply(
                        calibrations.read(
                            params.get("scene", [""])[0],
                            params.get("job", [None])[0],
                            int(params["from"][0]) if "from" in params else None,
                        )
                    )
                except ValueError as exc:
                    return self.reply({"error": str(exc)}, 400)
            if url.path == "/events":
                try:
                    return self.reply(
                        session.read(int(params["id"][0]), int(params["from"][0]))
                    )
                except (ValueError, KeyError):
                    return self.reply({}, 400)
            if (
                url.path == "/preview"
                and params.get("scene", [""])[0] in catalog["scenes"]
            ):
                try:
                    scene = params["scene"][0]
                    if "item_id" in params:
                        from wmllm.workflow.native import stations

                        plan = evaluations.resolve(params["item_id"][0], purpose="verify",
                                                   expected_revision=params.get("revision", [""])[0])
                        if scene != plan.spec["scene"]:
                            raise CatalogError("INVALID_CONFIG", "预览场景不符")
                        return self.reply(stations.preview(plan.task, plan.views))
                    if calibrations:
                        return self.reply(
                            preview(scene, params.get("mode") != ["policy"])
                        )
                    return self.reply(preview(scene))
                except CatalogError as exc:
                    return self.reply(exc.response(), exc.status)
                except Exception:  # noqa: BLE001 - report native simulation errors to the browser
                    traceback.print_exc()
                    return self.reply({"error": "场景加载失败，请检查终端日志"}, 500)
            self.reply({}, 404)

        def do_POST(self):
            if (
                not self.allowed()
                or self.headers.get_content_type() != "application/json"
            ):
                return self.reply({}, 403)
            try:
                length = int(self.headers.get("Content-Length", 0))
                limit = {
                    "/measure": 32 << 20,
                    "/fit": 2 << 20,
                    "/production": 128 << 10,
                }.get(self.path, 8192)
                if not 0 < length <= limit:
                    raise ValueError("请求长度异常")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise TypeError("请求格式错误")
                if self.path in benchmark_api.WRITE:
                    return self.reply(*benchmarks.handle(
                        self.path, data, server=self.server, lock=session.lock
                    ))
                if self.path.startswith("/benchmark") or (
                    catalog.get("benchmark_only") and self.path != "/_sync"
                ):
                    return self.reply({}, 404)
                if self.path in ("/catalog/add", "/catalog/move", "/catalog/verify"):
                    return self.catalog_request(self.path, data)
                if (
                    self.path == "/production"
                    and production
                    and data.get("preview") is True
                ):
                    from wmllm.dataset.cot.posthoc import preview

                    if data.get("source") != "history":
                        raise ValueError("仅可预览历史批次")
                    return self.reply(preview(production.plan(data)["steps"][0]))
                if self.path == "/measure":
                    return self.reply(image_measurement(data))
                if self.path == "/fit":
                    return self.reply(fit_record(data))
                if self.path == "/refresh":
                    refresh()
                    return self.reply(catalog)
                self.control(data)
            except CatalogError as exc:
                return self.reply(exc.response(), exc.status)
            except (TypeError, ValueError) as exc:
                if self.path.startswith(("/catalog/", "/benchmark")) or self.path in (
                    "/run",
                    "/hint",
                    "/retry",
                    "/marks",
                    "/pause",
                    "/resume",
                ):
                    return self.reply(
                        {"error": str(exc), "code": "INVALID_REQUEST"}, 400
                    )
                self.reply({"error": str(exc)}, 400)

        def control(self, data):
            # No run, calibration or login can start between the check and restart.
            with session.lock:
                if self.path == "/_sync" and handoff is not None:
                    if self.headers.get("Origin") or data.get("workspace") != str(
                        PAGE.parent.resolve()
                    ):
                        return self.reply({"error": "端口由另一份操作台使用"}, 409)
                    if self.server.restarting:
                        return self.reply({"state": "updating"})
                    action = data.get("action")
                    if action is not None and (
                        action not in ("start", "stop", "restart")
                        or data.get("console_id") != catalog["console_id"]
                    ):
                        return self.reply({"error": "服务已切换，请重试"}, 409)
                    if action in (None, "start") and version == revision():
                        return self.reply({"state": "ready"})
                    if (
                        (calibrations and calibrations.job.get("running"))
                        or (production and production.state["status"] == "running")
                        or any(job.poll() is None for job in logins.values())
                        or any(j["status"] == "running" for j in jobs.values())
                        or benchmarks.active()
                        or not session.save(handoff)
                    ):
                        return self.reply({"state": "busy"})
                    self.server.restarting = True
                    self.server.exit_for_launcher = action is not None
                    self.reply({"state": "stopping" if action else "updating"})
                    return self.server.shutdown()
                if self.server.restarting:
                    return self.reply({"error": "操作台正在升级，请稍后重试"}, 503)
                if self.path == "/production" and production:
                    if "real2sim" in data:
                        from . import recordings

                        try:
                            if data["real2sim"] == "open":
                                return self.reply(
                                    recordings.activate(production, data.get("result"))
                                )
                            if data["real2sim"] != "run":
                                raise ValueError("未知 Real2Sim 操作")
                            production.start(recordings.plan(data, production.root), replay=True)
                            return self.reply(production.read())
                        except (KeyError, OSError, RuntimeError) as exc:
                            raise ValueError(f"请检查 Real2Sim 数据。{exc}") from exc
                    if data.get("add") is True:
                        return self.reply(production.add(data))
                    plan = production.plan(data)
                    if data.get("start") is True:
                        production.start(plan)
                        return self.reply(production.read())
                    return self.reply(plan)
                if self.path == "/calibrate" and calibrations:
                    calibrations.control(
                        data.get("scene"), stop=data.get("stop") is True
                    )
                    return self.reply({"ok": True})
                if self.path == "/login":
                    name = data.get("provider")
                    if (
                        name not in ("codex", "agy")
                        or catalog["accounts"][name] != "未登录"
                    ):
                        raise ValueError("请先检查客户端状态")
                    if name not in logins or logins[name].poll() is not None:
                        logins[name] = subprocess.Popen(
                            [name, "login"], stdin=subprocess.DEVNULL
                        )
                    return self.reply({"ok": True})
                if self.path == "/run" and "evaluation" in data:
                    data = evaluation_selection(data, catalog, evaluations)
                elif self.path == "/run":
                    from wmllm.workflow.native.episode import api_model

                    configure_mode(data, catalog)
                    custom = data.get("model") == "api"
                    fields = {"model", "scene", "instruction"}
                    if custom:
                        fields.update(("endpoint", "name"))
                    if (
                        set(data)
                        - {
                            *TIMING_FIELDS,
                            "effort",
                            "marks",
                            "programming",
                            "rounds",
                            "policy",
                            "calibration",
                            "views",
                        }
                        != fields
                        or data["scene"] not in catalog["scenes"]
                        or data["model"] not in catalog["models"]
                    ):
                        raise ValueError("请选择有效的模型和场景")
                    if "views" in data:
                        views = data["views"]
                        if (
                            not isinstance(views, list)
                            or not views
                            or not all(isinstance(k, str) and k for k in views)
                            or len(set(views)) != len(views)
                            or data["model"] == "script"
                        ):
                            raise ValueError("请选择有效视角")
                    if "calibration" in data:
                        if not calibrations:
                            raise ValueError("当前操作台没有标定记录")
                        calibrations.resolve(data["scene"], data["calibration"])
                    if custom:
                        api_model(data["endpoint"], data["name"])
                    levels = catalog["efforts"].get(data["model"])
                    if levels:
                        data.setdefault("effort", levels["default"])
                    if "effort" in data and (
                        not levels or data["effort"] not in levels["choices"]
                    ):
                        raise ValueError("当前型号不支持该推理强度，请刷新模型")
                    goal = data["instruction"]
                    if not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 500:
                        raise ValueError("请输入 1 至 500 字的任务目标")
                    data["instruction"] = goal.strip()
                    if (
                        data["model"] == "script"
                        and goal.strip() != catalog["scenes"][data["scene"]]
                    ):
                        raise ValueError(
                            "已有策略代码只执行配套任务。要自定义目标，请选择原生操控或生成策略代码"
                        )
                session.control(self.path[1:], data)
                self.reply({"ok": True})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.restarting = False
    server.exit_for_launcher = False
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--benchmark-only", action="store_true", help="Start without PiPER or collection")
    parser.add_argument(
        "--tasks", type=Path, help="PiPER placement task manifest (JSONL)"
    )
    parser.add_argument(
        "--stride", type=int, default=25, help="Display interval in 20 ms units"
    )
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")

    if args.benchmark_only:
        from wmllm.eval.benchmarks.models import models

        config = {"benchmark_only": True, "models": list(models()), "views": {}, "scenes": {}}
        with create_server(
            args.port, config, Session(None), None, None, handoff=PAGE.with_suffix(".benchmark")
        ) as server:
            print(f"wmLLM · http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
        if server.restarting and not server.exit_for_launcher:
            os.execv(sys.executable, [sys.executable, "-m", __spec__.name, *sys.argv[1:]])
        return

    from wmllm.real2sim import inspatio_python, inspatio_runtime, mujoco_environment

    python = str(inspatio_python())
    if os.environ.get("WM_CONSOLE_PYTHON") != python:
        if not Path(python).is_file():
            parser.error(
                "先运行 uv run --no-project --python 3.12 scripts/env/setup_inspatio_env.py 或指定 WM_RUNTIME"
            )
        env = dict(
            mujoco_environment(python),
            WM_CONSOLE_PYTHON=python,
            LP_NUM_THREADS=os.getenv("LP_NUM_THREADS", "8"),
        )
        command = [python, "-m", __spec__.name, *sys.argv[1:]]
        if os.name == "nt":
            raise SystemExit(subprocess.call(command, env=env))
        os.execve(python, command, env)

    from wmllm.agent.backends.accounts import discover
    from wmllm.env.inspatio.worker import PiperWorker
    from wmllm.workflow.native import bank, calibration, cameras, stations
    from wmllm.workflow.native.episode import (
        VIEWS,
        api_model,
        capture,
        policies,
        run,
        scenes,
    )

    from .production import Production

    tasks, providers = scenes(args.tasks), {}
    if not tasks:
        parser.error("没有可选场景")
    root = inspatio_runtime() / "outputs/native"
    questions = bank.catalog(tasks) if not args.tasks else None
    catalog = {"views": VIEWS, "scenes": {k: t.instruction for k, t in tasks.items()}}
    production = None
    if questions:
        catalog["bank"] = questions
        production = Production(root, tasks, catalog)
    info = {k: stations.scene_info(t) for k, t in tasks.items()}
    for key, entry in info.items():
        if key.endswith("-hold") and key[:-5] in info:
            entry["name"] = info[key[:-5]].get("name", key) + " · 持物"
    catalog.update(
        scene_info=info,
        marking=True,
        calibration=True,
        camera_selection=True,
        visual=True,
        max_rounds=MAX_ROUNDS,
    )
    calibrations = CalibrationStore(
        {k: t for k, t in tasks.items() if info[k]["probe"]},
        inspatio_runtime() / "cache" / "calibration" / f"v{calibration.VERSION}",
        calibration.run,
    )
    catalog["policies"] = {k: policies(t) for k, t in tasks.items()}
    catalog["api"] = {
        "endpoint": os.getenv("WM_VL_URL", "http://127.0.0.1:8000/v1"),
        "name": os.getenv("WM_VL_MODELS", "Qwen4-35B-A3B").split(",")[0].strip(),
    }
    refreshing = threading.Lock()

    def refresh():
        if not refreshing.acquire(blocking=False):
            return
        try:
            clients = ("codex", "agy")
            with ThreadPoolExecutor(2) as pool:
                accounts = dict(zip(clients, pool.map(discover, clients)))
            active = {}
            for _, found in accounts.values():
                active.update(found)
            providers.update(active)
            names = {"codex": "Codex", "agy": "Gemini"}
            catalog.update(
                accounts={k: status for k, (status, _) in accounts.items()},
                efforts={
                    k: {"choices": p.efforts, "default": p.effort}
                    for k, p in active.items()
                    if p.efforts
                },
                models={
                    "script": "已有策略代码",
                    "api": "自定义 API",
                    **{k: f"{names[p.provider]} · {p.name}" for k, p in active.items()},
                },
            )
        finally:
            refreshing.release()

    preview_lock = threading.Lock()

    def preview(scene, native):
        # Deduplicate slow concurrent loads, including mode changes on a GPU scene.
        with preview_lock:
            return cached_preview(scene, native and info[scene]["probe"])

    @lru_cache(maxsize=24)
    def cached_preview(scene, native):
        if stations.uses_rpc(tasks[scene]):
            return stations.preview(tasks[scene])
        worker = PiperWorker(high_rate=native)
        try:
            worker.reset(tasks[scene])
            return capture(worker.obs, cameras.layout(worker.obs, tasks[scene]))
        finally:
            worker.close()

    from wmllm.eval.catalog import EvalCatalog
    from wmllm.eval.runner import API_EFFORTS, RunPlan, run_evaluation

    catalog["api"]["efforts"] = API_EFFORTS

    evaluations = EvalCatalog(actor="console")

    def execute(selection, emit, checkpoint):
        key = selection["model"]
        if key == "api":
            provider = api_model(selection["endpoint"], selection["name"])
        else:
            provider = None if key == "script" else providers[key]
        if "effort" in selection:
            provider = replace(provider, effort=selection["effort"])
        if "evaluation" in selection:
            plan = RunPlan.from_dict(selection["evaluation"])
            return run_evaluation(plan, provider, catalog=evaluations, emit=emit, checkpoint=checkpoint)
        run(
            tasks[selection["scene"]],
            selection["instruction"],
            provider,
            emit,
            checkpoint,
            args.stride,
            programming=selection.get("programming", False),
            policy=selection.get("policy"),
            rounds=selection.get("rounds", 12),
            revision=session.version,
            **{k: selection[k] for k in TIMING_FIELDS if k in selection},
            views=selection.get("views"),
            profile=calibrations.resolve(selection["scene"], selection["calibration"])
            if "calibration" in selection
            else None,
        )

    workspace = sha256(str(PAGE.parent.resolve()).encode()).hexdigest()[:16]
    handoff = inspatio_runtime() / "cache/console" / f"{workspace}-{args.port}.json"
    session = Session(execute)
    with create_server(
        args.port,
        catalog,
        session,
        preview,
        refresh,
        calibrations,
        handoff,
        production,
        eval_catalog=evaluations,
        tasks=tasks,
    ) as server:
        refresh()
        session.restore(handoff)
        print(f"wmLLM · http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
    if server.restarting and not server.exit_for_launcher:
        os.execv(sys.executable, [sys.executable, "-m", __spec__.name, *sys.argv[1:]])


if __name__ == "__main__":
    main()
