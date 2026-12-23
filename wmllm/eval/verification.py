"""Offline, reference-only validation of versioned native drawer checks."""

import base64
import hashlib
import json
import math
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from wmllm.env.bimanual_code.judges import DRAWER_TERMINAL_V1, DrawerJudgeState
from wmllm.real2sim import inspatio_runtime

from . import catalog as registry
from .catalog import EvalCatalog, require, verification_fingerprint
from .catalog_views import installed_tasks
from .runner import RunPlan, run_evaluation, write_json


def _layout_audit(plan, state, native):
    from wmllm.dataset.cot.review import layout
    from wmllm.env import create_env

    name = "hold_and_pull"
    current = layout(name, state["world_state"])
    seeds = {
        task.seed
        for task in installed_tasks().values()
        if task.env_name == "bimanual_code"
        and task.init_kwargs.get("scenario_name") == name
    }
    known = {}
    for path in native.glob("*/*/summary.json"):
        if path.is_symlink() or not path.is_file():
            continue
        data = json.loads(path.read_bytes())
        if isinstance(data, dict) and data.get("scenario") == name:
            for row in data["episodes"]:
                known[row["seed"]] = row["layout_id"]
    for path in native.glob("*/*/online.jsonl"):
        if path.is_symlink():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                for key in ("layout_id", "source_layout_id"):
                    value = row.get(key)
                    require(value != current, "与已有采集布局重复")
                    if isinstance(value, str) and value.startswith(
                        "bimanual_code/hold_and_pull-"
                    ):
                        seeds.add(int(value.rsplit("-", 1)[1]))
    with closing(create_env("bimanual_code")) as env:
        for seed in sorted(seeds):
            task = plan.task
            env.reset(
                replace(
                    task,
                    seed=seed,
                    init_kwargs=dict(
                        task.init_kwargs,
                        seed=seed,
                        render_init=False,
                        render_steps=False,
                    ),
                )
            )
            known[seed] = layout(name, env.privileged_state()["world_state"])
    require(
        seeds and plan.seed not in known and current not in known.values(),
        "与调试或采集布局重复，或无法核对调试场景",
    )
    return {"layout_id": current, "compared": known}


def _cases(plan):
    from wmllm.workflow.native.motion import validate

    limit = plan.spec["execution"]["max_waypoints_per_round"]
    for name in ("positive", "empty", "insufficient", "slip", "replay"):
        source = "positive" if name == "replay" else name
        path = registry.CHECKS / (source + ".json")
        require(path.is_file() and not path.is_symlink(), "验题包文件无效")
        rows = json.loads(path.read_bytes())
        if name == "empty":
            require(rows == [], "空动作负例无效")
        else:
            validate(rows, ("left", "right"), 44)
        actions = [json.dumps(rows[i : i + limit]) for i in range(0, len(rows), limit)]
        yield name, [*actions, "stop"], len(rows)


def _boundary_checks():
    # Exercise the same reducer without depending on a particular solver trajectory.
    class Window:
        def __init__(self, opening, slip):
            self.opening, self.slip = opening, slip

        def advance_terminal_window(self, duration, sample):
            sample(0, 0.07, (0, 0))
            sample(duration / 2, self.opening, (self.slip, 0))
            sample(duration, 0.07, (0, 0))

    for opening, slip, expected in (
        (0.07, 0.02999, True),
        (0.06999, 0, False),
        (0.07, 0.03, False),
    ):
        state = DrawerJudgeState((0, 0))
        result = state.finalize(Window(opening, slip))
        require(result["task_success"] is expected, "边界或窗口判分错误")
        if not expected:
            require(result["metrics"]["first_failure_t_s"] == 0.25, "漏检中途回弹")


FORBIDDEN = (
    "world_state",
    "reference_steps",
    "origin_xy_m",
    "drawer_open",
    "qpos",
    "cabinet_slip",
    "judge_ref",
    "task_success",
    "privileged",
    "counterfactual",
)


class ObservationAudit:
    def __init__(self, plan):
        self.plan = plan
        self.reset = {}
        self.turns = 0

    def __call__(self, kind, value):
        if kind == "reset":
            self.reset = value
            return
        blocks = value[0]["content"]
        text = "".join(b["text"] for b in blocks if b["type"] == "text")
        images = [b for b in blocks if b["type"] == "image_url"]
        # All check sequences execute on every turn before the final stop.
        expected = len(self.plan.views) * (2 if self.turns else 1)
        require(
            len(images) == expected and not any(key in text for key in FORBIDDEN),
            "模型输入包含特权信息或视角不符",
        )
        self.turns += 1


def _inspect(name, result, count, frames, feedback, plan):
    require(
        result["explicit_stop"]
        and sum(f["ticks"] for f in feedback) == count
        and not any(f["error"] for f in feedback),
        f"{name} 动作未完整执行",
    )
    require(
        frames
        and all(set(f["images"]) == set(plan.views) == set(f["views"]) for f in frames),
        "相机集合不符",
    )
    for row in frames + feedback:
        text = json.dumps({k: v for k, v in row.items() if k != "images"})
        require(not any(key in text for key in FORBIDDEN), "观测或执行回执含裁判信息")
    metrics = result["metrics"]
    rule = DRAWER_TERMINAL_V1
    require(
        metrics["samples"] == 251 and metrics["window_s"] == rule.stable_seconds,
        "稳态窗口不完整",
    )
    success = name in ("positive", "replay")
    require(result["task_success"] is success, f"{name} 终局与预期不符")
    if name == "slip":
        require(
            result["failure_reason"] == "cabinet_slip"
            and metrics["min_open_mm"] >= 1000 * rule.min_open_m
            and metrics["max_slip_mm"] >= 1000 * rule.max_slip_m,
            "偏移负例未隔离偏移约束",
        )
    if name in ("empty", "insufficient"):
        require(
            result["failure_reason"] == "insufficient_opening"
            and metrics["max_slip_mm"] < 1000 * rule.max_slip_m,
            "开度负例失败原因错误",
        )
        if name == "insufficient":
            require(metrics["min_open_mm"] > 0, "不足开度负例未拉开抽屉")


def verify_item(item, *, catalog=None, emit=None, native_root=None, runs_root=None):
    """Publish a report only after every case finishes against the frozen fingerprint."""
    catalog = catalog or EvalCatalog()
    plan = (
        item
        if isinstance(item, RunPlan)
        else catalog.resolve(
            item["id"] if isinstance(item, dict) else item, purpose="verify"
        )
    )
    require(plan.purpose == "verify", "需要验题计划")
    folder = catalog.verification_root / plan.item_id / plan.verification_fingerprint
    require(
        not folder.is_symlink() and not folder.parent.is_symlink(),
        "验题目录不可为符号链接",
    )
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "item_id": plan.item_id,
        "item_digest": plan.item_digest,
        "seed": plan.seed,
        "verification_fingerprint": plan.verification_fingerprint,
        "revision": plan.catalog_revision,
        "passed": False,
        "cases": {},
        "checks": [],
    }
    evidence = folder / f"resets-{uuid4().hex}.jsonl"
    native = Path(native_root or inspatio_runtime() / "outputs/native")
    resets = []
    try:
        _boundary_checks()
        cases = list(_cases(plan))
        report["checks"].extend(["configuration", "boundaries", "transient"])
        for name, actions, count in cases:
            if emit:
                emit(name)
            frames, feedback = [], []

            def observe(kind, frames=frames, feedback=feedback, **data):
                if kind == "frame":
                    frames.append(data)
                elif kind == "feedback":
                    feedback.append(data)

            audit = ObservationAudit(plan)
            result = run_evaluation(
                plan,
                catalog=catalog,
                emit=observe,
                actions=actions,
                audit_observation=audit,
                runs_root=runs_root,
            )
            raw = audit.reset
            require(audit.turns == len(actions), "模型观测核验不完整")
            report["cases"][name] = result
            first = {
                view: hashlib.sha256(base64.b64decode(data, validate=True)).hexdigest()
                for view, data in frames[0]["images"].items()
            }
            reset = {
                key: raw[key] for key in ("qpos", "qvel", "ctrl", "time", "origin_xy_m")
            }
            require(
                all(
                    math.isfinite(v) for k in ("qpos", "qvel", "ctrl") for v in reset[k]
                ),
                "复位物理状态无效",
            )
            resets.append(dict(reset, frames=first))
            with evidence.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(dict(resets[-1], case=name), allow_nan=False) + "\n"
                )
            require(resets[0] == resets[-1], "重复复位的原始状态或首帧不一致")
            _inspect(name, result, count, frames, feedback, plan)
            if name == "positive":
                report["layout"] = _layout_audit(plan, raw, native)
                baseline = (frames, feedback, result["metrics"], result["time_s"])
            if name == "replay":
                require(
                    baseline == (frames, feedback, result["metrics"], result["time_s"]),
                    "重放画面、回执或物理结果不一致",
                )
            report["checks"].append(name)
        require(
            verification_fingerprint(plan.spec) == plan.verification_fingerprint
            and catalog.show(plan.item_id)["verification_fingerprint"]
            == plan.verification_fingerprint,
            "验题期间配置或实现已变化，请重新验题",
        )
        report["checks"].extend(
            ["layout", "resets", "observations", "idempotence", "terminal_window"]
        )
        report["passed"] = True
    except Exception as exc:  # noqa: BLE001 - failed checks must revoke earlier evidence
        report["error"] = f"{type(exc).__name__}: {exc}"
    if evidence.exists():
        evidence.replace(folder / "resets.jsonl")
    write_json(folder / "report.json", report)
    return report
