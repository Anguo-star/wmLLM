"""Shared catalog-to-native execution. Only the isolated backend runs physics."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from wmllm.api.types import TaskSpec
from wmllm.env.bimanual_code.judges import DRAWER_TERMINAL_V1

from .catalog import CatalogError, EvalCatalog, eval_output, require, validate_spec
from .catalog_views import CAMERAS, DRAWER

API_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")


@dataclass(frozen=True)
class RunPlan:
    item_id: str
    purpose: str
    state: str
    item_digest: str
    catalog_revision: str
    verification_fingerprint: str
    verification: str
    # Strings are immutable all the way down. Each consumer gets a fresh copy.
    spec_json: str
    task_json: str

    @property
    def spec(self):
        return json.loads(self.spec_json)

    @property
    def task(self):
        return TaskSpec.from_dict(json.loads(self.task_json))

    @property
    def views(self):
        return tuple(self.spec["observation"]["views"])

    @property
    def rounds(self):
        return self.spec["execution"]["max_rounds"]

    @property
    def seed(self):
        return self.task.seed

    @property
    def instruction(self):
        return self.task.instruction

    @property
    def judge_ref(self):
        return self.spec["judge"]["ref"]

    @classmethod
    def from_dict(cls, row):
        return cls(
            row["item_id"],
            row["purpose"],
            row["state"],
            row["item_digest"],
            row["catalog_revision"],
            row["verification_fingerprint"],
            row["verification"],
            json.dumps(row["spec"]),
            json.dumps(row["task"]),
        )

    def to_dict(self):
        row = asdict(self)
        row["spec"] = json.loads(row.pop("spec_json"))
        row["task"] = json.loads(row.pop("task_json"))
        return row


def build_run_plan(item, *, purpose, revision):
    require(purpose in ("trial", "verify", "official"), "未知评测用途")
    state = item["state"]
    if (
        state == "disabled"
        or (purpose == "official" and state != "released")
        or (purpose == "trial" and state != "verifying")
    ):
        raise CatalogError("STATE_CONFLICT", "当前目录状态不允许本次运行", 409)
    if purpose == "official":
        EvalCatalog._check_release(item)
    spec = item["spec"]
    validate_spec(spec)
    require(
        spec["scene"] == DRAWER
        and spec["judge"]["ref"] == DRAWER_TERMINAL_V1.ref
        and spec["verification"]["checks"] == "hold_and_pull@v1"
        and spec["start"]["type"] == "reset",
        "此题的场景、判据、验题包或起点尚未支持受控执行",
    )
    cameras = set(CAMERAS["trossen"])
    views = set(spec["observation"]["views"])
    require(
        views <= cameras
        and len(cameras - views) == int(spec["condition"] == "missing_view"),
        "相机组合与评测条件不符",
    )
    # Do not inherit mutable debug overrides, cached images or reference actions.
    seed = spec["start"]["seed"]
    task = TaskSpec(
        "hold_and_pull",
        spec["instruction"],
        "bimanual_code",
        seed=seed,
        init_kwargs={
            "scenario_name": "hold_and_pull",
            "seed": seed,
            "judge_ref": spec["judge"]["ref"],
            "render_init": True,
            "render_steps": True,
            "render_width": 480,
            "render_height": 270,
        },
    )
    return RunPlan(
        item["id"],
        purpose,
        state,
        item["item_digest"],
        revision,
        item["verification_fingerprint"],
        item["verification"],
        json.dumps(spec),
        json.dumps(task.to_dict()),
    )


def resolve_model(name, *, effort=None, endpoint=None):
    from wmllm.agent.backends.accounts import discover
    from wmllm.workflow.native import episode

    require(name not in ("script", "program"), "受控评测仅支持视觉模型")
    if endpoint:
        model = episode.api_model(endpoint, name)
    else:
        model = episode.models().get(name)
        if model is None:
            vendor, _, short = name.partition(":")
            vendor = (
                vendor if short else ("agy" if name.startswith("gemini-") else "codex")
            )
            require(vendor in ("codex", "agy"), "未知模型服务")
            model = discover(vendor)[1].get(f"{vendor}:{short or name}")
        require(model is not None, "模型不可用，请检查型号与登录状态")
    if effort is not None:
        require(
            effort in getattr(model, "efforts", API_EFFORTS), "当前型号不支持该推理强度"
        )
        model = replace(model, effort=effort)
    return model


def write_json(path, value):
    tmp = path.with_name(f".{uuid4().hex}.tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def _withdrawn(plan, catalog):
    try:
        item = catalog.show(plan.item_id)
    except CatalogError:
        return True
    return (
        item["state"] != plan.state
        or item["item_digest"] != plan.item_digest
        or item["verification_fingerprint"] != plan.verification_fingerprint
        or (plan.purpose == "official" and item["verification"] != "passed")
    )


def run_evaluation(
    plan,
    model=None,
    *,
    catalog,
    emit=None,
    checkpoint=lambda: None,
    actions=None,
    audit_observation=None,
    runs_root=None,
):
    """Use the frozen plan even if the catalog changes during a batch."""
    from wmllm.workflow.native import episode

    if plan.purpose == "official":
        require(
            plan.state == "released" and plan.verification == "passed",
            "正式运行要求已发布且验题有效",
        )
    if plan.purpose == "verify":
        require(
            model is None and actions and len(actions) <= plan.rounds,
            "验题动作或预算无效",
        )
    else:
        require(
            plan.purpose in ("official", "trial")
            and model is not None
            and actions is None
            and audit_observation is None,
            "模型运行禁止回放或读取裁判状态",
        )
    run_id = uuid4().hex
    folder = (
        Path(runs_root or os.getenv("WM_EVAL_RUNS") or eval_output() / "runs") / run_id
    )
    folder.mkdir(parents=True)
    identity = {
        "run_id": run_id,
        "item_id": plan.item_id,
        "purpose": plan.purpose,
        "revision": plan.catalog_revision,
        "item_digest": plan.item_digest,
    }
    provider = {
        key: getattr(model, key)
        for key in ("name", "provider", "effort", "url")
        if hasattr(model, key)
    }
    write_json(
        folder / "manifest.json", {**plan.to_dict(), **identity, "model": provider}
    )
    result = dict(identity, task_success=False, official_eligible=False)
    judge = {"evaluated": False}
    with (folder / "events.jsonl").open("w", encoding="utf-8") as events:

        def publish(kind, **data):
            events.write(
                json.dumps(dict(kind=kind, **data), ensure_ascii=False, allow_nan=False)
                + "\n"
            )
            if emit:
                emit(kind, **data)
            # Deliberately ignore hint/history/revision return values from UI sinks.

        try:
            judge = episode.run(
                plan.task,
                plan.instruction,
                model,
                publish,
                checkpoint,
                1,
                views=plan.views,
                rounds=plan.rounds,
                controlled=plan,
                actions=actions,
                audit_observation=audit_observation,
            )
            withdrawn = _withdrawn(plan, catalog)
            result.update(
                judge,
                withdrawn_during_run=withdrawn,
                official_eligible=plan.purpose == "official" and not withdrawn,
            )
            metrics = judge["metrics"]
            reason = (
                f"最小开度 {round(metrics['min_open_mm'], 2) + 0.0:.2f} mm，"
                f"最大偏移 {metrics['max_slip_mm']:.2f} mm，"
                f"{metrics['window_s']} 秒内采样 {metrics['samples']} 次。"
            )
            if not judge["explicit_stop"]:
                reason += "未在轮数内主动 stop。"
                if judge["physical_goal_met_at_timeout"]:
                    reason += "超时时物理条件已满足。"
            elif judge.get("failure_reason") == "cabinet_slip":
                reason += "柜体偏移超限。"
            elif judge.get("failure_reason") == "insufficient_opening":
                reason += "抽屉开度不足。"
            if withdrawn:
                reason += "题目状态或版本已改变，本局不计入正式统计。"
            publish(
                "result",
                label="成功" if judge["task_success"] else "失败",
                reason=reason,
                source=plan.judge_ref,
                **result,
            )
            return result
        except Exception as exc:
            result.update(
                task_success=False,
                official_eligible=False,
                error=type(exc).__name__,
                withdrawn_during_run=_withdrawn(plan, catalog),
            )
            raise
        finally:
            write_json(folder / "judge.json", judge)
            write_json(folder / "result.json", result)
