"""Translate limited console choices to the same recipes used by the CLI."""

import json
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4


def _model(options, catalog):
    """Validate one stage independently. Never resolve a disabled model."""
    if not isinstance(options, dict):
        raise TypeError("请检查模型设置")
    key = options.get("model")
    if key == "api":
        from .episode import api_model

        provider = api_model(options.get("endpoint"), options.get("name"))
        return {
            "model": provider.name,
            "endpoint": provider.url.removesuffix("/chat/completions"),
        }
    if not isinstance(key, str) or key == "script" or key not in catalog["models"]:
        raise ValueError("请选择模型或配置 API")
    result = {"model": key}
    effort = options.get("effort")
    if effort:
        if effort not in catalog["efforts"].get(key, {}).get("choices", []):
            raise ValueError("当前模型不支持该推理强度")
        result["effort"] = effort
    return result


def recipe(data, catalog):
    question = next(
        (q for q in catalog["bank"]["items"] if q["id"] == data.get("question")), None
    )
    if not question:
        raise ValueError("题目不存在，请重新选题")
    fork = data.get("source") == "simulate"
    if not fork and data.get("source") != "collect":
        raise ValueError("请选择采集方式")
    predict, post = data.get("predict") is True, data.get("posthoc") is True
    if predict and not fork:
        raise ValueError("事前盲预测需要未执行的候选动作")
    choices = data.get("models", {})
    if not isinstance(choices, dict) or choices.keys() - {
        "collect",
        "predict",
        "posthoc",
    }:
        raise ValueError("请检查各环节的模型设置")
    if fork:
        scenario = catalog["forks"].get(question["id"])
        if not scenario:
            raise ValueError("该题没有配套的反事实生成器")
        first = {
            "id": "source",
            "op": "simulate",
            "scenarios": [scenario["name"]],
            "episodes_per_scenario": 1,
            "seed_offset": question["seed"],
            "workers": 1,
            "render_width": scenario["width"],
            "render_height": scenario["height"],
        }
        evidence = {"sim": ["@source/world_state_records.jsonl"]}
    else:
        rounds = data.get("rounds")
        if type(rounds) is not int or not 1 <= rounds <= 999:
            raise ValueError("请填写 1 至 999 轮")
        first = dict(
            id="source",
            op="collect",
            question=[question["id"]],
            rounds=rounds,
            actor=data.get("actor"),
            **_model(choices.get("collect", data), catalog),
        )
        if catalog.get("bank_config"):
            first["bank_config"] = catalog["bank_config"]
        if first["actor"] not in {"student", "teacher"}:
            raise ValueError("请选择采集角色")
        evidence = {"online": ["@source/online.jsonl"]}
    steps = [first, dict(id="questions", op="prepare", **evidence)]
    answers = {}
    for enabled, name, field, file in (
        (predict, "predict", "answers", "answers"),
        (post, "posthoc", "posthoc", "posthoc_drafts"),
    ):
        if enabled:
            steps.append(
                dict(
                    id=name,
                    op="annotate",
                    questions=f"@questions/{name}.jsonl",
                    **_model(choices.get(name, data), catalog),
                )
            )
            answers[field] = f"@{name}/{file}.jsonl"
    if answers:
        steps.append(dict(id="review", op="prepare", **evidence, **answers))
    return {"steps": steps}


class Production:
    """One local batch at a time. Browser requests never supply paths or commands."""

    def __init__(self, root, tasks, catalog):
        self.root, self.tasks, self.catalog = root, tasks, catalog
        self.state = {"status": "idle"}
        self._forks()

    def _forks(self):
        forks = {}
        for item in self.catalog["bank"]["items"]:
            spec = self.tasks[item["scene"]]
            opts = spec.init_kwargs
            if (
                spec.env_name == "bimanual_code"
                and item["task"] == opts.get("scenario_name")
                and item["instruction"] == spec.instruction
            ):
                forks[item["id"]] = {
                    "name": item["task"],
                    "width": opts["render_width"],
                    "height": opts["render_height"],
                }
        self.catalog["forks"] = forks

    def add(self, data):
        """Create a new, reusable bank file. The bundled bank is immutable."""
        from . import bank, stations
        from .episode import policies

        scene = data.get("scene")
        if not isinstance(scene, str) or scene not in self.tasks:
            raise ValueError("请先选已有场景")
        if self.state["status"] == "running":
            raise ValueError("请等本批结束后再扩展题库")
        path = self.root / "banks" / f"{uuid4().hex}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        current = self.catalog
        questions = bank.add(
            self.tasks,
            path,
            scene=scene,
            seed=data.get("seed"),
            instruction=data.get("instruction"),
            task=data.get("task"),
            config=current.get("bank_config"),
        )
        for key in self.tasks.keys() - current["scenes"].keys():
            spec = self.tasks[key]
            current["scenes"][key] = spec.instruction
            current["scene_info"][key] = stations.scene_info(spec)
            current["policies"][key] = policies(spec)
        current.update(bank=questions, bank_config=str(path))
        self._forks()
        return current

    def start(self, plan):
        if self.state["status"] == "running":
            raise ValueError("已有一批正在运行，完成后再开始")
        path = self.root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
        self.state = {"status": "running", "path": str(path)}
        threading.Thread(target=self._work, args=(plan, path), daemon=True).start()

    def _work(self, plan, path):
        try:
            from tools.data.native_pipeline import run

            result = run(plan, path, allow_models=True)
            self.state = {**result, "path": str(path)}
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - report failures at the job boundary
            self.state = {
                "status": "failed",
                "path": str(path),
                "reason": str(exc)[:420],
            }

    def read(self):
        state = self.state
        if state["status"] != "running":
            return state
        try:
            report = json.loads((Path(state["path"]) / "run.json").read_bytes())
            return {**state, "steps": report["steps"]}
        except (OSError, ValueError, KeyError):
            return state
