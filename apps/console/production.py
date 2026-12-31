"""Translate limited console choices to the same recipes used by the CLI."""

import base64
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from wmllm.dataset.cot.correction import failures
from wmllm.dataset.cot.records import validate_handoff


def _model(options, catalog):
    """Validate one stage independently. Never resolve a disabled model."""
    if not isinstance(options, dict):
        raise TypeError("请检查模型设置")
    key = options.get("model")
    if key == "api":
        from wmllm.workflow.native.episode import api_model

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


def _posthoc(data, catalog, choices, questions):
    from wmllm.dataset.cot.posthoc import validate

    # A checked box in an older client meant all questions.
    selection = data.get("candidates", data.get("posthoc"))
    if selection is True:
        selection = "all"
    if selection not in ("flagged", "sample", "all"):
        raise ValueError("请选择事后标注范围")
    validate(questions, selection, data.get("percent"), data.get("seed"))
    step = {
        "id": "candidates",
        "op": "preview",
        "questions": questions,
        "selection": selection,
    }
    if "candidates" not in data:
        # Compatibility for explicitly requested legacy drafts only.
        step.update(
            id="posthoc", op="annotate", **_model(choices.get("posthoc", data), catalog)
        )
    if selection == "sample":
        step.update(percent=data["percent"], seed=data.get("seed", 0))
    return step


def trajectory_catalog():
    """The browser can select a registered recording, never an arbitrary path."""
    from wmllm.real2sim import inspatio_runtime

    root = Path(
        os.environ.get("WM_TRAJECTORIES") or inspatio_runtime() / "trajectories"
    ).resolve()
    names = {
        p.parent.name: p
        for p in sorted(root.glob("*/trajectory.jsonl"))
        if p.is_file() and p.resolve() == p
    }
    return root, names


def recipe(data, catalog, *, history=None):
    choices = data.get("models", {})
    if not isinstance(choices, dict) or choices.keys() - {
        "collect",
        "teacher",
        "predict",
        "posthoc",
    }:
        raise ValueError("请检查各环节的模型设置")
    correcting = data.get("source") == "correct"
    if correcting and (not history or data.get("actor") or data.get("question")):
        raise ValueError("请选择可复现的失败记录，原题由记录确定")
    handoff = data.get("actor") in ("correction", "handoff")
    if handoff and data.get("source") != "collect":
        raise ValueError("教师接手只用于在线采集")
    if not handoff and ("teacher" in choices or "handoff_after" in data):
        raise ValueError("每次操作只需选择一个模型")
    predict = data.get("predict") is True
    if "candidates" in data and data.get("posthoc"):
        raise ValueError("候选清单不能同时请求旧版草稿")
    post = data.get("candidates", data.get("posthoc", False))
    if data.get("source") in ("trajectory", "execute", "compare", "automatic"):
        from wmllm.dataset.cot.pipeline import action_options

        if (
            choices
            or predict
            or data.get("actor")
            or data.get("model")
            or data.get("posthoc")
        ):
            raise ValueError("动作记录无需模型。补标请使用候选清单")
        steps = []
        if data["source"] == "trajectory":
            path = trajectory_catalog()[1].get(data.get("dataset"))
            if not path:
                raise ValueError("请选择已有的轨迹目录")
            source = str(path)
        else:
            key = data.get("question")
            if not any(q["id"] == key for q in catalog["bank"]["items"]):
                raise ValueError("请选择配套的题目")
            op = data["source"]
            if op == "automatic" and key not in catalog["forks"]:
                raise ValueError("该题没有配套参考策略")
            step = {"id": "source", "op": op, **action_options(op, data)}
            if catalog.get("bank_config"):
                step["bank_config"] = catalog["bank_config"]
            steps.append(step)
            source = "@source/trajectory.jsonl"
        steps.append({"id": "questions", "op": "prepare", "trajectory": [source]})
        if "candidates" not in data:
            data = dict(data, candidates="flagged")
        if data["candidates"]:
            steps.append(_posthoc(data, catalog, choices, "@questions/posthoc.jsonl"))
        return {"steps": steps}
    if data.get("source") == "history":
        if not history or predict or not isinstance(post, str) or not post:
            raise ValueError("请选择已完成的题包和事后标注范围")
        if post == "flagged" and not history["evidence"]:
            raise ValueError("旧题包缺少筛选证据，请选择抽样或全量")
        step = _posthoc(data, catalog, choices, history["questions"])
        if (
            step["op"] == "annotate"
            and history["answers"]
            and data.get("repeat") is not True
        ):
            step["skip_answers"] = history["answers"]
        return {"steps": [step]}
    key = history["question"] if correcting else data.get("question")
    question = next((q for q in catalog["bank"]["items"] if q["id"] == key), None)
    if not question:
        raise ValueError("题目不存在，请重新选题")
    fork = data.get("source") == "simulate"
    if not fork and not correcting and data.get("source") != "collect":
        raise ValueError("请选择采集方式")
    if predict and not fork:
        raise ValueError("事前盲预测需要未执行的候选动作")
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
            **_model(choices.get("collect", data), catalog),
        )
        if catalog.get("bank_config"):
            first["bank_config"] = catalog["bank_config"]
        if correcting:
            first.update(
                correct_from=history["path"],
                parent_episode_id=history["episode"],
                failure_turn=history["turn"],
            )
        elif data.get("actor") in ("student", "teacher"):
            first["actor"] = data["actor"]  # Previously saved clients.
        elif "actor" in data and not handoff:
            raise ValueError("未知的采集方式")
        if handoff:
            first["actor"] = "student"
            teacher = _model(choices.get("teacher", {}), catalog)
            first["teacher"] = teacher.pop("model")
            first.update({f"teacher_{k}": v for k, v in teacher.items()})
            if data["actor"] == "correction":
                first["handoff_on_error"] = True
            if "handoff_after" in data:
                first["handoff_after"] = data["handoff_after"]
            validate_handoff(first)
        evidence = {"online": ["@source/online.jsonl"]}
    steps = [first, dict(id="questions", op="prepare", **evidence)]
    answers = {}
    if predict:
        steps.append(
            dict(
                id="predict",
                op="annotate",
                questions="@questions/predict.jsonl",
                **_model(choices.get("predict", data), catalog),
            )
        )
        answers["answers"] = "@predict/answers.jsonl"
    if post:
        steps.append(_posthoc(data, catalog, choices, "@questions/posthoc.jsonl"))
        if steps[-1]["op"] == "annotate":
            answers["posthoc"] = "@posthoc/posthoc_drafts.jsonl"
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
        from wmllm.workflow.native import bank, stations
        from wmllm.workflow.native.episode import policies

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

    def history(self):
        """Only completed question packs under the console root. No browser file paths."""
        root = self.root.resolve()
        packages, drafts = {}, {}
        for manifest in sorted(root.glob("*/run.json"), reverse=True):
            batch = manifest.parent
            if manifest.resolve() != manifest:
                continue
            try:
                steps = json.loads(manifest.read_bytes())["steps"]
                prepared = []
                comparison = None
                for step in steps:
                    folder = batch / step["id"]
                    if folder.parent != batch or folder.resolve() != folder:
                        continue
                    if (
                        step["op"] == "compare"
                        and step["status"] == "completed"
                        and step["id"] == "source"
                    ):
                        meta = folder / "summary.json"
                        if meta.is_file() and not meta.is_symlink():
                            result = json.loads(meta.read_bytes())
                            comparison = {
                                "batch": batch.name,
                                "change": result["change"],
                                "branches": result["branches"],
                            }
                    if step["op"] == "prepare" and step["status"] == "completed":
                        path = folder / "posthoc.jsonl"
                        count = step["counts"].get(path.name)
                        if not count or not path.is_file() or path.is_symlink():
                            continue
                        if (
                            step["id"] == "review"
                            and f"{batch.name}/questions" in packages
                        ):
                            continue
                        evidence = folder / "evidence.jsonl"
                        if evidence.is_symlink():
                            continue
                        prepared.append(str(path))
                        packages[f"{batch.name}/{folder.name}"] = {
                            "questions": str(path),
                            "count": count,
                            "evidence": evidence.is_file(),
                            "answers": [],
                        }
                        if comparison and step["id"] == "questions":
                            packages[f"{batch.name}/{folder.name}"]["compare"] = (
                                comparison
                            )
                    elif step["op"] == "annotate":
                        receipt = folder / "selection.json"
                        out = folder / "posthoc_drafts.jsonl"
                        if (
                            not out.is_file()
                            or out.is_symlink()
                            or receipt.is_symlink()
                        ):
                            continue
                        # Old runs did not record the question file. IDs are checked again at selection.
                        key = (
                            json.loads(receipt.read_bytes())["questions"]
                            if receipt.is_file()
                            else prepared[0]
                            if len(prepared) == 1
                            else None
                        )
                        if key:
                            drafts.setdefault(key, []).append(str(out))
            except (OSError, KeyError, ValueError, TypeError, AttributeError):
                continue
        for pack in packages.values():
            pack["answers"] = drafts.get(pack["questions"], [])
        return packages

    def _timeline_batch(self, batch):
        root = self.root.resolve()
        folder = root / batch
        manifest = folder / "run.json"
        if (not batch or batch in (".", "..") or Path(batch).name != batch or "\\" in batch
                or manifest.resolve() != manifest or not manifest.is_file()):
            raise ValueError("请选择当前工作区的批次")
        run = json.loads(manifest.read_bytes())
        if run.get("status", "completed") != "completed" or not any(
            s.get("status") == "completed"
            and (s.get("op") != "episode" or s.get("published") is True)
            for s in run["steps"]
        ):
            raise ValueError("请选择已完成的批次")
        return folder

    def timeline(self, query, *, batch="", parent="", branch="", turn="", frame="", cursor=None, limit=None):
        """Read only completed steps. Browser parameters never select a host directory."""
        from wmllm.dataset.cot import timeline

        if query == "batches":
            batches = []
            for manifest in sorted(self.root.glob("*/run.json"), reverse=True):
                try:
                    batches.append(self._timeline_batch(manifest.parent.name).name)
                except (ValueError, OSError, KeyError, TypeError):
                    continue
            return {"batches": batches}
        folder = self._timeline_batch(batch)
        if query == "episodes":
            return timeline.list_episodes(folder, cursor=cursor, limit=int(limit or 50))
        if query == "episode":
            return timeline.get_timeline(folder, parent, cursor=cursor, limit=int(limit or 100))
        if query == "turn":
            return timeline.get_turn(folder, parent, branch, int(turn))
        if query == "frame":
            return timeline.get_frame(folder, frame)
        raise ValueError("未知轨迹查询")

    def coverage(self):
        from wmllm.dataset.cot.distribution import coverage, published_tasks

        from .cot import published

        report = coverage(self.root)
        report["published"] = published_tasks(published())
        return report

    def comparison(self, batch, turn, view):
        """Read one synchronized turn from a completed local comparison."""
        from wmllm.dataset.cot.trajectory import image_path

        root = self.root.resolve()
        folder = root / batch / "source"
        manifest = folder.parent / "run.json"
        if (
            not batch
            or Path(batch).name != batch
            or manifest.resolve() != manifest
            or folder.resolve() != folder
        ):
            raise ValueError("请选择当前工作区的批次")
        step = json.loads(manifest.read_bytes())["steps"][0]
        path = folder / "trajectory.jsonl"
        if (step["op"], step["id"], step["status"]) != (
            "compare",
            "source",
            "completed",
        ) or path.is_symlink():
            raise ValueError("请选择已完成的实测对比")
        rows = {}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["turn"] == turn:
                    rows[row["offset"]] = row
        first = rows.get(0) or next(iter(rows.values()), None)
        if not first:
            raise ValueError("没有对应的对照轮次")
        names = list(first["before"]["images"])
        view = view or names[0]

        def image(frame):
            name = image_path(path, frame["images"][view])
            return (
                "data:image/jpeg;base64," + base64.b64encode(name.read_bytes()).decode()
            )

        return {
            "views": names,
            "view": view,
            "baseline": 0 in rows,
            "before": image(first["before"]),
            "frames": [
                {
                    "offset": r["offset"],
                    "after": image(r["after"]),
                    "actual": r["after"]["actual"],
                    "error": r["feedback"].get("error"),
                }
                for r in rows.values()
            ],
        }

    def failed_trials(self):
        """Resolve an opaque choice locally. Never open a browser-supplied path."""
        root = self.root.resolve()
        bank = {q["id"]: q for q in self.catalog["bank"]["items"]}
        for manifest in sorted(root.glob("*/run.json"), reverse=True):
            if manifest.resolve() != manifest:
                continue
            try:
                for step in json.loads(manifest.read_bytes())["steps"]:
                    if step["op"] != "collect" or step["status"] != "completed":
                        continue
                    folder = manifest.parent / step["id"]
                    path = folder / "online.jsonl"
                    if folder.parent != manifest.parent or path.resolve() != path:
                        continue
                    for episode, reason, rows in failures(path):
                        row = rows[-1]
                        q = bank.get(row["question_id"])
                        if (
                            not q
                            or q["scene"] != row["layout_id"]
                            or q["instruction"] != row["task"]
                        ):
                            continue
                        yield {
                            "id": f"{manifest.parent.name}/{step['id']}/{episode}/{len(rows)}",
                            "batch": manifest.parent.name,
                            "model": row["model"],
                            "question": q["id"],
                            "turn": len(rows),
                            "reason": reason,
                            "detail": (row["feedback"].get("error") or "")[:140],
                            "episode": episode,
                            "path": str(path),
                        }
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue

    def plan(self, data):
        previous = None
        if data.get("source") == "history":
            previous = self.history().get(data.get("batch"))
        elif data.get("source") == "correct":
            previous = next(
                (r for r in self.failed_trials() if r["id"] == data.get("failure")),
                None,
            )
        return recipe(data, self.catalog, history=previous)

    def start(self, plan, *, replay=False):
        if self.state["status"] == "running":
            raise ValueError("已有一批正在运行，完成后再开始")
        path = self.root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
        self.state = {"status": "running", "path": str(path), "real2sim": replay}
        threading.Thread(
            target=self._work, args=(plan, path, replay), daemon=True
        ).start()

    def _work(self, plan, path, replay):
        try:
            if replay:
                from . import recordings

                result = recordings.run(plan, path)
            else:
                from wmllm.dataset.cot.pipeline import run

                result = run(plan, path, allow_models=True)
                episodes = [s for s in result["steps"] if s["op"] == "episode"]
                if episodes:
                    result["reason"] = "　".join(
                        f"{s['id']} · {s['episode_status']} · "
                        + ("已导出训练数据" if s["published"] else "未导出训练数据")
                        for s in episodes
                    )
                op = plan["steps"][0]["op"]
                if op in ("execute", "automatic", "compare"):
                    result["actions" if op == "execute" else op] = json.loads(
                        (path / "source/summary.json").read_bytes()
                    )
                if op == "compare":
                    result["compare"]["batch"] = path.name
                if op == "collect":
                    reports = (path / "questions/episodes.jsonl").read_text(
                        encoding="utf-8"
                    )
                    # The console recipe collects exactly one question.
                    if reports.strip():
                        episode = json.loads(reports)
                        result["intervention"] = {
                            key: episode[key]
                            for key in (
                                "handoffs",
                                "handoff_reasons",
                                "simulator_success",
                                "corrected_turn",
                                "correction_reason",
                            )
                        }
            self.state = {**result, "path": str(path), "real2sim": replay}
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - report failures at the job boundary
            self.state = {
                "status": "failed",
                "real2sim": replay,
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
