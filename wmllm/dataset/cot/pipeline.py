"""Run one or more independent native data tools from a YAML or JSON recipe.

python -m tools.data.native_pipeline --recipe recipe.yaml --out new_directory

steps:
  - {id: sim, op: simulate, scenarios: [dual_bin_sort], seed_offset: 42000}
  - {id: questions, op: prepare, sim: ['@sim/world_state_records.jsonl']}

Use the tool's option names with underscores. Paths are relative to the working
directory or refer to a named earlier step. Live collect and annotate require
both a model name and permission from the caller outside the recipe.
"""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import yaml

from .records import validate_handoff

MODEL = {"model", "effort", "endpoint"}
SELECTION = {"questions", "limit", "selection", "percent", "seed", "skip_answers"}
FIELDS = {
    "distribution": {"runs", "config"},
    "real": {"data_dir", "config", "manifest"},
    "pilot": {"trajectory", "config"},
    "snapshot": {"batches", "version", "config", "previous", "experiments"},
    "automatic": {"question", "count", "start_seed", "bank_config"},
    "compare": {"question", "commands", "change", "bank_config"},
    "execute": {"question", "commands", "bank_config"},
    "bank": {"action", "bank_config", "scene", "task", "seed", "count", "instruction", "difficulty", "balance"},
    "collect": MODEL | {
        "replay", "scene", "manifest", "question", "question_file", "task", "balance", "count", "seed", "bank_config",
        "correct_from", "failure_turn", "actor", "teacher", "teacher_effort", "teacher_endpoint", "handoff_after", "handoff_on_error", "mode",
        "parent_episode_id", "views", "instruction", "rounds", "reference",
    },
    "annotate": MODEL | SELECTION,
    "preview": SELECTION,
    "blind_gate": {"dataset", "reference", "policy_file", "formal_release"},
    "prepare": {"formal_release", "blind_gate_policy", "trajectory", "real", "sim", "online", "holdout", "splits", "answers", "posthoc", "reviews",
                "real_limit", "variant"},
    "simulate": {"formal_release", "blind_gate_policy", "scenarios", "episodes_per_scenario", "seed_offset", "workers", "render_width",
                 "render_height", "position_unit", "no_perturbation", "render_outcomes"},
}
REPEAT = {"trajectory", "real", "sim", "online", "holdout", "answers", "posthoc", "reviews", "skip_answers"}
MULTI = {"replay", "scene", "question", "views"}
QUESTIONS = {"describe.jsonl", "predict.jsonl", "posthoc.jsonl"}


def _reference(text, prior):
    if not str(text).startswith("@"):
        return text
    name, _, file = str(text)[1:].partition("/")
    if name not in prior or not re.fullmatch(r"[\w-]+\.jsonl|bank\.yaml", file):
        raise ValueError(f"invalid reference {text}")
    return str(prior[name] / file)


def _arguments(step, prior):
    """Only data arguments, never a command string, output override or dynamic import."""
    args = []
    for field, value in step.items():
        flag = "--" + field.replace("_", "-")
        if field in ("reference", "handoff_on_error", "formal_release"):
            if type(value) is not bool:
                raise ValueError(f"{field} must be boolean")
            if value:
                args.append(flag)
            continue
        values = value if isinstance(value, list) else [value]
        if not values or (field not in MULTI | REPEAT and len(values) != 1):
            raise ValueError(f"invalid number of values for {field}")
        for index, item in enumerate(values):
            if not (isinstance(item, (str, Path)) or type(item) is int):
                raise ValueError(f"invalid value for {field}")
            text = str(item)
            if not text.strip() or text.startswith("-") and type(item) is not int:
                raise ValueError(f"invalid argument for {field}")
            text = _reference(text, prior)
            if field == "questions" and Path(text).name not in QUESTIONS:
                raise ValueError("only blind description/prediction or posthoc questions may be annotated")
            if not index or field in REPEAT:
                args.append(flag)
            args.append(text)
    return args


def action_options(op, fields):
    """Validate model-free runs before executing any step, also for UI exports."""
    if not isinstance(fields.get("question"), str) or not fields["question"]:
        raise ValueError("请选择配套的题目")
    options = {"question": fields["question"]}
    if op == "automatic":
        from .automatic import validate_range

        count, start = fields.get("count", 1), fields.get("start_seed")
        validate_range(count, 0 if start is None else start)
        options["count"] = count
        if start is not None:
            options["start_seed"] = start
    else:
        from .collect import action_lines

        options["commands"] = action_lines(fields.get("commands"))
        if op == "compare":
            from .counterfactual import validate

            options["change"] = fields.get("change")
            validate(options["commands"], options["change"])
    return options


def _plan(recipe, out, allow_models):
    if not isinstance(recipe, dict) or recipe.keys() != {"steps"}:
        raise ValueError("expected a recipe with steps only")
    if not isinstance(recipe["steps"], list) or not recipe["steps"]:
        raise ValueError("expected at least one step")
    prior = {}
    for item in recipe["steps"]:
        if not isinstance(item, dict):
            raise TypeError("each step must be a mapping")
        fields = item.copy()
        name, op = fields.pop("id", None), fields.pop("op", None)
        if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name) or name in prior:
            raise ValueError(f"invalid or repeated step id {name}")
        if op not in FIELDS or fields.keys() - FIELDS[op]:
            raise ValueError(f"{name} has unknown operation or fields")
        if "formal_release" in fields and type(fields["formal_release"]) is not bool:
            raise ValueError("formal_release must be boolean")
        for key in ("blind_gate_policy", "policy_file"):
            if key in fields:
                from wmllm.eval.blind_shortcut import load_gate_policy

                if not isinstance(fields[key], (str, Path)) or not Path(fields[key]).is_file():
                    raise ValueError(f"invalid {key}")
                load_gate_policy(fields[key])
        if op == "collect":
            validate_handoff(fields)
            sources = len(fields.keys() & {"replay", "scene", "question", "question_file"})
            if sources + bool(fields.keys() & {"task", "balance"}) != 1:
                raise ValueError(f"{name} needs exactly one collection source")
            if "replay" in fields and fields.keys() - {"replay", "reference"}:
                raise ValueError("offline replay accepts only replay and reference")
        if op in ("preview", "annotate"):
            from wmllm.dataset.cot.posthoc import validate

            if "questions" not in fields:
                raise ValueError(f"{name} needs questions")
            validate(fields["questions"], fields.get("selection"), fields.get("percent"),
                     fields.get("seed"), fields.get("skip_answers"))
            if "limit" in fields and (type(fields["limit"]) is not int or fields["limit"] < 1):
                raise ValueError(f"{name} needs a positive limit")
        uses_model = op == "annotate" or (op == "collect" and "replay" not in fields)
        if uses_model and (allow_models is not True or not fields.get("model")):
            raise ValueError(f"{name} requires an explicit model and --allow-models")
        if op == "blind_gate":
            if "dataset" not in fields:
                raise ValueError("blind_gate needs dataset")
            for key in ("dataset", "reference"):
                if key not in fields:
                    continue
                value = fields[key]
                if not isinstance(value, (str, Path)) or not str(value).strip():
                    raise ValueError(f"invalid {key}")
                path = Path(_reference(value, prior))
                if str(value).startswith("@"):
                    if path.suffix != ".jsonl":
                        raise ValueError(f"invalid {key} reference")
                elif not path.is_file():
                    raise ValueError(f"missing {key}")
                fields[key] = path
            options = fields
        elif op == "preview":
            if Path(fields["questions"]).name != "posthoc.jsonl":
                raise ValueError("preview requires posthoc.jsonl")
            fields["questions"] = _reference(fields["questions"], prior)
            skip = fields.get("skip_answers", [])
            fields["skip_answers"] = [_reference(p, prior) for p in (skip if isinstance(skip, list) else [skip])]
            options = fields
        elif op in ("execute", "compare", "automatic"):
            options = action_options(op, fields)
            options["bank_config"] = _reference(fields.get("bank_config"), prior)
        elif op == "snapshot":
            batches = fields.get("batches")
            if (not isinstance(fields.get("version"), str)
                    or not isinstance(batches, list) or not batches
                    or any(not isinstance(v, str) or not v.strip() for v in batches)):
                raise ValueError("分布快照需要版本和明确的批次路径列表")
            options = fields
        elif op == "pilot":
            sources = fields.get("trajectory")
            if not isinstance(sources, list) or not sources or any(not isinstance(f, str) or not f for f in sources):
                raise ValueError("请提供参考轨迹文件列表")
            options = dict(fields, trajectory=[_reference(f, prior) for f in sources])
        elif op in ("distribution", "real"):
            if any(not isinstance(v, str) or not v.strip() for v in fields.values()):
                raise ValueError("请提供采集目录或分布配置路径")
            options = fields
        elif op == "simulate":
            gate = {key: fields.pop(key) for key in ("formal_release", "blind_gate_policy") if key in fields}
            options = {**_simulation_options(fields), **gate}
        elif op == "bank":
            action = fields.pop("action", "stats")
            config = _reference(fields.pop("bank_config", None), prior)
            allowed = {"add": {"scene", "seed", "instruction", "difficulty", "task"},
                       "sample": {"task", "count", "seed", "balance"}, "stats": set()}
            if action not in allowed or fields.keys() - allowed[action] or (action == "add" and "scene" not in fields):
                raise ValueError(f"invalid bank options for {name}")
            options = (action, config, fields)
        else:
            options = _arguments(fields, prior)
        prior[name] = out / name
        yield name, op, options


def _simulation_options(fields):
    from wmllm.env.bimanual_code import ALL_SCENARIO_NAMES

    names = fields.pop("scenarios", [])
    if isinstance(names, str):
        names = [s.strip() for s in names.split(",")]
    if names == ["all"]:
        names = list(ALL_SCENARIO_NAMES)
    if not isinstance(names, list) or not names or set(names) - set(ALL_SCENARIO_NAMES):
        raise ValueError("choose one or more known scenarios")
    if fields.pop("render_outcomes", True) is not True:
        raise ValueError("simulate requires outcome views")
    perturb = fields.pop("no_perturbation", False)
    unit = fields.pop("position_unit", "cm")
    fields.setdefault("episodes_per_scenario", 1)
    if (type(perturb) is not bool or unit not in ("cm", "mm")
            or any(type(v) is not int or v < int(k != "seed_offset") for k, v in fields.items())):
        raise ValueError("invalid simulation options")
    return dict(fields, scenarios=tuple(names), include_perturbation=not perturb,
                render_outcomes=True, position_unit=unit)


def _bank(action, config, fields, dest):
    from wmllm.workflow.native import bank, episode

    scenes = episode.scenes(None)
    dest.mkdir()
    if action == "add":
        data = bank.add(scenes, dest / "bank.yaml", config=config, **fields)
    else:
        data = bank.catalog(scenes, config=config)
    if action == "sample":
        chosen = bank.sample(data["items"], **fields)
        data["stats"]["sampled"] = bank.validate(chosen, scenes)
        with (dest / "questions.jsonl").open("x", encoding="utf-8") as stream:
            for item in chosen:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    _write(dest / "summary.json", data["stats"])


def _gate_summary(dest):
    report = json.loads((dest / "blind_gate.json").read_bytes())
    return {key: report[key] for key in ("status", "policy_version", "input_digest", "reference_digest",
                                         "sample_count", "independent_parent_count", "blocking_reasons", "warnings")}


def _execute(op, options, dest):
    if op == "blind_gate":
        from wmllm.eval.blind_shortcut import BlindShortcutGate

        gate = BlindShortcutGate(options.get("policy_file"))
        dest.mkdir()
        try:
            gate.check(options["dataset"], dest, reference=options.get("reference"),
                       formal_release=options.get("formal_release", False))
        finally:
            if (dest / "blind_gate.json").exists():
                _write(dest / "summary.json", _gate_summary(dest))
        return
    if op == "preview":
        from wmllm.dataset.cot.posthoc import preview

        dest.mkdir()
        summary = preview(options, dest / "candidates.jsonl")
        _write(dest / "summary.json", summary)
        return
    if op == "snapshot":
        from .inventory import freeze

        freeze(dest, **options)
        return
    if op == "real":
        from .pilot import dimensions
        from .real import build

        stats = build(dest, **options)
        with (dest / "candidates.jsonl").open(encoding="utf-8") as stream:
            stats["dimensions"] = dimensions(json.loads(line) for line in stream)
        _write(dest / "summary.json", stats)
        return
    if op == "pilot":
        from .pilot import build

        build(dest, **options)
        return
    if op == "distribution":
        from wmllm.real2sim import inspatio_runtime

        from .distribution import coverage

        root = options.pop("runs", None) or inspatio_runtime() / "outputs/native"
        dest.mkdir()
        _write(dest / "summary.json", coverage(root, **options))
        return
    if op == "bank":
        return _bank(*options, dest)
    if op in ("execute", "automatic", "compare"):
        if op == "execute":
            from .collect import execute_actions as capture
        elif op == "compare":
            from .counterfactual import compare as capture
        else:
            from .automatic import automatic as capture

        summary = capture(**options, out=dest)
        _write(dest / "summary.json", summary)
        return
    if op == "simulate":
        from wmllm.dataset.cot.simulate import synthesize_dataset

        # The legacy generator also writes unreviewed synthetic SFT. Publish only evidence.
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            dest.mkdir()
            try:
                summary = synthesize_dataset(raw, **options)
            finally:
                if (raw / "blind_gate.json").is_file():
                    shutil.copyfile(raw / "blind_gate.json", dest / "blind_gate.json")
                if (raw / "world_state_records.jsonl").exists():
                    shutil.copytree(raw / "frames", dest / "frames")
                    shutil.copyfile(raw / "world_state_records.jsonl", dest / "world_state_records.jsonl")
            keys = ("scenarios", "seed_offset", "episodes_per_scenario", "num_scenes",
                    "num_world_state_records", "physical_replay_verified_counts", "physical_replay_gate_passed")
            _write(dest / "summary.json", {k: summary[k] for k in keys})
        return
    if op == "prepare":
        from wmllm.dataset.cot.review import main as execute
    else:
        from wmllm.dataset.cot.collect import main as execute

    try:
        execute([*options, "--out", str(dest)])
    except SystemExit as exc:
        raise ValueError(f"invalid {op} options for {dest.name}") from exc


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(recipe, out, *, allow_models=False):
    """Validate the whole recipe before running. Never resume or replace an old output."""
    out = Path(out).resolve()
    steps = list(_plan(recipe, out, allow_models))
    out.mkdir(parents=True)
    report = {"status": "running", "steps": []}
    for name, op, options in steps:
        dest = out / name
        entry = {"id": name, "op": op, "status": "running", "files": [], "counts": {}}
        report["steps"].append(entry)
        _write(out / "run.json", report)
        try:
            _execute(op, options, dest)
            for path in sorted(dest.iterdir()):
                if path.is_file():
                    entry["files"].append(path.name)
                    if path.suffix == ".jsonl":
                        with path.open("rb") as stream:
                            entry["counts"][path.name] = sum(1 for line in stream if line.strip())
            if op == "annotate" and (dest / "selection.json").exists():
                stats = json.loads((dest / "selection.json").read_bytes())
                stats.pop("questions")
                entry["selection"] = stats
            if op == "collect" and "--replay" not in options:
                from .distribution import measured

                entry["measured"] = measured(dest / "online.jsonl")
            if (dest / "blind_gate.json").exists():
                entry["blind_gate"] = _gate_summary(dest)
            entry["status"] = "completed"
        except Exception as exc:
            report["status"] = entry["status"] = "failed"
            entry["error"] = type(exc).__name__
            if (dest / "blind_gate.json").exists():
                entry["blind_gate"] = _gate_summary(dest)
            _write(out / "run.json", report)
            raise
    report["status"] = "completed"
    _write(out / "run.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", action="store_true", help="Validate steps and show model usage without writing or executing")
    parser.add_argument("--allow-models", action="store_true", help="Allow explicitly named models")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    if args.preview:
        for name, op, options in _plan(recipe, args.out or Path("."), True):
            live = op == "annotate" or (op == "collect" and "--replay" not in options)
            print(name, op, "调用模型" if live else "本地")
        return
    if not args.out:
        parser.error("--out is required unless using --preview")
    run(recipe, args.out, allow_models=args.allow_models)
