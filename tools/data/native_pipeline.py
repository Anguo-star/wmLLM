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

MODEL = {"model", "effort", "endpoint"}
SELECTION = {"questions", "limit", "selection", "percent", "seed", "skip_answers"}
FIELDS = {
    "bank": {"action", "bank_config", "scene", "task", "seed", "count", "instruction", "difficulty", "balance"},
    "collect": MODEL | {
        "replay", "scene", "manifest", "question", "question_file", "task", "balance", "count", "seed", "bank_config",
        "actor", "teacher", "teacher_effort", "teacher_endpoint", "handoff_after", "mode",
        "parent_episode_id", "views", "instruction", "rounds", "reference",
    },
    "annotate": MODEL | SELECTION,
    "preview": SELECTION,
    "prepare": {"real", "sim", "online", "holdout", "splits", "answers", "posthoc", "reviews",
                "real_limit", "variant"},
    "simulate": {"scenarios", "episodes_per_scenario", "seed_offset", "workers", "render_width",
                 "render_height", "position_unit", "no_perturbation", "render_outcomes"},
}
REPEAT = {"real", "sim", "online", "holdout", "answers", "posthoc", "reviews", "skip_answers"}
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
        if field == "reference":
            if type(value) is not bool:
                raise ValueError("reference must be boolean")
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
        if op == "collect":
            sources = len(fields.keys() & {"replay", "scene", "question", "question_file"})
            if sources + bool(fields.keys() & {"task", "balance"}) != 1:
                raise ValueError(f"{name} needs exactly one collection source")
            if "replay" in fields and fields.keys() - {"replay", "reference"}:
                raise ValueError("offline replay accepts only replay and reference")
        if op in ("preview", "annotate"):
            from tools.data.native_posthoc import validate

            if "questions" not in fields:
                raise ValueError(f"{name} needs questions")
            validate(fields["questions"], fields.get("selection"), fields.get("percent"),
                     fields.get("seed"), fields.get("skip_answers"))
            if "limit" in fields and (type(fields["limit"]) is not int or fields["limit"] < 1):
                raise ValueError(f"{name} needs a positive limit")
        uses_model = op == "annotate" or (op == "collect" and "replay" not in fields)
        if uses_model and (allow_models is not True or not fields.get("model")):
            raise ValueError(f"{name} requires an explicit model and --allow-models")
        if op == "preview":
            if Path(fields["questions"]).name != "posthoc.jsonl":
                raise ValueError("preview requires posthoc.jsonl")
            fields["questions"] = _reference(fields["questions"], prior)
            skip = fields.get("skip_answers", [])
            fields["skip_answers"] = [_reference(p, prior) for p in (skip if isinstance(skip, list) else [skip])]
            options = fields
        elif op == "simulate":
            options = _simulation_options(fields)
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
    from examples.real2sim.console import bank, episode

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


def _execute(op, options, dest):
    if op == "preview":
        from tools.data.native_posthoc import preview

        dest.mkdir()
        summary = preview(options, dest / "candidates.jsonl")
        _write(dest / "summary.json", summary)
        return
    if op == "bank":
        return _bank(*options, dest)
    if op == "simulate":
        from tools.data.synthesize_bimanual_causal_traces import synthesize_dataset

        # The legacy generator also writes unreviewed synthetic SFT. Publish only evidence.
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            summary = synthesize_dataset(raw, **options)
            dest.mkdir()
            shutil.copytree(raw / "frames", dest / "frames")
            shutil.copyfile(raw / "world_state_records.jsonl", dest / "world_state_records.jsonl")
            keys = ("scenarios", "seed_offset", "episodes_per_scenario", "num_scenes",
                    "num_world_state_records", "physical_replay_verified_counts", "physical_replay_gate_passed")
            _write(dest / "summary.json", {k: summary[k] for k in keys})
        return
    if op == "prepare":
        from tools.data.prepare_native_review import main as execute
    else:
        from tools.data.collect_native import main as execute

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
            entry["status"] = "completed"
        except Exception as exc:
            report["status"] = entry["status"] = "failed"
            entry["error"] = type(exc).__name__
            _write(out / "run.json", report)
            raise
    report["status"] = "completed"
    _write(out / "run.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-models", action="store_true", help="Allow explicitly named models")
    args = parser.parse_args(argv)
    recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    run(recipe, args.out, allow_models=args.allow_models)


if __name__ == "__main__":
    main()
