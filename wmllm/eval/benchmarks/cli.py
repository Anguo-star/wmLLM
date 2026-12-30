"""Thin CLI transport for BenchmarkService."""

import argparse
import json
import os
import signal
import sys
import threading
from dataclasses import fields

from . import registry
from .service import BOUNDS, BenchmarkService
from .types import (
    RECORDING,
    BenchmarkError,
    ExecutionOptions,
    RunRequest,
    recording_bool,
    wire,
)


def execution_flags(cmd):
    cmd.add_argument("--dry-run", action="store_true")
    cmd.add_argument("--no-resume", dest="resume", action="store_false", default=argparse.SUPPRESS)
    for field in fields(ExecutionOptions):
        name = field.name
        if name in ("resume", "layout", "name", "iter", "checkpoint", "auto_run_key"):
            continue
        convert = str
        if name in ("gpus", "endpoints"):
            convert = _csv
        elif name == "gpu_endpoints":
            convert = json.loads
        elif name == "batch_index":
            convert = int
        elif isinstance(field.default, (int, float)):
            convert = type(field.default)
        cmd.add_argument("--" + name.replace("_", "-"), type=convert, default=argparse.SUPPRESS)


def _csv(value):
    return tuple(x.strip() for x in value.split(","))


def parser(prog=None):
    root = argparse.ArgumentParser(
        prog=prog or "python -m wmllm.eval benchmark", allow_abbrev=False
    )
    commands = root.add_subparsers(dest="operation", required=True)
    for op in (
        "paths",
        "setup",
        "list",
        "collections",
        "info",
        "tasks",
        "check",
        "preview",
        "plan",
        "run",
        "suite",
        "recipe",
        "status",
        "results",
        "result",
        "cancel",
        "compare",
        "comparison",
    ):
        cmd = commands.add_parser(op, allow_abbrev=False)
        cmd.add_argument("--json", action="store_true")
        if op in ("recipe", "suite", "plan", "run", "preview"):
            for key in RECORDING:
                cmd.add_argument(
                    "--" + key.replace("_", "-"), type=recording_bool, default=argparse.SUPPRESS
                )
        if op == "paths":
            root_flags = cmd.add_mutually_exclusive_group()
            root_flags.add_argument("--download-dir")
            root_flags.add_argument("--set-download-dir")
        elif op == "setup":
            from .assets import GROUPS

            cmd.add_argument("--download-dir")
            selection = cmd.add_mutually_exclusive_group(required=True)
            selection.add_argument("--group", choices=GROUPS)
            selection.add_argument("--asset", action="append", default=[])
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--plan", action="store_true")
            mode.add_argument("--check", action="store_true")
            cmd.add_argument("--offline", action="store_true")
            cmd.add_argument("--smoke", action="store_true")
        elif op == "list":
            cmd.add_argument("--expand", action="store_true", help="同时展开本地补充和扩展")
        elif op == "compare":
            cmd.add_argument("baseline")
            cmd.add_argument("treatment")
            cmd.add_argument("--distilled")
        elif op == "comparison":
            cmd.add_argument("id")
        elif op == "recipe":
            cmd.add_argument("path")
            cmd.add_argument("--model")
            cmd.add_argument("--name", default=argparse.SUPPRESS)
            cmd.add_argument("--iter", default=argparse.SUPPRESS)
            cmd.add_argument("--iters", default=argparse.SUPPRESS)
            cmd.add_argument("--continue-on-error", action="store_true")
            cmd.add_argument("--batch-snapshot", type=json.loads, help=argparse.SUPPRESS)
            execution_flags(cmd)
        elif op == "suite":
            cmd.add_argument("collection_id")
            for flag in (
                "model",
                "purpose",
                "timeout",
                "execution-mode",
                "budget-profile",
                "tool-profile",
            ):
                cmd.add_argument(
                    "--" + flag, type=int if flag == "timeout" else str, default=argparse.SUPPRESS
                )
            execution_flags(cmd)
        elif op in ("plan", "run", "preview"):
            cmd.add_argument("benchmark")
            for f in fields(RunRequest):
                if f.name == "benchmark" or f.name in RECORDING:
                    continue
                kwargs = (
                    {"action": "store_true"}
                    if f.name == "all"
                    else {"type": int if f.name in BOUNDS else str}
                )
                cmd.add_argument(
                    "--" + f.name.replace("_", "-"), default=argparse.SUPPRESS, **kwargs
                )
            if op == "run":
                execution_flags(cmd)
        elif op == "check":
            cmd.add_argument("benchmark", nargs="?")
            cmd.add_argument("--all", action="store_true")
            cmd.add_argument("--protocol")
            cmd.add_argument("--level", default="quick")
            for option in (
                "manifest",
                "task",
                "config",
                "case",
                "seed",
                "timeout",
                "execution_mode",
                "budget_profile",
                "tool_profile",
            ):
                cmd.add_argument(
                    "--" + option.replace("_", "-"),
                    default=argparse.SUPPRESS,
                    type=int if option in BOUNDS else str,
                )
        elif op == "tasks":
            cmd.add_argument("benchmark")
            for opt in ("protocol", "parent", "search", "limit", "offset"):
                cmd.add_argument(
                    "--" + opt,
                    default=argparse.SUPPRESS,
                    type=int if opt in ("limit", "offset") else str,
                )
        elif op == "results":
            for name in (
                "benchmark",
                "protocol",
                "config",
                "execution-mode",
                "budget-profile",
                "tool-profile",
                "manifest",
            ):
                cmd.add_argument("--" + name)
        elif op == "info":
            cmd.add_argument("benchmark")
        elif op in ("status", "result", "cancel"):
            cmd.add_argument("id")
    return root


def dispatch(service, op, args):
    if op == "list":
        return service.list()
    if op == "check":
        if args.pop("all"):
            if (
                args["benchmark"]
                or args["protocol"]
                or set(args) - {"level", "benchmark", "protocol"}
            ):
                raise BenchmarkError("--all 不可指定基准或协议")
            return [
                service.check(b.id, p.id, args["level"])
                for b in registry.SPECS
                for p in b.protocols
            ]
        if not args.get("benchmark"):
            raise BenchmarkError("请指定基准或 --all")
        return service.check(**args)
    if op == "tasks":
        return service.children(**args)
    if op in ("result", "cancel", "status"):
        return getattr(service, op)(args["id"])
    if op == "recipe":
        from .recipe import export_note, load_recipes

        dry_run = args.pop("dry_run")
        continue_on_error = args.pop("continue_on_error", False)
        snapshot = args.get("batch_snapshot")
        if snapshot and snapshot["session"] and "batch_index" in args:
            args.setdefault("attempt_id", snapshot["session"])
        recipes = load_recipes(dry_run=dry_run, **args)
        if not dry_run and len(recipes) > 1:
            raise BenchmarkError("多断点请用 scripts/eval/run_eval.sh 切换权重，或用 --iter 指定单步")
        reports = []
        for recipe in recipes:
            if recipe.export_base:
                print("@summary=" + export_note(recipe.environment["MODEL_DIR"], recipe.export_base), file=sys.stderr)
            previous = {key: os.getenv(key) for key in recipe.environment}
            try:
                os.environ.update(recipe.environment)
                kwargs = {"continue_on_error": True} if continue_on_error else {}
                reports.append(service.run_recipe(recipe.items, dry_run=dry_run, execution=recipe.execution, **kwargs))
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
        return reports[0] if len(reports) == 1 else reports
    if op in ("run", "suite"):
        dry_run = args.pop("dry_run")
        execution = ExecutionOptions(
            **{f.name: args.pop(f.name) for f in fields(ExecutionOptions) if f.name in args}
        )
        if op == "suite":
            return service.suite(
                args.pop("collection_id"), overrides=args, dry_run=dry_run, execution=execution
            )
        return service.run(
            args,
            dry_run=dry_run,
            execution=execution,
            on_submit=lambda key: print(f"job_id={key}", file=sys.stderr, flush=True),
        )
    if op in ("preview", "plan"):
        return getattr(service, op)(args)
    return getattr(service, op)(**args)


def print_tree(nodes, manifests, indent=""):
    for node in nodes:
        label = node["title"]
        if node["kind"] == "protocol":
            label += f" [{node['benchmark']}/{node['protocol']}]"
            if node["preset"]:
                label += " " + " ".join(f"{k}={v}" for k, v in node["preset"].items())
                if key := node["preset"].get("manifest"):
                    item = manifests[key]
                    label += f" · {item['count']} 局"
                    if item["status"] == "pending_verification":
                        label += " · 清单已固定 · 待验证"
        elif node["kind"] == "planned":
            label += " · 待接入"
        print(indent + label)
        print_tree(node["children"], manifests, indent + "  ")


def main(argv=None, *, prog=None):
    args = vars(parser(prog).parse_args(argv))
    op, structured = args.pop("operation"), args.pop("json")
    previous = None
    if op in ("run", "suite", "recipe") and threading.current_thread() is threading.main_thread():
        # Let the foreground supervisor reap the isolated process groups on launcher exit.
        previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        value = wire(dispatch(BenchmarkService(), op, args))
    except (ValueError, OSError, ImportError) as exc:
        error = exc if isinstance(exc, BenchmarkError) else BenchmarkError(str(exc))
        print(
            json.dumps(error.response(), ensure_ascii=False),
            file=sys.stdout if structured else sys.stderr,
        )
        return 1
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    if op == "collections" and not structured:
        print_tree(value["collections"], {m["id"]: m for m in value["manifests"]})
    elif op == "list" and not structured:
        group = category = None
        for spec in value:
            expanded = spec["group"] == "core" or args["expand"]
            if group != spec["group"]:
                group = spec["group"]
                label = {"core": "主盘", "local": "本地工位补充", "extension": "可选扩展"}[group]
                print(("▼ " if expanded else "▶ ") + label + ("" if expanded else " (--expand)"))
            if not expanded:
                continue
            if category != spec["category"] and spec["category"] == "vqa":
                print("  视觉与具身推理")
            category = spec["category"]
            statuses = ", ".join(f"{c['protocol']} {c['status']}" for c in spec["availability"])
            print(f"{spec['id']:12} {spec['name']:25} {statuses}")
    else:
        print(json.dumps(value, ensure_ascii=False, indent=None if structured else 2))
    return int(op == "setup" and not value["ok"])
