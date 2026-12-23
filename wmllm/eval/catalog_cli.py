"""Command-line adapter for the same catalog operations used by the console."""

import argparse
import json
import subprocess
import sys

from . import catalog_views
from .catalog import CONDITIONS, MOVES, CatalogError, EvalCatalog, read_yaml


def parser(prog):
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--json", action="store_true")
    common.add_argument("--catalog", metavar="PATH")
    cli = argparse.ArgumentParser(prog=prog, parents=[common], description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", parents=[common])
    listing.add_argument("--state", choices=MOVES)
    listing.add_argument("--coverage", action="store_true", help="读取去重布局统计")
    commands.add_parser("show", parents=[common]).add_argument("item_id")
    commands.add_parser("validate", parents=[common])
    commands.add_parser("verify", parents=[common]).add_argument("item_id")
    run = commands.add_parser("run", parents=[common])
    choose = run.add_mutually_exclusive_group(required=True)
    choose.add_argument("item_id", nargs="?")
    choose.add_argument("--all-released", action="store_true")
    run.add_argument("--condition", choices=CONDITIONS)
    run.add_argument("--model", required=True)
    run.add_argument("--endpoint")
    run.add_argument("--effort")
    add = commands.add_parser("add", parents=[common])
    add.add_argument("--id", dest="item_id", required=True)
    source = add.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene")
    source.add_argument("--file", metavar="YAML")
    add.add_argument("--seed", type=int)
    add.add_argument("--condition", choices=CONDITIONS)
    add.add_argument("--pair-group")
    add.add_argument("--instruction")
    add.add_argument("--missing-view")
    move = commands.add_parser("move", parents=[common])
    move.add_argument("item_id")
    move.add_argument("--from", dest="source", choices=MOVES, required=True)
    move.add_argument("--to", dest="target", choices=MOVES, required=True)
    for command in (add, move):
        command.add_argument("--reason", default="")
        command.add_argument("--if-revision")
        command.add_argument("--dry-run", action="store_true")
    return cli


def execute(args):
    catalog = EvalCatalog(getattr(args, "catalog", None))
    if args.command == "verify":
        from .verification import verify_item

        return verify_item(args.item_id, catalog=catalog)
    if args.command == "run":
        from .runner import build_run_plan, resolve_model, run_evaluation

        snapshot = catalog.snapshot()
        if args.item_id:
            items = [
                catalog._lookup({i["id"]: i for i in snapshot["items"]}, args.item_id)
            ]
        else:
            items = [i for i in snapshot["items"] if i["state"] == "released"]
        plans = [
            build_run_plan(i, purpose="official", revision=snapshot["revision"])
            for i in items
            if not args.condition or i["condition"] == args.condition
        ]
        if not plans:
            raise CatalogError("NO_ITEMS", "没有符合条件的正式题目")
        model = resolve_model(args.model, effort=args.effort, endpoint=args.endpoint)
        results = [run_evaluation(plan, model, catalog=catalog) for plan in plans]
        return {"revision": snapshot["revision"], "results": results}
    if args.command == "list":
        layouts = catalog_views.coverage() if args.coverage else None
        data = catalog_views.snapshot(catalog, layouts=layouts)
        if args.state:
            data["items"] = [i for i in data["items"] if i["state"] == args.state]
        return data
    if args.command == "show":
        return catalog.show(args.item_id)
    if args.command == "validate":
        catalog_views.load_profiles()
        return catalog.validate()
    options = {
        "expected_revision": args.if_revision,
        "reason": args.reason,
        "dry_run": args.dry_run,
    }
    if args.command == "move":
        return catalog.move(
            args.item_id, source=args.source, target=args.target, **options
        )
    keys = (
        "item_id",
        "scene",
        "seed",
        "condition",
        "pair_group",
        "instruction",
        "missing_view",
    )
    data = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
    if args.file:
        data["spec"] = read_yaml(args.file)
    return catalog_views.add(catalog, data, **options)


def main(argv=None, *, prog):
    args = parser(prog).parse_args(argv)
    as_json = getattr(args, "json", False)
    try:
        result = execute(args)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        error = (
            exc
            if isinstance(exc, CatalogError)
            else CatalogError("CATALOG_UNAVAILABLE", str(exc), 503)
        )
        if as_json:
            print(json.dumps(error.response(), ensure_ascii=False))
        else:
            print(error.code, error, file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(result, ensure_ascii=False))
    elif args.command == "list":
        print("revision", result["revision"])
        for row in result["items"]:
            print(
                row["id"],
                row["state"],
                row["title"],
                row["condition"],
                row["verification"],
                sep="\t",
            )
        if args.coverage:
            for scene in result["scenes"]:
                stats = scene["coverage"]
                print(
                    scene["name"],
                    f"{stats['collected']}/{stats['target']}" if stats else "未设目标",
                )
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result.get("passed") is False)
