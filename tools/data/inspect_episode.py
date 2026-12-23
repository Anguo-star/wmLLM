"""Inspect one native episode in the terminal or export a self-contained review."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.dataset.cot import timeline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--parent")
    parser.add_argument("--branch")
    parser.add_argument("--turn", type=int)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--html", type=Path)
    parser.add_argument("--cursor")
    args = parser.parse_args(argv)
    if (args.branch is None) != (args.turn is None) or args.list and (args.html or args.branch):
        parser.error("Use --parent for --html or for --branch with --turn")
    if args.list:
        data = timeline.list_episodes(args.source, cursor=args.cursor)
    elif args.branch and not args.html:
        data = timeline.get_turn(args.source, args.parent, args.branch, args.turn)
    else:
        data = timeline.get_timeline(args.source, args.parent, cursor=args.cursor)
    if args.html:
        while data["next_cursor"]:
            more = timeline.get_timeline(args.source, args.parent, cursor=data["next_cursor"])
            data["turns"].extend(more["turns"])
            data["next_cursor"] = more["next_cursor"]
        if args.branch:
            data["turns"] = [timeline.get_turn(args.source, args.parent, args.branch, args.turn)]
        ids = {
            frame
            for turn in data["turns"]
            for key in ("model_visible", "audit_evidence")
            for frame in timeline.frame_ids(turn[key])
        }
        frames = {name: timeline.get_frame(args.source, name) for name in ids}
        args.html.write_text(timeline.render_static_html(data, frames=frames), encoding="utf-8")
    if args.json or not args.html:
        print(json.dumps(data, indent=None if args.json else 2, ensure_ascii=False))


if __name__ == "__main__":
    main()
