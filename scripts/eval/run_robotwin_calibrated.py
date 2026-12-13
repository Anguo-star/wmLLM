"""Run nanoAstra's RoboTwin CLI with ALOHA calibration. Use a separate output directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    root = Path(os.environ.get("NANOASTRA_ROOT", Path(__file__).resolve().parents[3] / "nanoAstra"))
    script = root / "scripts/eval_robotwin.py"
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start_episode", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=10)
    args, _ = parser.parse_known_args()
    # The upstream CLI silently skips existing results, including uncalibrated runs.
    if args.output and any(args.output.glob("episode_*/result.json")):
        parser.error("Use a new output directory for the calibrated run")
    if args.start_episode < 0 or args.episodes < 1:
        parser.error("Expected a nonnegative start and at least one episode")

    # nanoAstra mirrors the wrist mount into a temporary directory. RoboTwin
    # selects the ALOHA base-frame correction by matching the planner YAML path.
    with TemporaryDirectory(prefix="aloha-agilex-") as scratch:
        status = subprocess.call([sys.executable, str(script), *sys.argv[1:]],
                                 env={**os.environ, "TMPDIR": scratch})
    if status or not args.output or {"-h", "--help"}.intersection(sys.argv):
        return status
    # nanoAstra catches per-episode exceptions and may still exit successfully.
    for index in range(args.start_episode, args.start_episode + args.episodes):
        result = args.output / f"episode_{index:03d}/result.json"
        if not result.is_file():
            raise SystemExit(f"Missing calibrated result: {result}")


if __name__ == "__main__":
    sys.exit(main())
