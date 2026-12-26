"""Run nanoAstra's RoboTwin CLI with ALOHA calibration. Use a separate output directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    repo_root = str(Path(__file__).resolve().parents[2])
    sys.path.insert(0, repo_root)
    from wmllm.eval.benchmarks.model_protocol import SPAR_PROTOCOLS

    root = Path(os.environ.get("NANOASTRA_ROOT", Path(__file__).resolve().parents[3] / "nanoAstra")).resolve()
    script = root / "scripts/eval_robotwin.py"
    wrapper = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    wrapper.add_argument(
        "--model_protocol",
        choices=("native", *SPAR_PROTOCOLS),
        default="native",
    )
    options, argv = wrapper.parse_known_args()
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", default="streaming")
    parser.add_argument("--start_episode", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=10)
    args, _ = parser.parse_known_args(argv)
    if options.model_protocol != "native" and args.mode != "paused":
        parser.error("SPAR evaluation requires --mode paused")
    # The upstream CLI silently skips existing results, including uncalibrated runs.
    if args.output and any(args.output.glob("episode_*/result.json")):
        parser.error("Use a new output directory for the calibrated run")
    if args.start_episode < 0 or args.episodes < 1:
        parser.error("Expected a nonnegative start and at least one episode")

    # nanoAstra mirrors the wrist mount into a temporary directory. RoboTwin
    # selects the ALOHA base-frame correction by matching the planner YAML path.
    with TemporaryDirectory(prefix="aloha-agilex-") as scratch:
        env = {**os.environ, "TMPDIR": scratch}
        if env.get("ROBOTWIN_ROOT"):
            from wmllm.eval.benchmarks.robotwin_assets import prepare_aloha_root

            view = prepare_aloha_root(Path(env["ROBOTWIN_ROOT"]), Path(scratch))
            env["ROBOTWIN_ROOT"] = str(view)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
        # Replace the policy only inside this child. Keep the upstream CLI's
        # environment, frozen seeds, episode lifecycle, recording and judge.
        policy = ""
        if options.model_protocol != "native":
            policy = (
                f"sys.path.insert(0, {str(root)!r})\n"
                "from functools import partial\n"
                "import nanoastra.agent\n"
                "from wmllm.eval.benchmarks.robotwin_delta import SparAgent\n"
                f"nanoastra.agent.Agent = partial(SparAgent, model_protocol={options.model_protocol!r})\n"
            )
        runner = (
            "import runpy, sys\n"
            "if sys.path and sys.path[0] == '':\n"
            "    sys.path.pop(0)\n"
            f"_added = {repo_root!r} not in sys.path\n"
            "if _added:\n"
            f"    sys.path.insert(0, {repo_root!r})\n"
            "from wmllm.eval.benchmarks.robotwin_assets import install_frozen_seed_hook\n"
            "install_frozen_seed_hook()\n"
            f"{policy}"
            f"if _added and {repo_root!r} in sys.path:\n"
            f"    sys.path.remove({repo_root!r})\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        )
        status = subprocess.call([sys.executable, "-c", runner, str(script), *argv], env=env)
    if status or not args.output or {"-h", "--help"}.intersection(sys.argv):
        return status
    # nanoAstra catches per-episode exceptions and may still exit successfully.
    for index in range(args.start_episode, args.start_episode + args.episodes):
        result = args.output / f"episode_{index:03d}/result.json"
        if not result.is_file():
            raise SystemExit(f"Missing calibrated result: {result}")


if __name__ == "__main__":
    sys.exit(main())
