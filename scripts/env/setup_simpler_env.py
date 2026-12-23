"""Install SimplerEnv and compile its task matrices once, outside the HTTP service."""

import itertools
import os
import shutil
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import benchmark_setup as setup
else:
    import benchmark_setup as setup
from wmllm.eval.benchmarks.adapters import simpler
from wmllm.eval.benchmarks.libero_runtime import SOURCES
from wmllm.eval.benchmarks.results import atomic
from wmllm.eval.benchmarks.types import require


def checkout(offline):
    root = simpler.root()
    info = SOURCES["simpler"]
    sub = info["submodule"]
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        if source := os.getenv("WM_SIMPLER_DIR"):
            for path, pin in (
                (Path(source), info["revision"]),
                (Path(source) / sub, info["submodule_revision"]),
            ):
                git = [*setup.GIT, "-C", path]
                require(
                    subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == pin,
                    f"Unexpected revision in {path}",
                )
                subprocess.run([*git, "diff", "--quiet", "HEAD"], check=True)
            shutil.copytree(source, root, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        else:
            require(not offline, "需要本地 WM_SIMPLER_DIR 及其子模块")
            subprocess.run(
                [*setup.GIT, "clone", "--no-checkout", info["repository"], root], check=True
            )
    elif (root / ".git/index").exists():
        subprocess.run([*setup.GIT, "-C", root, "diff", "--quiet", "HEAD"], check=True)
    if (root / ".git").exists():
        git = [*setup.GIT, "-C", root]
        subprocess.run([*git, "checkout", "--detach", info["revision"]], check=True)
        if not offline:
            subprocess.run(
                [*git, "submodule", "update", "--init", "--checkout", "--", sub], check=True
            )
        require((root / sub / ".git").exists(), "Missing SIMPLER submodule checkout")
        subprocess.run(
            [*setup.GIT, "-C", root / sub, "checkout", "--detach", info["submodule_revision"]],
            check=True,
        )
    require(
        (root / "ManiSkill2_real2sim/mani_skill2_real2sim").is_dir(),
        "缺少 ManiSkill2_real2sim 子模块",
    )


def launches(script):
    # Only during installation from an operator-trusted source checkout. Shadow
    # python to capture the upstream grid without starting TF or any policy.
    capture = r"""
    set -e
    exec 3>&1
    python() {
        [[ "$1" == simpler_env/main_inference.py ]] || return 1
        shift
        printf '%s\0' "$@" >&3
        printf '\0' >&3
    }
    source "$1" >/dev/null
    """
    data = subprocess.check_output(["bash", "-c", capture, "matrix", str(script)], cwd=simpler.root())
    require(data, "上游启动脚本未产生配置")
    seen = set()
    for line in data.decode().rstrip("\0").split("\0\0"):
        args = line.split("\0")
        if "--ckpt-path" in args:
            args[args.index("--ckpt-path") + 1] = "unused"
        if tuple(args) not in seen:
            seen.add(tuple(args))
            yield args


def variant(args):
    overlay = args.rgb_overlay_path
    if overlay:
        overlay = str((simpler.root() / overlay).resolve())
        require(Path(overlay).is_file(), f"缺少叠加背景 {overlay}")
    build = dict(args.additional_env_build_kwargs or {})
    build.update(
        robot=args.robot,
        scene_name=args.scene_name,
        sim_freq=args.sim_freq,
        control_freq=args.control_freq,
        max_episode_steps=args.max_episode_steps,
        rgb_overlay_path=overlay,
    )
    if args.enable_raytracing:
        build["shader_dir"] = "rt"
    resets = []
    for x, y, q in itertools.product(args.robot_init_xs, args.robot_init_ys, args.robot_init_quats):
        robot = {"init_xy": [float(x), float(y)], "init_rot_quat": q.tolist()}
        if args.obj_variation_mode == "xy":
            objects = [
                {"init_xy": [float(a), float(b)]}
                for a, b in itertools.product(args.obj_init_xs, args.obj_init_ys)
            ]
        else:
            objects = [{"episode_id": i} for i in range(*args.obj_episode_range)]
        resets.extend({"robot_init_options": robot, "obj_init_options": obj} for obj in objects)
    return {"env": args.env_name, "camera": args.obs_camera_name, "build": build, "resets": resets}


def matrices():
    from simpler_env.evaluation.argparse import get_args

    for protocol, tasks in simpler.PROTOCOLS.items():
        suffix = "variant_agg" if protocol == "variant_aggregation" else protocol
        grid = {}
        for task in tasks:
            name = "rt1x_bridge.sh" if task == "bridge" else f"rt1_{task}_{suffix}.sh"
            grid[task] = []
            for args in launches(simpler.root() / "scripts" / name):
                sys.argv = ["matrix", *args]
                matrix = variant(get_args())
                if matrix not in grid[task]:
                    grid[task].append(matrix)
        atomic(simpler.manifest(protocol), grid)


def main():
    if sys.argv[1:] == ["--build-matrices"]:
        matrices()
        return
    args = setup.arguments()
    if not args.check:
        checkout(args.offline)
        setup.install(
            simpler.interpreter().parents[1],
            "requirements-simpler.in",
            [simpler.root() / "ManiSkill2_real2sim", simpler.root()],
            args.offline,
        )
        env = setup.worker_environment()
        simpler.worker_env(None, env)
        subprocess.run(
            [simpler.interpreter(), Path(__file__).resolve(), "--build-matrices"],
            env=env,
            check=True,
        )
    for protocol in simpler.PROTOCOLS:
        setup.check("simpler", protocol, args.smoke)


if __name__ == "__main__":
    main()
