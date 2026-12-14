#!/usr/bin/env python3
"""Unified CLI for Declarative Headless Simulation Onboarding & 5-Gate Readiness Verification.

Usage:
  python3 tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_bimanual_v2.yaml --gates all
  python3 tools/sim/headless_onboarding.py build  --spec configs/headless/dual_bin_sort.yaml
  python3 tools/sim/headless_onboarding.py verify --spec configs/headless/fineart_real_ep08691_replay.yaml --gates all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))


def _ensure_mujoco_interpreter(argv: list[str] | None = None) -> int | None:
    """If invoked from a non-MuJoCo Python (e.g., swift-py311), re-exec transparently in fineart-mujoco-py310."""
    import importlib.util

    if importlib.util.find_spec("mujoco") is not None:
        return None
    from wmllm.real2sim import discover_mujoco_python, mujoco_environment

    mj_py = discover_mujoco_python()
    if mj_py is None or os.path.abspath(sys.executable) == os.path.abspath(mj_py):
        print("ERROR: Headless MuJoCo runtime (`$WM_RUNTIME/envs/fineart-mujoco-py310`) not found.", file=sys.stderr)
        return 2
    cli_args = list(argv) if argv is not None else sys.argv[1:]
    proc = subprocess.run(
        [str(mj_py), str(Path(__file__).resolve()), *cli_args],
        env={**mujoco_environment(mj_py), "CUDA_VISIBLE_DEVICES": ""},
        check=False,
    )
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    reexec_rc = _ensure_mujoco_interpreter(argv)
    if reexec_rc is not None:
        return reexec_rc

    from wmllm.env.bimanual_code.onboarding import (
        build_from_onboarding_spec,
        load_onboarding_spec,
        verify_onboarding_spec,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_build = sub.add_parser("build", help="Synthesize or build headless twin dataset/replay from declarative spec")
    ap_build.add_argument("--spec", type=Path, required=True, help="Path to declarative YAML onboarding spec")
    ap_build.add_argument("--out-dir", type=Path, default=None, help="Optional output directory override")

    ap_ver = sub.add_parser("verify", help="Run 5 automated production-readiness gates on an onboarding spec")
    ap_ver.add_argument("--spec", type=Path, required=True, help="Path to declarative YAML onboarding spec")
    ap_ver.add_argument("--gates", default="all", help="Comma-separated gate numbers (1,2,3,4,5) or 'all'")
    ap_ver.add_argument("--out-json", type=Path, default=None, help="Optional JSON report path")

    args = ap.parse_args(argv)
    spec = load_onboarding_spec(args.spec)

    if args.cmd == "build":
        res = build_from_onboarding_spec(spec, out_dir_override=args.out_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    report = verify_onboarding_spec(spec, gates=args.gates, out_json=args.out_json)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
