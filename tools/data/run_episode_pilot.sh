#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=2 TOKIO_WORKER_THREADS=2
export PILOT_ROOT="$(realpath ../../ljx/cot-data/work/cot_pilot_integration)"
export PYTHONPATH="$PWD:$PILOT_ROOT:$PILOT_ROOT/../discrete_cot_v1"
exec ../../wm_runtime/envs/sample-inspect-py311/bin/python -B -u -m tools.data.episode_pilot "$@"
