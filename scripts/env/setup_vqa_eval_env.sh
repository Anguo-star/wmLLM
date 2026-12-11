#!/usr/bin/env bash
# Restore a VQA runtime from its shared, version-locked wheelhouse.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
runtime=${RUNTIME_DIR:-${WM_RUNTIME:-${WM_AG_DATA:-$root/../..}/wm_runtime}}
profile=${1:-vqa-eval}
case "$profile" in
    vqa-eval) lock="$root/environments/vqa_eval/requirements.lock"; check='from lmms_eval.evaluator import simple_evaluate' ;;
    vllm) lock="$root/environments/vqa_eval/requirements-vllm.lock"; check='from vllm import LLM' ;;
    *) echo "Usage: $0 [vqa-eval|vllm]" >&2; exit 2 ;;
esac
venv="$runtime/envs/$profile-py312"
python="$runtime/python/cpython-3.12.14-linux-x86_64-gnu/bin/python3.12"
wheels="${WM_OFFLINE_DIR:-$runtime/offline}/$profile/wheels"
uv="$runtime/bin/uv"

if [[ -x "$venv/bin/python" ]] && cmp -s "$lock" "$venv/.wm-ready"; then
    echo "Ready: $venv"
    exit 0
fi
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/wm-uv-cache-${UID}}"
export UV_OFFLINE=1 UV_LINK_MODE=copy
"$uv" venv --allow-existing --relocatable --python "$python" "$venv"
"$uv" pip sync --python "$venv/bin/python" --no-index --find-links "$wheels" --require-hashes "$lock"
"$uv" pip check --python "$venv/bin/python"
# The cloud and explorer nodes mount the same runtime under different prefixes.
ln -sfn -- "$(realpath --relative-to="$venv/bin" "$python")" "$venv/bin/python"
sed -i '/^home = /d' "$venv/pyvenv.cfg"
env -u LD_LIBRARY_PATH -u PYTHONPATH -u PYTHONHOME SETUPTOOLS_USE_DISTUTILS=local HF_HUB_OFFLINE=1 \
    "$venv/bin/python" -c "$check"
cp -- "$lock" "$venv/.wm-ready"
echo "Ready: $venv"
