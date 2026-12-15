#!/usr/bin/env bash
# Build the public PiPER task once, outside wmLLM and the training environments.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
runtime=${WM_RUNTIME:-${WM_AG_DATA:-$(dirname "$(dirname "$root")")}/wm_runtime}
src="$runtime/simulators/inspatio-r2s2r"
venv="$runtime/envs/inspatio-py312"
assets="$runtime/assets/inspatio"
task="$assets/piper_public"
revision=4a076bbc238db27791240d719d78ae33aec5048a
uv="$runtime/bin/uv"
[[ -x "$uv" ]] || uv=$(command -v uv)
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/wm-uv-cache-$UID}" UV_LINK_MODE=copy
export MUJOCO_GL="${MUJOCO_GL:-osmesa}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1

repo=(git --git-dir="$src/.git" --work-tree="$src")
if [[ ! -d "$src/.git" ]]; then
    git clone --no-checkout --depth 1 https://github.com/inspatio/InSpatio-R2S2R.git "$src"
fi
if [[ ! -f "$src/.git/index" ]]; then
    "${repo[@]}" cat-file -e "$revision" || "${repo[@]}" fetch --depth 1 origin "$revision"
    "${repo[@]}" checkout --detach "$revision"
fi
if [[ $("${repo[@]}" rev-parse HEAD) != "$revision" ]] || ! "${repo[@]}" diff --quiet HEAD; then
    echo "Expected a clean InSpatio checkout at $revision in $src" >&2
    exit 1
fi
if [[ ! -x "$venv/bin/python" ]]; then
    UV_PYTHON_INSTALL_DIR="$runtime/python" "$uv" venv --python 3.12 "$venv"
fi
"$uv" pip install --python "$venv/bin/python" -e "$src[mujoco]" -c "$src/requirements/desktop.txt" \
    pyarrow==26.0.1 trimesh==5.2.5 usd-core==26.11 pillow==13.0.0 msgpack==1.1.2
cli="$venv/bin/r2s2r"
mkdir -p "$assets"
cd "$src"
# The upstream builders publish via directory rename, unsupported on some shared mounts.
ids=(--ids obj_000022 obj_000010)
if [[ ! -f "$assets/public.sha256" ]]; then
    stage=$(mktemp -d)
    trap 'rm -rf -- "$stage"' EXIT
    "$cli" assets fetch --source ms --root "$stage/objects" "${ids[@]}"
    "$venv/bin/python" examples/02_piper_workcell/code_policy_piper_retail/prepare_public.py \
        --root "$stage/objects" "${ids[@]}" --out "$stage/piper_public"
    (cd "$stage" && find objects piper_public -type f -print0 | sort -z | xargs -0 sha256sum) > "$stage/public.sha256"
    cp -R "$stage/objects" "$stage/piper_public" "$assets/"
    cp "$stage/public.sha256" "$assets/"
fi
(cd "$assets" && sha256sum --quiet -c public.sha256)
"$cli" assets verify --root "$assets/objects" "${ids[@]}"
"$cli" code-policy validate "$task"
"$cli" code-policy audit-assets "$task"
echo "InSpatio $revision · $task"
