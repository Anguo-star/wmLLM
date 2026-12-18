#!/bin/sh
set -eu
export PYTHONUTF8=1
cd "$(dirname "$0")"
if command -v python3.12 >/dev/null; then
    exec python3.12 console.py "$@"
fi
exec "${UV:-uv}" run --no-project --python 3.12 console.py "$@"
