#!/usr/bin/env bash
# Build the Python extension into the uv environment and run the Python tests.
# Extra arguments go to pytest. Set OPENINFER_FEATURES=cuda to build with CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync --group dev
args=()
if [[ -n "${OPENINFER_FEATURES:-}" ]]; then
    args+=(--features "$OPENINFER_FEATURES")
fi
uv run --no-sync maturin develop --uv ${args[@]+"${args[@]}"}
uv run --no-sync pytest "$@"
