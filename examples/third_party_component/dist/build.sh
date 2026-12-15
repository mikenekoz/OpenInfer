#!/usr/bin/env bash
# Build this distribution's wheel; extra arguments go to `maturin build` (--release, --out DIR,
# --features cuda). maturin leaves out, without a word, Python files from outside the project
# directory, so they are copied here for the build.
set -euo pipefail
cd "$(dirname "$0")"
trap 'rm -rf python' EXIT
mkdir -p python/openinfer
cp ../../../python/openinfer/*.py python/openinfer/
uvx --from 'maturin>=1.5,<2' maturin build "$@"
