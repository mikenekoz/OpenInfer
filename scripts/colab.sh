#!/usr/bin/env bash
# Sync the repository to a Colab runtime and run a command there, like scripts/remote.sh but
# through the `colab` CLI (upload + exec: a Colab runtime takes one SSH connection at a time).
#   scripts/colab.sh                  # sync only
#   scripts/colab.sh cargo test --workspace --features openinfer-core/cuda
#   scripts/colab.sh <any command>    # run inside the remote checkout
#
# Environment: OI_COLAB_SESSION (default gpu-work), OI_COLAB_DIR (default /content/openinfer)
set -euo pipefail

SESSION="${OI_COLAB_SESSION:-gpu-work}"
DIR="${OI_COLAB_DIR:-/content/openinfer}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

COPYFILE_DISABLE=1 tar -C "$ROOT" --no-xattrs --no-mac-metadata -czf "$TMP/src.tgz" \
  --exclude ./target --exclude './**/build' --exclude ./.git --exclude ./.venv \
  --exclude .pytest_cache --exclude __pycache__ --exclude '*.so' .
colab upload -s "$SESSION" "$TMP/src.tgz" /content/oi-src.tgz >/dev/null

{
  echo '%%bash'
  echo 'set -euo pipefail'
  echo 'rm -rf /content/oi-src && mkdir -p /content/oi-src'
  echo 'tar -xzf /content/oi-src.tgz -C /content/oi-src'
  echo "mkdir -p $DIR"
  echo "rsync -a --delete --exclude target/ --exclude .venv/ --exclude '**/build/' --exclude '*.so' /content/oi-src/ $DIR/"
  if [[ $# -gt 0 ]]; then
    printf -v CMD '%q ' "$@"
    echo '[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"'
    echo 'export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$HOME/.local/bin:$PATH'
    echo "cd $DIR && $CMD"
  fi
} > "$TMP/run.ipy"
colab exec -s "$SESSION" --timeout 3600 -f "$TMP/run.ipy" </dev/null
