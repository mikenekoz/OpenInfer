#!/usr/bin/env bash
# Sync the repository to the GPU machine and run a command there.
#   scripts/remote.sh                 # sync only
#   scripts/remote.sh kernels         # build the Qwen3.5 kernel package and run its tests
#   scripts/remote.sh cargo test --features cuda
#   scripts/remote.sh <any command>   # run inside the remote checkout
#
# Environment: OI_REMOTE (default zhanwei@192.168.1.103), OI_REMOTE_DIR (default ~/project/openinfer)
set -euo pipefail

REMOTE="${OI_REMOTE:-zhanwei@192.168.1.103}"
REMOTE_DIR="${OI_REMOTE_DIR:-project/openinfer}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

rsync -az --delete \
  --exclude target/ --exclude '**/build/' --exclude .git/ --exclude .venv/ \
  --exclude __pycache__/ --exclude '*.so' \
  "$ROOT/" "$REMOTE:$REMOTE_DIR/"

[[ $# -eq 0 ]] && exit 0

if [[ "$1" == "kernels" ]]; then
  K=models/qwen3_5/kernels
  set -- sh -c "cmake -S $K -B $K/build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=\$CUDA_HOME/bin/nvcc >/dev/null \
    && cmake --build $K/build -j \
    && $K/build/test_kernels $K/build/libqwen35_kernels.so"
fi

# Non-interactive SSH skips .bashrc, so set up cargo and CUDA explicitly
printf -v CMD '%q ' "$@"
ssh "$REMOTE" "source ~/.cargo/env && export CUDA_HOME=\${CUDA_HOME:-/usr/local/cuda} \
  && export PATH=\$CUDA_HOME/bin:\$PATH && cd $REMOTE_DIR && $CMD"
