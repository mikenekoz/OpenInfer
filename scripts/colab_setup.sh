#!/usr/bin/env bash
# Prepare a fresh Colab GPU runtime for OpenInfer in one go (runtimes are reclaimed when idle and
# lose everything): Rust, the repository and its Python environment with the CUDA extension, model
# checkpoints and the HuggingFace reference environment. Idempotent: rerunning skips what is there.
#   scripts/colab_setup.sh                       # Qwen/Qwen3.5-4B
#   scripts/colab_setup.sh Qwen/Qwen3.5-35B-A3B  # other checkpoints (several allowed)
#
# Environment: OI_COLAB_SESSION (default gpu-work). Checkpoints go to /root/models/<name>, the
# reference environment to /root/hf-ref (transformers pinned to the version the fixtures used).
set -euo pipefail

SESSION="${OI_COLAB_SESSION:-gpu-work}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS=("$@")
[[ ${#MODELS[@]} -eq 0 ]] && MODELS=(Qwen/Qwen3.5-4B)
TRANSFORMERS=5.27.0
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

run() {  # run a bash script (stdin) on the runtime
  { echo '%%bash'; echo 'set -euo pipefail'; echo 'export PATH=$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda'; cat; } > "$TMP/step.ipy"
  colab exec -s "$SESSION" --timeout 3600 -f "$TMP/step.ipy" </dev/null
}

echo "== runtime"
run <<'EOF'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvcc --version | tail -1
EOF

echo "== rust"
run <<'EOF'
command -v cargo >/dev/null || curl --proto =https --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -c rustfmt,clippy >/tmp/rustup.log 2>&1
cargo --version
EOF

echo "== repository and the CUDA extension"
"$ROOT/scripts/colab.sh" bash -c 'OPENINFER_FEATURES=cuda uv sync --group dev -q && uv run --no-sync maturin develop --uv --features cuda -q 2>&1 | tail -1'

for m in "${MODELS[@]}"; do
  echo "== checkpoint $m"
  run <<EOF
d=/root/models/\$(basename $m)
if [ ! -f \$d/model.safetensors.index.json ]; then
  uvx --from "huggingface_hub[hf_xet]" hf download $m --local-dir \$d >/tmp/hf-download.log 2>&1 || { tail -20 /tmp/hf-download.log; exit 1; }
fi
du -sh \$d
EOF
done

echo "== HuggingFace reference environment"
run <<EOF
if [ ! -x /root/hf-ref/bin/python ]; then
  uv venv -q /root/hf-ref
  # Colab points uv at the system Python unless told otherwise
  uv pip install --python /root/hf-ref/bin/python -q torch "transformers==$TRANSFORMERS" accelerate safetensors numpy
fi
/root/hf-ref/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
EOF
echo "== ready"
