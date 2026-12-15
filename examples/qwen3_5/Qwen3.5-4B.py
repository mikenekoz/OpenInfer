"""Qwen3.5-4B on OpenInfer: this file serves this model only.

    python Qwen3.5-4B.py CHECKPOINT [PORT]

Serves an OpenAI-compatible HTTP API (needs nvcc and a GPU). Refuses any other checkpoint.
"""

import sys

import openinfer as oi
from qwen3_5 import Config, trace

NAME = "Qwen/Qwen3.5-4B"
CONFIG = Config(
    hidden=2560, intermediate=9216, vocab=248320, layers=32, full_attention_interval=4, eps=1e-6,
    heads=16, kv_heads=4, head_dim=256, rope_theta=1e7, rotary_dim=64, mrope_section=(11, 11, 10),
    mrope_interleaved=True, k_heads=16, v_heads=32, k_head_dim=128, v_head_dim=128, conv_kernel=4,
    tie_embeddings=True, experts=0,
)

if __name__ == "__main__":
    ckpt = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    if Config.from_checkpoint(ckpt) != CONFIG:
        sys.exit(f"{ckpt} is not a {NAME} checkpoint")
    # ~8.8 GiB of weights; a Gated DeltaNet state unit is ~49 MiB: 48 of them, the rest of 13 GiB
    # for KV pages
    oi.Engine(
        trace(CONFIG, max_blocks=256), ckpt, memory=13 << 30, max_seq_len=4096, max_rows=16,
        # state checkpoints for prefix caching: a tuning point (docs/state-checkpoints.md)
        kv=oi.KVManager(state_units=48, checkpoints=oi.StateCheckpoints(per_request=2, spacing=256)),
    ).serve(
        port=port, served_model_name=NAME,
        sampling_defaults={"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    )
