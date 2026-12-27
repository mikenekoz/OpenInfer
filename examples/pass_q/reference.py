"""Synthetic BF16 checkpoint and NumPy implementations of full and sharded GQA."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PassQConfig:
    vocab: int = 64
    heads: int = 4
    kv_heads: int = 2
    head_dim: int = 16
    intermediate: int = 128
    layers: int = 2
    local_block: int = 4
    eps: float = 1e-5
    rope_theta: float = 10000.0

    @property
    def hidden(self) -> int:
        return self.heads * self.head_dim


DEFAULT_PROMPTS: tuple[list[int], ...] = (
    [3, 7, 11, 15, 19, 23, 27, 31],
    [4, 9, 14, 18, 22, 26, 30, 35],
    [5, 10, 16, 21, 25, 29, 34, 39],
    [6, 12, 17, 20, 24, 28, 33, 41],
)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """IEEE-754 float32 -> bfloat16 uint16 bit pattern (round to nearest, ties to even)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    nan_mask = (bits & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    rounding = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    out = ((bits + rounding) >> np.uint32(16)).astype(np.uint16)
    return np.where(nan_mask, np.uint16(0x7FC0), out)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Quantize float32 values to bfloat16 precision and return as float32."""
    bits16 = f32_to_bf16_bits(x)
    bits32 = bits16.astype(np.uint32) << np.uint32(16)
    return bits32.view(np.float32)


def synthetic_weights(cfg: PassQConfig = PassQConfig(), seed: int = 20261227) -> dict[str, np.ndarray]:
    """Generate deterministic BF16-rounded weights (returned as float32 arrays)."""
    rng = np.random.default_rng(seed)

    def rand_w(shape: tuple[int, ...], scale: float = 0.18) -> np.ndarray:
        return bf16_round(rng.normal(0.0, scale, size=shape).astype(np.float32))

    def rand_norm(dim: int) -> np.ndarray:
        return bf16_round((1.0 + rng.uniform(-0.15, 0.15, size=(dim,))).astype(np.float32))

    qkv_rows = (cfg.heads + 2 * cfg.kv_heads) * cfg.head_dim
    weights: dict[str, np.ndarray] = {
        "embed_tokens.weight": rand_w((cfg.vocab, cfg.hidden), 0.35),
        "norm.weight": rand_norm(cfg.hidden),
        "lm_head.weight": rand_w((cfg.vocab, cfg.hidden), 0.35),
    }
    for i in range(cfg.layers):
        p = f"layers.{i}"
        weights[f"{p}.attn_norm.weight"] = rand_norm(cfg.hidden)
        weights[f"{p}.qkv_proj.weight"] = rand_w((qkv_rows, cfg.hidden), 0.22)
        weights[f"{p}.o_proj.weight"] = rand_w((cfg.hidden, cfg.hidden), 0.20)
        weights[f"{p}.mlp_norm.weight"] = rand_norm(cfg.hidden)
        weights[f"{p}.gate_up.weight"] = rand_w((2 * cfg.intermediate, cfg.hidden), 0.18)
        weights[f"{p}.down.weight"] = rand_w((cfg.hidden, cfg.intermediate), 0.18)
    return weights


def write_synthetic_checkpoint(
    directory: str | Path,
    cfg: PassQConfig = PassQConfig(),
    seed: int = 20261227,
) -> dict[str, np.ndarray]:
    """Write `config.json` and `model.safetensors` (BF16) to `directory`; return float32 weights."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = synthetic_weights(cfg, seed=seed)

    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in weights.items():
        raw = f32_to_bf16_bits(arr).tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    with open(out_dir / "model.safetensors", "wb") as f:
        f.write(len(header_bytes).to_bytes(8, "little"))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "vocab_size": cfg.vocab,
                "hidden_size": cfg.hidden,
                "num_attention_heads": cfg.heads,
                "num_key_value_heads": cfg.kv_heads,
                "head_dim": cfg.head_dim,
                "intermediate_size": cfg.intermediate,
                "num_hidden_layers": cfg.layers,
                "rms_norm_eps": cfg.eps,
                "rope_theta": cfg.rope_theta,
            },
            f,
            indent=2,
        )
    return weights


def merge_lse_numpy(outputs: np.ndarray, lses: np.ndarray, *, round_bf16: bool = True) -> np.ndarray:
    """Merge partial attention outputs `[R, M, H, D]` using FP32 LSEs `[R, M, H]`:
    `w = exp(lse - logsumexp(lse))`, weighted sum in FP32, optionally rounded to BF16.
    """
    out_f32 = outputs.astype(np.float32)
    lse_f32 = lses.astype(np.float32)
    max_l = np.max(lse_f32, axis=0, keepdims=True)  # [1, M, H]
    shifted = np.exp(lse_f32 - max_l)
    weights = shifted / shifted.sum(axis=0, keepdims=True)
    merged = np.sum(weights[..., None] * out_f32, axis=0)
    return bf16_round(merged) if round_bf16 else merged


def _rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    rstd = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    return (x32 * rstd * weight.astype(np.float32)).astype(np.float32)


def _apply_rope(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Half-split RoPE on `x [..., heads, dim]` at `positions [...]`."""
    x32 = x.astype(np.float32).copy()
    dim = x32.shape[-1]
    half = dim // 2
    idx = np.arange(half, dtype=np.float32)
    inv_freq = np.float32(1.0) / (np.float32(theta) ** (np.float32(2.0) * idx / np.float32(dim)))
    angles = positions.astype(np.float32)[..., None, None] * inv_freq[None, :]
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    x0 = x32[..., :half]
    x1 = x32[..., half:]
    out = np.empty_like(x32)
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half:] = x1 * cos + x0 * sin
    return out


def owner_rank(batch_id: int, pos: int, size: int = 4) -> int:
    return (int(batch_id) + int(pos)) % size


@dataclass
class ReferenceStepRecord:
    step_index: int
    is_prefill: bool
    next_ids: list[int]
    owner_by_batch_id: dict[int, list[int]]
    kv_writes_per_rank: list[int]
    rank_hidden: list[np.ndarray]


def run_full_attention_reference(
    prompts: list[list[int]],
    decode_steps: int,
    weights: dict[str, np.ndarray],
    cfg: PassQConfig = PassQConfig(),
) -> tuple[list[list[int]], list[np.ndarray]]:
    """Run standard full causal GQA Attention step-by-step in NumPy (1 prefill + `decode_steps` decode steps).

    Returns `(generated_tokens_per_request, full_hidden_per_step)` where `generated_tokens_per_request[b]`
    has `1 + decode_steps` tokens (1 from prefill + `decode_steps` from decode).
    """
    n_req = len(prompts)
    seqs = [list(p) for p in prompts]
    generated = [[] for _ in range(n_req)]
    k_hist = [[np.zeros((0, cfg.kv_heads, cfg.head_dim), dtype=np.float32) for _ in range(n_req)] for _ in range(cfg.layers)]
    v_hist = [[np.zeros((0, cfg.kv_heads, cfg.head_dim), dtype=np.float32) for _ in range(n_req)] for _ in range(cfg.layers)]
    step_hiddens: list[np.ndarray] = []

    q_w = cfg.heads * cfg.head_dim
    kv_w = cfg.kv_heads * cfg.head_dim
    group = cfg.heads // cfg.kv_heads
    scale = np.float32(cfg.head_dim ** -0.5)

    for step in range(1 + decode_steps):
        if step == 0:
            step_tokens = [list(p) for p in seqs]
            step_pos = [np.arange(len(p), dtype=np.int32) for p in seqs]
        else:
            step_tokens = [[s[-1]] for s in seqs]
            step_pos = [np.array([len(s) - 1], dtype=np.int32) for s in seqs]

        h_rows = [weights["embed_tokens.weight"][toks].copy() for toks in step_tokens]

        for layer in range(cfg.layers):
            lp = f"layers.{layer}"
            next_h_rows = []
            for b in range(n_req):
                hb = h_rows[b]  # [L, H]
                pos = step_pos[b]  # [L]
                normed = _rmsnorm(hb, weights[f"{lp}.attn_norm.weight"], cfg.eps)
                proj = normed @ weights[f"{lp}.qkv_proj.weight"].T
                q = _apply_rope(proj[:, :q_w].reshape(-1, cfg.heads, cfg.head_dim), pos, cfg.rope_theta)
                k = _apply_rope(proj[:, q_w : q_w + kv_w].reshape(-1, cfg.kv_heads, cfg.head_dim), pos, cfg.rope_theta)
                v = proj[:, q_w + kv_w :].reshape(-1, cfg.kv_heads, cfg.head_dim)
                q = bf16_round(q)
                k = bf16_round(k)
                v = bf16_round(v)

                k_hist[layer][b] = np.concatenate([k_hist[layer][b], k], axis=0)
                v_hist[layer][b] = np.concatenate([v_hist[layer][b], v], axis=0)
                k_all = k_hist[layer][b]  # [S, Hk, D]
                v_all = v_hist[layer][b]

                attn_out = np.zeros_like(q)
                for ti, q_pos in enumerate(pos):
                    k_vis = k_all[: q_pos + 1]
                    v_vis = v_all[: q_pos + 1]
                    for head in range(cfg.heads):
                        kvh = head // group
                        scores = (k_vis[:, kvh, :] @ q[ti, head, :]) * scale
                        m = np.max(scores)
                        w = np.exp(scores - m)
                        attn_out[ti, head, :] = bf16_round((w @ v_vis[:, kvh, :]) / np.sum(w))

                merged_flat = attn_out.reshape(-1, cfg.hidden)
                hb = bf16_round(hb + merged_flat @ weights[f"{lp}.o_proj.weight"].T)

                mlp_in = _rmsnorm(hb, weights[f"{lp}.mlp_norm.weight"], cfg.eps)
                gu = mlp_in @ weights[f"{lp}.gate_up.weight"].T
                gate, up = gu[:, : cfg.intermediate], gu[:, cfg.intermediate :]
                act = (gate / (1.0 + np.exp(-gate))) * up
                hb = bf16_round(hb + act @ weights[f"{lp}.down.weight"].T)
                next_h_rows.append(hb)
            h_rows = next_h_rows

        step_hiddens.append(np.concatenate(h_rows, axis=0))
        for b in range(n_req):
            last_h = h_rows[b][-1:]
            logits = _rmsnorm(last_h, weights["norm.weight"], cfg.eps) @ weights["lm_head.weight"].T
            next_tok = int(np.argmax(logits[0]))
            generated[b].append(next_tok)
            seqs[b].append(next_tok)

    return generated, step_hiddens


def simulate_pass_q_numpy(
    prompts: list[list[int]],
    batch_ids: list[int],
    decode_steps: int,
    weights: dict[str, np.ndarray],
    cfg: PassQConfig = PassQConfig(),
    size: int = 4,
    *,
    round_partial_bf16: bool = True,
) -> tuple[list[list[int]], list[ReferenceStepRecord]]:
    """Simulate 4-rank sharded Pass-Q in NumPy with rank-local KV caches, partial BF16 outputs,
    FP32 LSEs, AllToAll LSE merge, and rank-local sampling + token gather.
    """
    n_req = len(prompts)
    seqs = [list(p) for p in prompts]
    generated = [[] for _ in range(n_req)]

    # Local KV store: local_k[rank][layer][batch_id] -> list of (pos, k[Hk, D], v[Hk, D])
    local_kv: list[list[dict[int, list[tuple[int, np.ndarray, np.ndarray]]]]] = [
        [{bid: [] for bid in batch_ids} for _ in range(cfg.layers)] for _ in range(size)
    ]
    records: list[ReferenceStepRecord] = []

    q_w = cfg.heads * cfg.head_dim
    kv_w = cfg.kv_heads * cfg.head_dim
    group = cfg.heads // cfg.kv_heads
    scale = np.float32(cfg.head_dim ** -0.5)

    for step in range(1 + decode_steps):
        is_prefill = step == 0
        packed_tokens: list[tuple[int, int, int, int, bool]] = []  # (t, row, bid, tok, is_sample)
        t_cursor = 0
        owner_by_bid: dict[int, list[int]] = {bid: [] for bid in batch_ids}
        for b in range(n_req):
            bid = batch_ids[b]
            toks = seqs[b] if is_prefill else [seqs[b][-1]]
            positions = list(range(len(seqs[b]))) if is_prefill else [len(seqs[b]) - 1]
            for idx, (tok, pos) in enumerate(zip(toks, positions)):
                own = owner_rank(bid, pos, size)
                owner_by_bid[bid].append(own)
                packed_tokens.append((t_cursor, pos, bid, tok, idx == len(toks) - 1))
                t_cursor += 1

        # Select owned tokens per rank
        owned_per_rank = [
            [item for item in packed_tokens if owner_rank(item[2], item[1], size) == r]
            for r in range(size)
        ]
        rank_h = [
            weights["embed_tokens.weight"][[item[3] for item in owned_per_rank[r]]].copy()
            if owned_per_rank[r]
            else np.zeros((0, cfg.hidden), dtype=np.float32)
            for r in range(size)
        ]
        kv_writes = [0] * size

        for layer in range(cfg.layers):
            lp = f"layers.{layer}"
            rank_q: list[np.ndarray] = []
            for r in range(size):
                items = owned_per_rank[r]
                hr = rank_h[r]
                if not items:
                    rank_q.append(np.zeros((0, cfg.heads, cfg.head_dim), dtype=np.float32))
                    continue
                pos_arr = np.array([it[1] for it in items], dtype=np.int32)
                normed = _rmsnorm(hr, weights[f"{lp}.attn_norm.weight"], cfg.eps)
                proj = normed @ weights[f"{lp}.qkv_proj.weight"].T
                q = bf16_round(_apply_rope(proj[:, :q_w].reshape(-1, cfg.heads, cfg.head_dim), pos_arr, cfg.rope_theta))
                k = bf16_round(_apply_rope(proj[:, q_w : q_w + kv_w].reshape(-1, cfg.kv_heads, cfg.head_dim), pos_arr, cfg.rope_theta))
                v = bf16_round(proj[:, q_w + kv_w :].reshape(-1, cfg.kv_heads, cfg.head_dim))
                for m, it in enumerate(items):
                    local_kv[r][layer][it[2]].append((it[1], k[m], v[m]))
                    if layer == 0:
                        kv_writes[r] += 1
                rank_q.append(q)

            # Ring + AllToAll partial attention across all `size` KV shards for each owner rank
            for owner in range(size):
                items = owned_per_rank[owner]
                m_cnt = len(items)
                if m_cnt == 0:
                    continue
                partial_o = np.zeros((size, m_cnt, cfg.heads, cfg.head_dim), dtype=np.float32)
                partial_lse = np.full((size, m_cnt, cfg.heads), -np.inf, dtype=np.float32)
                q_owner = rank_q[owner]
                for shard_rank in range(size):
                    for m, (_, q_pos, bid, _, _) in enumerate(items):
                        entries = [kv for kv in local_kv[shard_rank][layer][bid] if kv[0] <= q_pos]
                        if not entries:
                            continue
                        k_loc = np.stack([e[1] for e in entries], axis=0)
                        v_loc = np.stack([e[2] for e in entries], axis=0)
                        for head in range(cfg.heads):
                            kvh = head // group
                            scores = (k_loc[:, kvh, :] @ q_owner[m, head, :]) * scale
                            mx = float(np.max(scores))
                            ex = np.exp(scores - mx)
                            sm = float(np.sum(ex))
                            raw_part = (ex @ v_loc[:, kvh, :]) / sm
                            partial_o[shard_rank, m, head, :] = (
                                bf16_round(raw_part) if round_partial_bf16 else raw_part
                            )
                            partial_lse[shard_rank, m, head] = np.float32(mx + np.log(sm))

                merged = merge_lse_numpy(partial_o, partial_lse, round_bf16=True)
                hr = bf16_round(rank_h[owner] + merged.reshape(m_cnt, cfg.hidden) @ weights[f"{lp}.o_proj.weight"].T)
                mlp_in = _rmsnorm(hr, weights[f"{lp}.mlp_norm.weight"], cfg.eps)
                gu = mlp_in @ weights[f"{lp}.gate_up.weight"].T
                gate, up = gu[:, : cfg.intermediate], gu[:, cfg.intermediate :]
                act = (gate / (1.0 + np.exp(-gate))) * up
                rank_h[owner] = bf16_round(hr + act @ weights[f"{lp}.down.weight"].T)

        # Deterministic sampling on the owner of each request's sampling token, then gather in batch row order
        sampled_by_bid: dict[int, int] = {}
        for r in range(size):
            for m, (_, _, bid, _, is_sample) in enumerate(owned_per_rank[r]):
                if is_sample:
                    logits = _rmsnorm(rank_h[r][m : m + 1], weights["norm.weight"], cfg.eps) @ weights["lm_head.weight"].T
                    sampled_by_bid[bid] = int(np.argmax(logits[0]))

        next_ids = [sampled_by_bid[batch_ids[b]] for b in range(n_req)]
        for b, tok in enumerate(next_ids):
            generated[b].append(tok)
            seqs[b].append(tok)

        records.append(
            ReferenceStepRecord(
                step_index=step,
                is_prefill=is_prefill,
                next_ids=next_ids,
                owner_by_batch_id=owner_by_bid,
                kv_writes_per_rank=kv_writes,
                rank_hidden=[h.copy() for h in rank_h],
            )
        )

    return generated, records
