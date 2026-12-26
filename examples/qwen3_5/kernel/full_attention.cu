// The first half of a full-attention layer: causal attention over a paged KV cache, with a norm per head of
// the queries and keys, a rotary embedding of part of each head, and a sigmoid gate on what comes out.
//
//   x = rmsnorm(h, norm);  q, gate, k, v = x proj^T
//   q, k = rope(rmsnorm(q, q_norm), positions), rope(rmsnorm(k, k_norm), positions);  k, v into the cache at `slots`
//   y = (attention(q, cache) * sigmoid(gate)) o^T + h
//
// `proj` has, for each head, its query's rows and then its gate's; after all heads the keys' rows, then the
// values'. A cache unit is a `block` of tokens: row n goes to slot slots[n] = unit * block + offset, a negative
// slot is a padding row. Which rows see which positions, and in what order attention sums, is said in
// paged_attention.cuh. `positions` are [N] or, on the three mRoPE axes, [3, N]. `residual` 0 leaves out h.
#include "attention_inputs.cuh"
#include "common.cuh"
#include "gemm.cuh"
#include "paged_attention.cuh"

OI_OP("bf16 h[N, H], bf16 norm[H], bf16 proj[2 * (heads + kv_heads) * D, H], bf16 q_norm[D], bf16 k_norm[D],"
      "bf16 o[H, heads * D], i32 positions[..., N], i32 pages[B, M], i32 offsets[B + 1], i32 kv_lens[B], i32 slots[N]"
      " -> bf16 y[N, H] over h, cache bf16 k[block, kv_heads, D], cache bf16 v[block, kv_heads, D]")
OI_ATTRS {
    int32_t heads, kv_heads, block;
    float eps, theta;
    int32_t rotary_dim, mrope_section[3], mrope_interleaved;
    int32_t residual;
};

namespace oi {
namespace {

AttentionSizes sizes_of(const oi_tensor_t* in, const oi_attrs& a) {
    return AttentionSizes(in[0].shape[0], in[0].shape[1], a.heads, a.kv_heads, in[3].shape[0]);
}

// Where the intermediate results are in the workspace; nullptr to learn how large it has to be.
AttentionWorkspace layout(const oi_tensor_t* in, const oi_attrs& a, void* workspace) {
    const AttentionSizes n = sizes_of(in, a);
    const int64_t longest = in[7].shape[1] * a.block;  // tokens that a row of `pages` has room for
    return AttentionWorkspace(workspace, n, true, paged_attention_workspace(n.rows, n.heads, n.dim, longest));
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void* attrs, size_t) {
    return oi::layout(in, *static_cast<const oi_attrs*>(attrs), nullptr).bytes;
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const AttentionSizes n = sizes_of(in, a);
    const RotaryEmbedding rope{a.rotary_dim, {a.mrope_section[0], a.mrope_section[1], a.mrope_section[2]},
                               a.theta, a.mrope_interleaved != 0};
    if (a.block <= 0 || !valid_attention_inputs(in[6], n, rope)) return OI_ERR_INVALID_ARG;
    if (!n.rows) return OI_OK;

    const AttentionWorkspace ws = layout(in, a, workspace);
    auto s = static_cast<cudaStream_t>(stream);
    KvCache cache{data<bf16>(out[1]), data<bf16>(out[2]), out[1].shape[0], a.block,
                  out[1].stride[0], out[2].stride[0]};
    const int32_t status = run_attention_inputs(in[0], in[6], in[10], in[1], in[2], in[3], in[4],
        ws.q, ws.gate, nullptr, cache, n, rope, a.eps, ws.normalized, ws.projected, s);
    if (status != OI_OK) return status;

    oi_tensor_t attention_in[6] = {
        tensor_view(in[0], ws.q, n.rows, n.heads, n.dim), out[1], out[2], in[7], in[8], in[9]};
    oi_tensor_t attention_out[1] = {tensor_view(in[0], ws.attended, n.rows, n.heads, n.dim)};
    const int32_t attention_status = run_paged_attention<bf16>(
        attention_in, attention_out, 1.f / sqrtf(static_cast<float>(n.dim)), ws.paged, ws.paged_bytes, s);
    if (attention_status != OI_OK) return attention_status;

    const int32_t gate_status = launch_attention_gate(ws.attended, ws.gate, ws.gated, n.rows * n.query_width, s);
    if (gate_status != OI_OK) return gate_status;
    gemm(ws.gated, data<bf16>(in[5]), data<bf16>(out[0]), n.rows, n.hidden, n.query_width, s,
         a.residual ? data<bf16>(in[0]) : nullptr);
    return launch_status();
}
