// What attention of a layer starts from: x = rmsnorm(h, norm); q, gate, k, v = x proj^T; q and k with their norms
// and the rotary embedding; k and v into the cache at `slots`. All as in full_attention.cu. `state` is that of
// queries that have seen no keys yet (see attend.cu): zeros, and -infinity in its last column.
#include "../../qwen3_5/kernel/attention_inputs.cuh"
#include "../../qwen3_5/kernel/common.cuh"
#include "../../qwen3_5/kernel/gemm.cuh"

OI_OP("bf16 h[N, H], bf16 norm[H], bf16 proj[2 * heads * D + 2 * Hk * D, H], bf16 q_norm[D], bf16 k_norm[D],"
      "i32 positions[..., N], i32 slots[N] -> bf16 q[N, heads, D], bf16 gate[N, heads, D], f32 state[N, heads, D + 2],"
      "cache bf16 k[S, Hk, D], cache bf16 v[S, Hk, D]")
OI_ATTRS {
    int32_t heads;
    float eps, theta;
    int32_t rotary_dim, mrope_section[3], mrope_interleaved;
};

namespace oi {
namespace {

AttentionSizes sizes_of(const oi_tensor_t* in, const oi_attrs& a) {
    const int64_t dim = in[3].shape[0], heads = in[2].shape[0] / dim / 2;  // of queries, and of keys
    return AttentionSizes(in[0].shape[0], in[0].shape[1], a.heads, heads - a.heads, dim);
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void* attrs, size_t) {
    const oi::AttentionSizes n = oi::sizes_of(in, *static_cast<const oi_attrs*>(attrs));
    return oi::AttentionWorkspace(nullptr, n, false, 0).bytes;
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const AttentionSizes n = sizes_of(in, a);
    const RotaryEmbedding rope{a.rotary_dim, {a.mrope_section[0], a.mrope_section[1], a.mrope_section[2]},
                               a.theta, a.mrope_interleaved != 0};
    if (!valid_attention_inputs(in[5], n, rope)) return OI_ERR_INVALID_ARG;
    if (!n.rows) return OI_OK;
    const AttentionWorkspace ws(workspace, n, false, 0);
    const oi_tensor_t& kc = out[3];
    const oi_tensor_t& vc = out[4];
    KvCache cache{data<bf16>(kc), data<bf16>(vc), kc.shape[0], kc.shape[1], kc.stride[0], vc.stride[0]};
    return run_attention_inputs(in[0], in[5], in[6], in[1], in[2], in[3], in[4],
        data<bf16>(out[0]), data<bf16>(out[1]), data<float>(out[2]), cache, n, rope, a.eps,
        ws.normalized, ws.projected, static_cast<cudaStream_t>(stream));
}
