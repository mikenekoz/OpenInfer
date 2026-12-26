// The first half of a Gated DeltaNet layer: attention that is linear in the number of tokens, with a state per
// sequence instead of a cache of keys and values.
//
//   x = rmsnorm(h, norm);  q, k, v, z, a, b = x proj^T
//   q, k, v = silu(causal depthwise conv of them, its last K - 1 inputs kept in `conv_state`)
//   g = -exp(a_log) softplus(a + dt_bias);  beta = sigmoid(b)
//   r = gated_delta_rule(l2norm(q), l2norm(k), v, g, beta, `state`) (see gated_delta_rule.cuh)
//   y = (rmsnorm(r, o_norm) * silu(z)) o^T + h
//
// `proj` has the rows of q [k_heads * Dk], k, v [v_heads * Dv], z (like v), a and b [v_heads]. Sequence s has the
// rows offsets[s] .. offsets[s + 1]; its states are read from unit in_slots[s] (negative: zeros), written to
// out_slots[s] after its last row, and also to ckpt_slots[n] after row n; negative slots are not written.
// The last norm's weight, unlike the first's, is not stored less 1. `residual` 0 leaves out h.
#include "common.cuh"
#include "gated_delta_rule.cuh"
#include "gemm.cuh"
#include "rmsnorm.cuh"

OI_OP("bf16 h[N, H], bf16 norm[H], bf16 proj[2 * k_heads * Dk + 2 * v_heads * Dv + 2 * v_heads, H],"
      "bf16 conv[2 * k_heads * Dk + v_heads * Dv, K], f32 a_log[v_heads], f32 dt_bias[v_heads], f32 o_norm[Dv],"
      "bf16 o[H, v_heads * Dv], i32 offsets[B + 1], i32 seq_lens[B], i32 in_slots[B], i32 out_slots[B],"
      "i32 ckpt_slots[N]"
      " -> bf16 y[N, H] over h, cache bf16 conv_state[K - 1, 2 * k_heads * Dk + v_heads * Dv],"
      "cache f32 state[v_heads, Dk, Dv]")
OI_ATTRS {
    int32_t k_heads, v_heads;
    float eps;
    int32_t residual;
};

namespace oi {
namespace {

constexpr int kConvWidth = 4;

struct GatedDeltaNet {
    int M, H, P, C, V;

    explicit GatedDeltaNet(const oi_tensor_t* in)
        : M(in[0].shape[0]), H(in[0].shape[1]), P(in[2].shape[0]), C(in[3].shape[0]), V(in[7].shape[1]) {}
};

// Depthwise causal convolution and SiLU on the first C columns (q, k, v) of the projection.
// One thread keeps a channel's last three raw inputs, so both the projection and the state can be updated in place.
__global__ void gdn_conv(bf16* proj, const bf16* w, int C, int P, DeltaStep step, bf16* state, int64_t stride) {
    const int b = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int begin = step.offsets[b], end = step.offsets[b + 1];
    if (begin == end) return;

    const int in = step.in_slots[b];
    float history[kConvWidth];
    for (int i = 0; i < kConvWidth - 1; ++i)
        history[i] = step.valid(in) ? to_f32(state[int64_t(in) * stride + i * C + c]) : 0.f;
    const auto save = [&](int slot) {
        if (!step.valid(slot)) return;
        for (int i = 0; i < kConvWidth - 1; ++i)
            state[int64_t(slot) * stride + i * C + c] = from_f32<bf16>(history[i]);
    };

    for (int t = begin; t < end; ++t) {
        history[kConvWidth - 1] = to_f32(proj[t * P + c]);
        float acc = 0.f;
        for (int i = 0; i < kConvWidth; ++i) acc += to_f32(w[c * kConvWidth + i]) * history[i];
        proj[t * P + c] = from_f32<bf16>(acc / (1.f + expf(-acc)));
        for (int i = 0; i < kConvWidth - 1; ++i) history[i] = history[i + 1];
        save(step.ckpt_slots[t]);
    }
    save(step.out_slots[b]);
}

// Normalize each value head, round to bf16, then apply its weight and SiLU gate.
// r is packed [M, Hv, Dv], but z is a slice of the projection with P elements between tokens.
__global__ void gdn_gated_norm(bf16* r, const bf16* z, const float* w, int P, float eps) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    r += (t * gridDim.x + h) * Dv;
    z += t * P + h * Dv;
    const float x = to_f32(r[i]), gate = to_f32(z[i]);
    const float inv = rsqrtf(block_sum(x * x) / Dv + eps);
    const float n = to_f32(from_f32<bf16>(x * inv));
    r[i] = from_f32<bf16>(n * w[i] * (gate / (1.f + expf(-gate))));
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void*, size_t) {
    const oi::GatedDeltaNet p(in);
    return size_t(p.M) * (p.P + (p.H > p.V ? p.H : p.V)) * sizeof(oi::bf16);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const auto [M, H, P, C, V] = GatedDeltaNet(in);
    const int Hk = a.k_heads, Hv = a.v_heads, B = in[9].shape[0];
    if (H % 64 || P % 16 || V % 64) return OI_ERR_INVALID_ARG;
    if (in[3].shape[1] != kConvWidth || out[2].shape[2] != Dk || out[2].shape[3] != Dv || Hk <= 0 || Hv % Hk)
        return OI_ERR_INVALID_ARG;
    if (!M || !B || !Hv) return OI_OK;

    auto s = static_cast<cudaStream_t>(stream);
    const bf16* h = data<bf16>(in[0]);
    bf16* proj = static_cast<bf16*>(workspace);
    bf16* x = proj + size_t(M) * P;
    bf16* r = x;  // The projection is the last reader of x.
    const bf16* z = proj + C;
    DeltaStep step{data<int32_t>(in[8]), data<int32_t>(in[9]), data<int32_t>(in[10]), data<int32_t>(in[11]),
                   data<int32_t>(in[12]), int(out[2].shape[0])};
    DeltaRule rule{Hk, Hv, P, out[2].stride[0], proj, proj + Hk * Dk, proj + 2 * Hk * Dk, z + V,
                   data<float>(in[4]), data<float>(in[5]), r, data<float>(out[2])};

    rmsnorm(h, data<bf16>(in[1]), x, M, H, a.eps, s);
    gemm(x, data<bf16>(in[2]), proj, M, P, H, s);
    gdn_conv<<<dim3((C + 255) / 256, B), 256, 0, s>>>(
        proj, data<bf16>(in[3]), C, P, step, data<bf16>(out[1]), out[1].stride[0]);

    const dim3 grid(Dv / kTileV, Hv, B);
    if (M == B) {
        gated_delta_rule_kernel<<<grid, kTileV, size_t(Dk * (kTileV + 2)) * sizeof(float), s>>>(rule, step);
    } else {
        gated_delta_rule_chunked_kernel<<<grid, kChunkThreads, 0, s>>>(rule, step);
    }
    gdn_gated_norm<<<dim3(Hv, M), Dv, 0, s>>>(r, z, data<float>(in[6]), P, a.eps);
    gemm(r, data<bf16>(in[7]), data<bf16>(out[0]), M, H, V, s, a.residual ? h : nullptr);
    return launch_status();
}
