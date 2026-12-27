// Rank-local SwiGLU MLP with pre-RMSNorm and residual addition.
#include "common.cuh"

OI_OP("bf16 h[M, H], bf16 norm[H], bf16 gate_up[2 * I, H], bf16 down[H, I] -> bf16 out[M, H]")
OI_ATTRS {
    float eps;
};

namespace {

constexpr int kMaxHidden = 512;
constexpr int kMaxInter = 1024;

__global__ void mlp_kernel(const pass_q::bf16* h, const pass_q::bf16* norm, const pass_q::bf16* gate_up,
                           const pass_q::bf16* down, pass_q::bf16* out, int32_t hidden, int32_t inter, float eps) {
    using namespace pass_q;
    __shared__ float normed[kMaxHidden];
    __shared__ float act[kMaxInter];
    __shared__ float rstd;

    const int32_t m = blockIdx.x;
    const int32_t tid = threadIdx.x;

    if (tid == 0) {
        float ss = 0.f;
        for (int32_t d = 0; d < hidden; ++d) {
            const float v = to_f32(h[m * hidden + d]);
            ss += v * v;
        }
        rstd = rsqrtf(ss / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    for (int32_t d = tid; d < hidden; d += blockDim.x) {
        normed[d] = to_f32(h[m * hidden + d]) * rstd * to_f32(norm[d]);
    }
    __syncthreads();

    for (int32_t i = tid; i < inter; i += blockDim.x) {
        float g = 0.f, u = 0.f;
        const bf16* wg = gate_up + i * hidden;
        const bf16* wu = gate_up + (inter + i) * hidden;
        for (int32_t d = 0; d < hidden; ++d) {
            g += normed[d] * to_f32(wg[d]);
            u += normed[d] * to_f32(wu[d]);
        }
        const float silu = g / (1.f + expf(-g));
        act[i] = silu * u;
    }
    __syncthreads();

    for (int32_t d = tid; d < hidden; d += blockDim.x) {
        float acc = to_f32(h[m * hidden + d]);
        const bf16* wd = down + d * inter;
        for (int32_t i = 0; i < inter; ++i) {
            acc += act[i] * to_f32(wd[i]);
        }
        out[m * hidden + d] = from_f32(acc);
    }
}

}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const int32_t slots = static_cast<int32_t>(in[0].shape[0]);
    const int32_t hidden = static_cast<int32_t>(in[0].shape[1]);
    const int32_t inter = static_cast<int32_t>(in[3].shape[1]);
    if (hidden > kMaxHidden || inter > kMaxInter) return OI_ERR_INVALID_ARG;
    if (slots == 0) return OI_OK;
    mlp_kernel<<<static_cast<unsigned>(slots), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        data<bf16>(in[0]), data<bf16>(in[1]), data<bf16>(in[2]), data<bf16>(in[3]), data<bf16>(out[0]), hidden, inter,
        a.eps);
    return launch_status();
}
