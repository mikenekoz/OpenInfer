// shared_gate_mul (sigmoid-gated scaling of shared-expert output per token)
//   inputs:  shared [T, H] bf16, h [T, H] bf16, w [1, H] bf16 (contiguous; H % 8 == 0)
//   outputs: out [T, H] bf16 (contiguous)
//   attrs:   none
//
// Execution model: one block per token, vectorized 16-byte (8 x bf16) loads/stores.
// Computes dot_t = sum_h float(h[t, h]) * float(w[0, h]) via fixed-order block_sum,
// g_t = 1 / (1 + expf(-dot_t)), and out[t, h] = bf16_rn(g_t * float(shared[t, h])).
#include <cmath>
#include <cstdint>

#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

struct alignas(16) Bf16x8 {
    __nv_bfloat16 v[8];  // 8 contiguous bf16 elements (16-byte aligned vector)
};
static_assert(sizeof(Bf16x8) == 16 && alignof(Bf16x8) == 16, "Bf16x8 must be 16 bytes");

inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

__global__ void shared_gate_mul_kernel(const Bf16x8* __restrict__ shared,
                                       const Bf16x8* __restrict__ h,
                                       const Bf16x8* __restrict__ w,
                                       Bf16x8* __restrict__ out,
                                       int64_t vec_h) {
    const int64_t t = blockIdx.x;
    const Bf16x8* shared_row = shared + t * vec_h;
    const Bf16x8* h_row = h + t * vec_h;
    Bf16x8* out_row = out + t * vec_h;

    float local_sum = 0.0f;
    for (int64_t v = threadIdx.x; v < vec_h; v += blockDim.x) {
        const Bf16x8 hv = h_row[v];
        const Bf16x8 wv = w[v];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_sum = fmaf(__bfloat162float(hv.v[i]), __bfloat162float(wv.v[i]), local_sum);
        }
    }

    const float dot = block_sum(local_sum);
    const float g = 1.0f / (1.0f + expf(-dot));

    for (int64_t v = threadIdx.x; v < vec_h; v += blockDim.x) {
        const Bf16x8 sv = shared_row[v];
        Bf16x8 ov;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov.v[i] = __float2bfloat16_rn(g * __bfloat162float(sv.v[i]));
        }
        out_row[v] = ov;
    }
}

int32_t run_shared_gate_mul(const oi_tensor_t* in, int32_t n_in,
                            oi_tensor_t* out, int32_t n_out,
                            size_t attrs_len, cudaStream_t stream) {
    if (n_in != 3 || n_out != 1 || attrs_len != 0) {
        return OI_ERR_INVALID_ARG;
    }
    if (!dtypes_are(in, 3, OI_DTYPE_BF16) || !dtypes_are(out, 1, OI_DTYPE_BF16)) {
        return OI_ERR_INVALID_ARG;
    }
    const oi_tensor_t &shared = in[0], &h = in[1], &w = in[2], &out_t = out[0];
    if (shared.ndim != 2 || h.ndim != 2 || w.ndim != 2 || out_t.ndim != 2) {
        return OI_ERR_INVALID_ARG;
    }

    const int64_t T = shared.shape[0];
    const int64_t H = shared.shape[1];
    if (T < 0 || H <= 0 || (H % 8) != 0) {
        return OI_ERR_INVALID_ARG;
    }
    if (h.shape[0] != T || h.shape[1] != H ||
        w.shape[0] != 1 || w.shape[1] != H ||
        out_t.shape[0] != T || out_t.shape[1] != H) {
        return OI_ERR_INVALID_ARG;
    }
    if (!is_contiguous(shared) || !is_contiguous(h) || !is_contiguous(w) ||
        !is_contiguous(out_t)) {
        return OI_ERR_INVALID_ARG;
    }
    if (T == 0) return OI_OK;
    if (!aligned16(shared.data) || !aligned16(h.data) || !aligned16(w.data) ||
        !aligned16(out_t.data)) {
        return OI_ERR_INVALID_ARG;
    }

    shared_gate_mul_kernel<<<static_cast<unsigned>(T), kThreads, 0, stream>>>(
        static_cast<const Bf16x8*>(shared.data),
        static_cast<const Bf16x8*>(h.data),
        static_cast<const Bf16x8*>(w.data),
        static_cast<Bf16x8*>(out_t.data),
        H / 8);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*,
                         const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out,
                         const void*, size_t attrs_len,
                         void*, size_t,
                         void* stream) {
    return oi::run_shared_gate_mul(in, n_in, out, n_out, attrs_len,
                                   static_cast<cudaStream_t>(stream));
}
