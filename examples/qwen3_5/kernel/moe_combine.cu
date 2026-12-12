// moe_combine (weighted gather-reduction of expert outputs per token)
//   inputs:  y [R, H] bf16, inv [T, K] i32, weights [T, K] f32 (contiguous; R >= T*K, H % 8 == 0)
//   outputs: out [T, H] bf16 (contiguous)
//   attrs:   none
//
// Execution model: one block per token, vectorized 16-byte (8 x bf16) loads/stores over H.
// Accumulates acc = fmaf(weights[t, k], float(y[inv[t, k], h]), acc) in exact k = 0..K-1 order
// from acc = 0.0f so GPU results match a CPU fmaf reference bit-for-bit.
#include <climits>
#include <cmath>
#include <cstdint>

#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;
constexpr int kCacheK = 64;

struct alignas(16) Bf16x8 {
    __nv_bfloat16 v[8];  // 8 contiguous bf16 elements (16-byte aligned vector)
};
static_assert(sizeof(Bf16x8) == 16 && alignof(Bf16x8) == 16, "Bf16x8 must be 16 bytes");

inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

__global__ void moe_combine_kernel(const Bf16x8* __restrict__ y,
                                   const int32_t* __restrict__ inv,
                                   const float* __restrict__ weights,
                                   Bf16x8* __restrict__ out,
                                   int64_t K, int64_t vec_h) {
    __shared__ int32_t s_inv[kCacheK];
    __shared__ float s_w[kCacheK];

    const int64_t t = blockIdx.x;
    const int32_t* inv_row = inv + t * K;
    const float* w_row = weights + t * K;
    const int64_t cached = K < kCacheK ? K : kCacheK;
    if (threadIdx.x < cached) {
        s_inv[threadIdx.x] = inv_row[threadIdx.x];
        s_w[threadIdx.x] = w_row[threadIdx.x];
    }
    __syncthreads();

    Bf16x8* out_row = out + t * vec_h;
    for (int64_t v = threadIdx.x; v < vec_h; v += blockDim.x) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int64_t k = 0; k < K; ++k) {
            const int64_t row = (k < kCacheK) ? s_inv[k] : inv_row[k];
            const float w = (k < kCacheK) ? s_w[k] : w_row[k];
            const Bf16x8 raw = y[row * vec_h + v];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = fmaf(w, __bfloat162float(raw.v[i]), acc[i]);
            }
        }

        Bf16x8 packed;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            packed.v[i] = __float2bfloat16_rn(acc[i]);
        }
        out_row[v] = packed;
    }
}

int32_t run_moe_combine(const oi_tensor_t* in, int32_t n_in,
                        oi_tensor_t* out, int32_t n_out,
                        size_t attrs_len, cudaStream_t stream) {
    if (n_in != 3 || n_out != 1 || attrs_len != 0) {
        return OI_ERR_INVALID_ARG;
    }
    const oi_tensor_t &y = in[0], &inv = in[1], &weights = in[2], &out_t = out[0];
    if (y.dtype != OI_DTYPE_BF16 || inv.dtype != OI_DTYPE_I32 ||
        weights.dtype != OI_DTYPE_F32 || out_t.dtype != OI_DTYPE_BF16) {
        return OI_ERR_INVALID_ARG;
    }
    if (y.ndim != 2 || inv.ndim != 2 || weights.ndim != 2 || out_t.ndim != 2) {
        return OI_ERR_INVALID_ARG;
    }

    const int64_t R = y.shape[0];
    const int64_t H = y.shape[1];
    const int64_t T = inv.shape[0];
    const int64_t K = inv.shape[1];
    if (T < 0 || K <= 0 || R < 0 || H <= 0 || (H % 8) != 0) {
        return OI_ERR_INVALID_ARG;
    }
    if (T > 0 && (K > INT64_MAX / T || R < T * K)) {
        return OI_ERR_INVALID_ARG;
    }
    if (weights.shape[0] != T || weights.shape[1] != K ||
        out_t.shape[0] != T || out_t.shape[1] != H) {
        return OI_ERR_INVALID_ARG;
    }
    if (!is_contiguous(y) || !is_contiguous(inv) || !is_contiguous(weights) ||
        !is_contiguous(out_t)) {
        return OI_ERR_INVALID_ARG;
    }
    if (T == 0) return OI_OK;
    if (!aligned16(y.data) || !aligned16(out_t.data)) {
        return OI_ERR_INVALID_ARG;
    }

    moe_combine_kernel<<<static_cast<unsigned>(T), kThreads, 0, stream>>>(
        static_cast<const Bf16x8*>(y.data),
        static_cast<const int32_t*>(inv.data),
        static_cast<const float*>(weights.data),
        static_cast<Bf16x8*>(out_t.data),
        K, H / 8);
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
    return oi::run_moe_combine(in, n_in, out, n_out, attrs_len,
                               static_cast<cudaStream_t>(stream));
}
