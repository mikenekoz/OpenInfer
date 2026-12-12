// moe_route (bf16 logits -> i32 ids, f32 weights)
//   inputs:  logits [T, E] bf16 (contiguous)
//   outputs: ids [T, K] i32, weights [T, K] f32 (contiguous)
//   attrs:   struct MoeRouteAttrs { int32_t top_k; } (1 <= K <= 32, K <= E <= 1024)
//
// Execution model: one warp per token, each lane holding ceil(E/32) entries in registers.
// Softmax probabilities are computed in f32 before top-K selection so ties after f32 rounding
// break deterministically by smaller expert id (matching HuggingFace routing parity).
#include <cmath>
#include <cstdint>
#include <cstring>

#include "common.cuh"

namespace oi {
namespace {

struct MoeRouteAttrs {
    int32_t top_k;  // number of experts selected per token (1 <= K <= 32)
};

constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarpsPerBlock * 32;

__device__ __forceinline__ float neg_inf_f() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float sanitize_logit(float x) {
    // IEEE-754 NaN has exponent 0xFF and nonzero mantissa; map NaN to -inf per contract.
    return ((__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u) ? neg_inf_f() : x;
}

template <int kPerLane>
__global__ void moe_route_kernel(const __nv_bfloat16* __restrict__ logits,
                                 int32_t* __restrict__ ids,
                                 float* __restrict__ weights,
                                 int64_t T, int32_t E, int32_t K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t t = int64_t(blockIdx.x) * kWarpsPerBlock + warp;
    if (t >= T) return;

    const __nv_bfloat16* row = logits + t * E;
    int32_t* out_ids = ids + t * K;
    float* out_weights = weights + t * K;

    const float ninf = neg_inf_f();
    float x[kPerLane];
    float m = ninf;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int32_t e = lane + i * 32;
        const float v = (e < E) ? sanitize_logit(__bfloat162float(row[e])) : ninf;
        x[i] = v;
        if (v > m) m = v;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, m, off);
        if (other > m) m = other;
    }

    if (m == ninf) {
        if (lane < K) {
            out_ids[lane] = lane;
            out_weights[lane] = 1.0f / static_cast<float>(K);
        }
        return;
    }

    // Out-of-range and already-selected slots store -2.0f (< initial best_p = -1.0f),
    // ensuring valid probabilities (>= 0.0f) always win without extra mask checks.
    float p[kPerLane];
    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int32_t e = lane + i * 32;
        if (e < E) {
            // Avoid (+inf) - (+inf) = NaN when +inf appears in logits.
            const float ev = (x[i] == m) ? 1.0f : expf(x[i] - m);
            p[i] = ev;
            local_sum += ev;
        } else {
            p[i] = -2.0f;
        }
    }

    const float denom = warp_sum(local_sum);
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        if (lane + i * 32 < E) {
            p[i] = p[i] / denom;
        }
    }

    // Select K largest probabilities in descending order (ties -> smaller expert id) and
    // accumulate their sum in exact slot order k = 0..K-1.
    float sel_sum = 0.0f;
    int32_t my_id = 0;
    float my_p = 0.0f;
    for (int32_t k = 0; k < K; ++k) {
        float best_p = -1.0f;
        int32_t best_e = E;
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int32_t e = lane + i * 32;
            const float v = p[i];
            if (v > best_p || (v == best_p && e < best_e)) {
                best_p = v;
                best_e = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (op > best_p || (op == best_p && oe < best_e)) {
                best_p = op;
                best_e = oe;
            }
        }

        sel_sum += best_p;
        if (lane == k) {
            my_id = best_e;
            my_p = best_p;
        }
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if (lane + i * 32 == best_e) {
                p[i] = -2.0f;
            }
        }
    }

    if (lane < K) {
        out_ids[lane] = my_id;
        out_weights[lane] = my_p / sel_sum;
    }
}

int32_t run_moe_route(const oi_tensor_t* in, int32_t n_in,
                      oi_tensor_t* out, int32_t n_out,
                      const void* attrs, size_t attrs_len,
                      cudaStream_t stream) {
    if (n_in != 1 || n_out != 2 || attrs == nullptr || attrs_len != sizeof(MoeRouteAttrs)) {
        return OI_ERR_INVALID_ARG;
    }
    MoeRouteAttrs a{};
    std::memcpy(&a, attrs, sizeof(a));

    const oi_tensor_t &logits = in[0], &ids = out[0], &weights = out[1];
    if (logits.dtype != OI_DTYPE_BF16 || ids.dtype != OI_DTYPE_I32 ||
        weights.dtype != OI_DTYPE_F32) {
        return OI_ERR_INVALID_ARG;
    }
    if (logits.ndim != 2 || ids.ndim != 2 || weights.ndim != 2) {
        return OI_ERR_INVALID_ARG;
    }

    const int64_t T = logits.shape[0];
    const int64_t E = logits.shape[1];
    const int32_t K = a.top_k;
    if (T < 0 || K < 1 || K > 32 || E < K || E > 1024) {
        return OI_ERR_INVALID_ARG;
    }
    if (ids.shape[0] != T || ids.shape[1] != K ||
        weights.shape[0] != T || weights.shape[1] != K) {
        return OI_ERR_INVALID_ARG;
    }
    if (!is_contiguous(logits) || !is_contiguous(ids) || !is_contiguous(weights)) {
        return OI_ERR_INVALID_ARG;
    }
    if (T == 0) return OI_OK;

    const unsigned blocks = static_cast<unsigned>((T + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const auto* logits_ptr = static_cast<const __nv_bfloat16*>(logits.data);
    auto* ids_ptr = static_cast<int32_t*>(ids.data);
    auto* weights_ptr = static_cast<float*>(weights.data);
    const auto E32 = static_cast<int32_t>(E);

    if (E32 <= 32) {
        moe_route_kernel<1><<<blocks, kThreads, 0, stream>>>(logits_ptr, ids_ptr, weights_ptr, T, E32, K);
    } else if (E32 <= 128) {
        moe_route_kernel<4><<<blocks, kThreads, 0, stream>>>(logits_ptr, ids_ptr, weights_ptr, T, E32, K);
    } else if (E32 <= 256) {
        moe_route_kernel<8><<<blocks, kThreads, 0, stream>>>(logits_ptr, ids_ptr, weights_ptr, T, E32, K);
    } else if (E32 <= 512) {
        moe_route_kernel<16><<<blocks, kThreads, 0, stream>>>(logits_ptr, ids_ptr, weights_ptr, T, E32, K);
    } else {
        moe_route_kernel<32><<<blocks, kThreads, 0, stream>>>(logits_ptr, ids_ptr, weights_ptr, T, E32, K);
    }
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*,
                         const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out,
                         const void* attrs, size_t attrs_len,
                         void*, size_t,
                         void* stream) {
    return oi::run_moe_route(in, n_in, out, n_out, attrs, attrs_len,
                             static_cast<cudaStream_t>(stream));
}
