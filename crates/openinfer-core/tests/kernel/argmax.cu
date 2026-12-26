// Greedy sampling: the index of each row's largest value. Ties go to the smaller index.
#include "../../../../examples/qwen3_5/kernel/common.cuh"

#include <cfloat>

OI_OP("strided T logits[..., V] -> i32 ids[...]")

namespace oi {
namespace {

constexpr int kThreads = 1024;

struct ArgMax {
    float v;
    int32_t i;
};

__device__ __forceinline__ ArgMax better(ArgMax a, ArgMax b) {
    return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
}

template <class T>
__global__ void argmax_kernel(const T* __restrict__ logits, int32_t* __restrict__ out,
                              int64_t vocab, int64_t stride) {
    const T* row = logits + int64_t(blockIdx.x) * stride;
    ArgMax best{-FLT_MAX, INT32_MAX};
    for (int64_t i = threadIdx.x; i < vocab; i += blockDim.x)
        best = better(best, ArgMax{to_f32(row[i]), static_cast<int32_t>(i)});

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ArgMax other{__shfl_xor_sync(0xffffffffu, best.v, o), __shfl_xor_sync(0xffffffffu, best.i, o)};
        best = better(best, other);
    }

    __shared__ ArgMax smem[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = (lane < (blockDim.x >> 5)) ? smem[lane] : ArgMax{-FLT_MAX, INT32_MAX};
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ArgMax other{__shfl_xor_sync(0xffffffffu, best.v, o),
                         __shfl_xor_sync(0xffffffffu, best.i, o)};
            best = better(best, other);
        }
        if (lane == 0) out[blockIdx.x] = best.i;
    }
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const oi_tensor_t& logits = in[0];
    const int64_t n = logits.shape[0], vocab = logits.shape[1];
    if (n == 0) return OI_OK;
    if (logits.ndim != 2 || vocab == 0 || vocab > INT32_MAX) return OI_ERR_INVALID_ARG;
    return dispatch_float(logits.dtype, [&](auto t) {
        using T = decltype(t);
        argmax_kernel<T><<<static_cast<unsigned>(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            data<T>(logits), data<int32_t>(out[0]), vocab, logits.stride[0]);
        return launch_status();
    });
}
