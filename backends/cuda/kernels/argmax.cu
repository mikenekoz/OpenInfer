// argmax_{dt}: greedy sampling
//   inputs: logits [n, vocab]     outputs: ids [n] (i32)
//   Ties go to the smaller index.
#include "common.cuh"

#include <cfloat>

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
                              int64_t vocab) {
    const T* row = logits + int64_t(blockIdx.x) * vocab;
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

template <class T>
int32_t run_argmax(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                   int32_t n_out, const void*, size_t, void*, size_t, void* stream) {
    if (n_in != 1 || n_out != 1) return OI_ERR_INVALID_ARG;
    const oi_tensor_t &logits = in[0], &ids = out[0];
    if (logits.ndim != 2 || !is_contiguous(logits) || !is_contiguous(ids) ||
        numel(ids) != logits.shape[0])
        return OI_ERR_INVALID_ARG;
    const int64_t n = logits.shape[0], vocab = logits.shape[1];
    if (n == 0) return OI_OK;
    if (vocab <= 0 || vocab > INT32_MAX) return OI_ERR_INVALID_ARG;
    argmax_kernel<T><<<static_cast<unsigned>(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T*>(logits.data), static_cast<int32_t*>(ids.data), vocab);
    return launch_status();
}

}  // namespace

void register_argmax(Registry& r) {
#define OI_REG(T, S)                                                          \
    r.push_back(make_entry<DTypes<DTypeOf<T>::value>, DTypes<OI_DTYPE_I32>>( \
        "argmax_" #S, "argmax", run_argmax<T>));
    OI_FOR_EACH_FLOAT(OI_REG)
#undef OI_REG
}

}  // namespace oi
