// Row indices[b] of x, for each b
#include "../../../../examples/qwen3_5/kernel/common.cuh"

OI_OP("T x[N, H], i32 indices[B] -> T y[B, H]")

namespace oi {
namespace {

constexpr int kThreads = 256;

template <class T>
__global__ void gather_rows_kernel(const T* __restrict__ x, const int32_t* __restrict__ indices,
                                   T* __restrict__ y, int64_t t_rows, int64_t h) {
    const int64_t b = blockIdx.x;
    const int32_t idx = indices[b];
    T* yr = y + b * h;

    // Zero-fill -1 (no-sample row) and any out-of-range index (caller bug; memory-safety guard).
    if (idx < 0 || static_cast<int64_t>(idx) >= t_rows) {
        const T zero = from_f32<T>(0.f);
        for (int64_t i = threadIdx.x; i < h; i += blockDim.x) {
            yr[i] = zero;
        }
        return;
    }

    const T* xr = x + static_cast<int64_t>(idx) * h;
    for (int64_t i = threadIdx.x; i < h; i += blockDim.x) {
        yr[i] = xr[i];
    }
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const oi_tensor_t &x = in[0], &indices = in[1];
    if (numel(out[0]) == 0) return OI_OK;
    return dispatch_float(x.dtype, [&](auto t) {
        using T = decltype(t);
        gather_rows_kernel<T><<<static_cast<unsigned>(indices.shape[0]), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            data<T>(x), data<int32_t>(indices), data<T>(out[0]), x.shape[0], x.shape[1]);
        return launch_status();
    });
}
