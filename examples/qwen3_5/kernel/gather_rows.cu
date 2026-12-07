// gather_rows (f32, f16, bf16)
//   inputs: x [T, H] (float), indices [B] (i32)   outputs: y [B, H] (same dtype as x)
//   attrs: none
#include "common.cuh"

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

template <class T>
int32_t run_gather_rows(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                        int32_t n_out, const void*, size_t attrs_len, void*, size_t,
                        void* stream) {
    if (n_in != 2 || n_out != 1 || attrs_len != 0 || in[0].dtype != DTypeOf<T>::value ||
        in[1].dtype != DTypeOf<int32_t>::value || out[0].dtype != DTypeOf<T>::value)
        return OI_ERR_INVALID_ARG;

    const oi_tensor_t &x = in[0], &indices = in[1], &y = out[0];
    if (x.ndim != 2 || indices.ndim != 1 || y.ndim != 2) return OI_ERR_INVALID_ARG;
    const int64_t t_rows = x.shape[0], h = x.shape[1], b = indices.shape[0];
    if (y.shape[0] != b || y.shape[1] != h || !is_contiguous(x) ||
        !is_contiguous(indices) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;

    if (b == 0 || h == 0) return OI_OK;
    gather_rows_kernel<T><<<static_cast<unsigned>(b), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T*>(x.data), static_cast<const int32_t*>(indices.data),
        static_cast<T*>(y.data), t_rows, h);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out, const void* attrs, size_t attrs_len,
                         void* ws, size_t ws_bytes, void* stream) {
    if (n_in < 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_gather_rows<decltype(t)>(ctx, in, n_in, out, n_out, attrs, attrs_len, ws,
                                                ws_bytes, stream);
    });
}
