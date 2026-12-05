// add (f32, f16, bf16)
//   inputs: a, b (same numel)      outputs: c = a + b
//   c may be the same memory as a (declared inplace={0: 0}): each element is read before it
//   is written, and a / c are not __restrict__.
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

inline unsigned grid_for(int64_t n) {
    int64_t blocks = (n + kThreads - 1) / kThreads;
    return static_cast<unsigned>(blocks < 65535 * 16 ? blocks : 65535 * 16);
}

template <class T>
__global__ void add_kernel(const T* a, const T* __restrict__ b, T* c, int64_t n) {
    for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n;
         i += int64_t(gridDim.x) * blockDim.x)
        c[i] = from_f32<T>(to_f32(a[i]) + to_f32(b[i]));
}

template <class T>
int32_t run_add(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                int32_t n_out, const void*, size_t, void*, size_t, void* stream) {
    if (n_in != 2 || n_out != 1 || !dtypes_are(in, n_in, DTypeOf<T>::value) ||
        !dtypes_are(out, n_out, DTypeOf<T>::value))
        return OI_ERR_INVALID_ARG;
    const int64_t n = numel(out[0]);
    if (numel(in[0]) != n || numel(in[1]) != n || !is_contiguous(in[0]) || !is_contiguous(in[1]) ||
        !is_contiguous(out[0]))
        return OI_ERR_INVALID_ARG;
    if (n == 0) return OI_OK;
    add_kernel<T><<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T*>(in[0].data), static_cast<const T*>(in[1].data),
        static_cast<T*>(out[0].data), n);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                         void* stream) {
    if (n_in < 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) { return oi::run_add<decltype(t)>(ctx, in, n_in, out, n_out, attrs, attrs_len, ws, ws_bytes, stream); });
}
