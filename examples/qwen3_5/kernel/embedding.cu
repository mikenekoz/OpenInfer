// embedding (f32, f16, bf16 tables)
//   inputs: ids [n] (i32), table [vocab, h]     outputs: y [n, h]
//   Out-of-range ids produce a zero row (callers must keep ids in range).
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

template <class T>
__global__ void embedding_kernel(const int32_t* __restrict__ ids, const T* __restrict__ table,
                                 T* __restrict__ y, int64_t vocab, int64_t h) {
    const int64_t tok = blockIdx.x;
    const int32_t id = ids[tok];
    T* yr = y + tok * h;
    if (id < 0 || id >= vocab) {
        for (int64_t i = threadIdx.x; i < h; i += blockDim.x) yr[i] = from_f32<T>(0.f);
        return;
    }
    const T* row = table + int64_t(id) * h;
    for (int64_t i = threadIdx.x; i < h; i += blockDim.x) yr[i] = row[i];
}

template <class T>
int32_t run_embedding(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                      int32_t n_out, const void*, size_t, void*, size_t, void* stream) {
    if (n_in != 2 || n_out != 1 || in[0].dtype != OI_DTYPE_I32 ||
        in[1].dtype != DTypeOf<T>::value || out[0].dtype != DTypeOf<T>::value)
        return OI_ERR_INVALID_ARG;
    const oi_tensor_t &ids = in[0], &table = in[1], &y = out[0];
    if (table.ndim != 2 || !is_contiguous(ids) || !is_contiguous(table) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;
    const int64_t n = numel(ids), vocab = table.shape[0], h = table.shape[1];
    if (numel(y) != n * h) return OI_ERR_INVALID_ARG;
    if (n == 0) return OI_OK;
    embedding_kernel<T><<<static_cast<unsigned>(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int32_t*>(ids.data), static_cast<const T*>(table.data),
        static_cast<T*>(y.data), vocab, h);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                         void* stream) {
    if (n_in < 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[n_in - 1].dtype, [&](auto t) { return oi::run_embedding<decltype(t)>(ctx, in, n_in, out, n_out, attrs, attrs_len, ws, ws_bytes, stream); });
}
