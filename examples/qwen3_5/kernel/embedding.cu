// The rows of `table` that `ids` names. Out-of-range ids produce a zero row (callers must keep ids in range).
#include "common.cuh"

OI_OP("i32 ids[N], T table[V, H] -> T y[N, H]")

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

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const oi_tensor_t &ids = in[0], &table = in[1];
    if (ids.shape[0] == 0) return OI_OK;
    return dispatch_float(table.dtype, [&](auto t) {
        using T = decltype(t);
        embedding_kernel<T><<<static_cast<unsigned>(ids.shape[0]), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            data<int32_t>(ids), data<T>(table), data<T>(out[0]), table.shape[0], table.shape[1]);
        return launch_status();
    });
}
