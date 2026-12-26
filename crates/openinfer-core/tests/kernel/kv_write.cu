// Append this step's K and V to the paged cache, whose units are blocks of S tokens: row n goes to slot
// slots[n] = unit * S + offset. A negative slot is a padding row.
#include "../../../../examples/qwen3_5/kernel/common.cuh"

OI_OP("T k[N, H, D], T v[N, H, D], i32 slots[N] -> cache T k_cache[S, H, D], cache T v_cache[S, H, D]")

namespace oi {
namespace {

constexpr int kThreads = 256;

template <class T>
__global__ void kv_write_kernel(const T* k, const T* v, const int32_t* slots, T* k_cache, T* v_cache,
                                int64_t row_size, int64_t units, int64_t block_size,
                                int64_t k_stride, int64_t v_stride) {
    const int64_t row = blockIdx.x;
    const int32_t slot = slots[row];
    // padding rows write nothing; a slot past the pool is a caller bug, never written
    if (slot < 0 || slot / block_size >= units) return;
    const int64_t unit = slot / block_size, offset = (slot % block_size) * row_size;
    for (int64_t i = threadIdx.x; i < row_size; i += blockDim.x) {
        k_cache[unit * k_stride + offset + i] = k[row * row_size + i];
        v_cache[unit * v_stride + offset + i] = v[row * row_size + i];
    }
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const oi_tensor_t &kc = out[0], &vc = out[1];
    const int64_t rows = in[0].shape[0];
    if (rows == 0) return OI_OK;
    return dispatch_float(in[0].dtype, [&](auto t) {
        using T = decltype(t);
        kv_write_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            data<T>(in[0]), data<T>(in[1]), data<int32_t>(in[2]), data<T>(kc), data<T>(vc), kc.stride[1], kc.shape[0],
            kc.shape[1], kc.stride[0], vc.stride[0]);
        return launch_status();
    });
}
