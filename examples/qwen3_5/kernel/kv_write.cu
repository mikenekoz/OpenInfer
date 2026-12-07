// kv_write (f32, f16, bf16)
//   inputs: k [T, Hkv, D], v [T, Hkv, D], slots [T] (i32)
//   outputs: k_cache, v_cache [units, block_size, Hkv, D] (cache parts, written)
// Row t goes to slot slots[t] = unit * block_size + offset; a negative slot is a padding row.
#include "common.cuh"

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

template <class T>
int32_t run_kv_write(const oi_tensor_t* in, oi_tensor_t* out, cudaStream_t stream) {
    const oi_tensor_t &k = in[0], &v = in[1], &slots = in[2], &kc = out[0], &vc = out[1];
    if (!dtypes_are(in, 2, DTypeOf<T>::value) || slots.dtype != OI_DTYPE_I32 ||
        !dtypes_are(out, 2, DTypeOf<T>::value) || !valid_kv_caches(kc, vc))
        return OI_ERR_INVALID_ARG;
    if (k.ndim != 3 || v.ndim != 3 || slots.ndim != 1) return OI_ERR_INVALID_ARG;
    const int64_t rows = k.shape[0];
    if (v.shape[0] != rows || slots.shape[0] != rows || k.shape[1] != kc.shape[2] || v.shape[1] != kc.shape[2] ||
        k.shape[2] != kc.shape[3] || v.shape[2] != kc.shape[3] || !is_contiguous(k) || !is_contiguous(v) ||
        !is_contiguous(slots))
        return OI_ERR_INVALID_ARG;

    if (rows == 0) return OI_OK;
    kv_write_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
        static_cast<const T*>(k.data), static_cast<const T*>(v.data), static_cast<const int32_t*>(slots.data),
        static_cast<T*>(kc.data), static_cast<T*>(vc.data), kc.stride[1], kc.shape[0], kc.shape[1],
        kc.stride[0], vc.stride[0]);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void*, size_t attrs_len, void*, size_t, void* stream) {
    if (n_in != 3 || n_out != 2 || attrs_len != 0) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_kv_write<decltype(t)>(in, out, static_cast<cudaStream_t>(stream));
    });
}
