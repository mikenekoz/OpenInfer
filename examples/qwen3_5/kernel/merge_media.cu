// merge_media (f32, f16, bf16): put media vectors in place of their placeholder tokens' embeddings
//   inputs: h [T, H], media [T, H] (same float dtype), is_media [T] (i32)
//   outputs: y [T, H] = media where is_media, else h (may alias h)
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

template <class T>
__global__ void merge_media_kernel(const T* h, const T* __restrict__ media,
                                   const int32_t* __restrict__ is_media, T* y, int64_t width) {
    const int64_t row = blockIdx.x;
    const T* src = (is_media[row] ? media : h) + row * width;
    T* dst = y + row * width;
    if (src == dst) return;
    for (int64_t i = threadIdx.x; i < width; i += blockDim.x) dst[i] = src[i];
}

template <class T>
int32_t run_merge_media(const oi_tensor_t* in, oi_tensor_t* out, cudaStream_t stream) {
    const oi_tensor_t &h = in[0], &media = in[1], &is_media = in[2], &y = out[0];
    if (media.dtype != h.dtype || y.dtype != h.dtype || is_media.dtype != OI_DTYPE_I32 || h.ndim != 2 ||
        !same_shape(h, media) || !same_shape(h, y) || is_media.ndim != 1 || is_media.shape[0] != h.shape[0] ||
        !is_contiguous(h) || !is_contiguous(media) || !is_contiguous(is_media) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;
    if (numel(h) == 0) return OI_OK;
    merge_media_kernel<T><<<static_cast<unsigned>(h.shape[0]), kThreads, 0, stream>>>(
        static_cast<const T*>(h.data), static_cast<const T*>(media.data),
        static_cast<const int32_t*>(is_media.data), static_cast<T*>(y.data), h.shape[1]);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void*, size_t, void*, size_t, void* stream) {
    if (n_in != 3 || n_out != 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_merge_media<decltype(t)>(in, out, static_cast<cudaStream_t>(stream));
    });
}
