// Put media vectors in place of their placeholder tokens' embeddings: y = media where is_media, else h
#include "common.cuh"

OI_OP("T h[N, H], T media[N, H], i32 is_media[N] -> T y[N, H] over h")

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

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const oi_tensor_t& h = in[0];
    if (numel(h) == 0) return OI_OK;
    return dispatch_float(h.dtype, [&](auto t) {
        using T = decltype(t);
        merge_media_kernel<T><<<static_cast<unsigned>(h.shape[0]), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            data<T>(h), data<T>(in[1]), data<int32_t>(in[2]), data<T>(out[0]), h.shape[1]);
        return launch_status();
    });
}
