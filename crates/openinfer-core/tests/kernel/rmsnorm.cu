// y = x / sqrt(mean(x^2) + eps) * (w + (weight_offset_one ? 1 : 0)), per row; Qwen3.5 stores
// zero-centered RMSNorm weights, so it sets weight_offset_one.
#include "../../../../examples/qwen3_5/kernel/common.cuh"

OI_OP("T x[..., H], T w[H] -> T y[..., H]")
OI_ATTRS {
    float eps;
    int32_t weight_offset_one;
};

namespace oi {
namespace {

constexpr int kThreads = 256;

template <class T>
__global__ void rmsnorm_kernel(const T* __restrict__ x, const T* __restrict__ w, T* __restrict__ y,
                               int64_t h, float eps, float w_offset) {
    const int64_t row = blockIdx.x;
    const T* xr = x + row * h;
    T* yr = y + row * h;

    float ss = 0.f;
    for (int64_t i = threadIdx.x; i < h; i += blockDim.x) {
        float v = to_f32(xr[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss) / static_cast<float>(h) + eps);

    for (int64_t i = threadIdx.x; i < h; i += blockDim.x) {
        yr[i] = from_f32<T>(to_f32(xr[i]) * inv * (to_f32(w[i]) + w_offset));
    }
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const oi_tensor_t &x = in[0], &w = in[1];
    if (numel(x) == 0) return OI_OK;
    const int64_t h = w.shape[0], rows = numel(x) / h;
    return dispatch_float(x.dtype, [&](auto t) {
        using T = decltype(t);
        rmsnorm_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            data<T>(x), data<T>(w), data<T>(out[0]), h, a.eps, a.weight_offset_one ? 1.f : 0.f);
        return launch_status();
    });
}
