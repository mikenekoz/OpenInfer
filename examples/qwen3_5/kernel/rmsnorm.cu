// rmsnorm (f32, f16, bf16)
//   inputs: x [..., h], w [h]        outputs: y [..., h] (same shape as x)
//   attrs: RmsNormAttrs
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

// Python declaration: oi.Attrs(eps=oi.f32, weight_offset_one=oi.i32)
// y = x / sqrt(mean(x^2) + eps) * (w + (weight_offset_one ? 1 : 0)); Qwen3.5 stores
// zero-centered RMSNorm weights, so it sets weight_offset_one.
struct RmsNormAttrs {
    float eps;
    int32_t weight_offset_one;
};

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

template <class T>
int32_t run_rmsnorm(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                    int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t,
                    void* stream) {
    if (n_in != 2 || n_out != 1 || attrs == nullptr || attrs_len != sizeof(RmsNormAttrs) ||
        !dtypes_are(in, n_in, DTypeOf<T>::value) || !dtypes_are(out, n_out, DTypeOf<T>::value))
        return OI_ERR_INVALID_ARG;
    const auto& a = *static_cast<const RmsNormAttrs*>(attrs);
    const oi_tensor_t &x = in[0], &w = in[1], &y = out[0];
    const int64_t h = last_dim(x);
    if (h <= 0 || w.ndim != 1 || w.shape[0] != h || numel(y) != numel(x) || !is_contiguous(x) ||
        !is_contiguous(w) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;

    const int64_t rows = numel(x) / h;
    if (rows == 0) return OI_OK;
    rmsnorm_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T*>(x.data), static_cast<const T*>(w.data), static_cast<T*>(y.data), h, a.eps,
        a.weight_offset_one ? 1.f : 0.f);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                         void* stream) {
    if (n_in < 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) { return oi::run_rmsnorm<decltype(t)>(ctx, in, n_in, out, n_out, attrs, attrs_len, ws, ws_bytes, stream); });
}
