// rmsnorm_gated (f32, f16, bf16): Qwen3.5 gated RMSNorm over the last dimension
//   inputs: x [..., D], z [..., D] (same shape and float dtype, contiguous),
//           w [D] (f32, contiguous)
//   outputs: y [..., D] (same shape and dtype as x, contiguous; may alias x in place)
//   attrs: RmsNormGatedAttrs
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 128;

// Python declaration: oi.Attrs(eps=oi.f32)
// Matches HuggingFace order: round x * rsqrt(mean(x^2) + eps) to T before multiplying w * silu(z).
struct RmsNormGatedAttrs {
    float eps;
};

template <class T>
__global__ void rmsnorm_gated_kernel(const T* x, const T* z, const float* __restrict__ w, T* y,
                                     int64_t d, float eps) {
    const int64_t row = blockIdx.x;
    const T* xr = x + row * d;
    const T* zr = z + row * d;
    T* yr = y + row * d;

    float ss = 0.f;
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = to_f32(xr[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss) / static_cast<float>(d) + eps);

    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float n = to_f32(from_f32<T>(to_f32(xr[i]) * inv));
        const float zv = to_f32(zr[i]);
        const float silu_z = zv / (1.f + expf(-zv));
        yr[i] = from_f32<T>(n * w[i] * silu_z);
    }
}

template <class T>
int32_t run_rmsnorm_gated(const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out, int32_t n_out,
                          const void* attrs, size_t attrs_len, cudaStream_t stream) {
    if (n_in != 3 || n_out != 1 || attrs == nullptr || attrs_len != sizeof(RmsNormGatedAttrs))
        return OI_ERR_INVALID_ARG;
    const auto& a = *static_cast<const RmsNormGatedAttrs*>(attrs);
    const oi_tensor_t &x = in[0], &z = in[1], &w = in[2], &y = out[0];
    if (x.dtype != DTypeOf<T>::value || z.dtype != DTypeOf<T>::value || w.dtype != OI_DTYPE_F32 ||
        y.dtype != DTypeOf<T>::value)
        return OI_ERR_INVALID_ARG;
    const int64_t d = last_dim(x);
    if (x.ndim < 1 || d <= 0 || !same_shape(x, z) || !same_shape(x, y) || w.ndim != 1 ||
        w.shape[0] != d || !is_contiguous(x) || !is_contiguous(z) || !is_contiguous(w) ||
        !is_contiguous(y))
        return OI_ERR_INVALID_ARG;

    const int64_t rows = numel(x) / d;
    if (rows == 0) return OI_OK;
    rmsnorm_gated_kernel<T><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
        static_cast<const T*>(x.data), static_cast<const T*>(z.data),
        static_cast<const float*>(w.data), static_cast<T*>(y.data), d, a.eps);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t,
                         void* stream) {
    if (n_in < 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_rmsnorm_gated<decltype(t)>(in, n_in, out, n_out, attrs, attrs_len,
                                                  static_cast<cudaStream_t>(stream));
    });
}
