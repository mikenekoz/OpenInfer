// layer_norm (f32, f16, bf16): y = (x - mean) / sqrt(var + eps) * weight + bias, per row
//   inputs: x [N, H], weight [H], bias [H] (same float dtype, contiguous)     outputs: y [N, H]
//   attrs: LayerNormAttrs
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

// Python declaration: oi.Attrs(eps=oi.f32)
struct LayerNormAttrs {
    float eps;
};

// One block per row. The variance is taken around the mean, in a second pass.
template <class T>
__global__ void layer_norm_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                  const T* __restrict__ b, T* __restrict__ y, int64_t h, float eps) {
    const T* row = x + int64_t(blockIdx.x) * h;
    T* out = y + int64_t(blockIdx.x) * h;
    float sum = 0.f;
    for (int64_t i = threadIdx.x; i < h; i += kThreads) sum += to_f32(row[i]);
    const float mean = block_sum(sum) / h;
    float sq = 0.f;
    for (int64_t i = threadIdx.x; i < h; i += kThreads) {
        const float d = to_f32(row[i]) - mean;
        sq += d * d;
    }
    const float scale = rsqrtf(block_sum(sq) / h + eps);
    for (int64_t i = threadIdx.x; i < h; i += kThreads)
        out[i] = from_f32<T>((to_f32(row[i]) - mean) * scale * to_f32(w[i]) + to_f32(b[i]));
}

template <class T>
int32_t run_layer_norm(const oi_tensor_t* in, oi_tensor_t* out, float eps, cudaStream_t stream) {
    const oi_tensor_t &x = in[0], &w = in[1], &b = in[2], &y = out[0];
    if (!dtypes_are(in, 3, x.dtype) || y.dtype != x.dtype || x.ndim != 2 || !same_shape(x, y) ||
        numel(w) != x.shape[1] || numel(b) != x.shape[1] || !is_contiguous(x) || !is_contiguous(w) ||
        !is_contiguous(b) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;
    if (numel(x) == 0) return OI_OK;
    layer_norm_kernel<T><<<static_cast<unsigned>(x.shape[0]), kThreads, 0, stream>>>(
        static_cast<const T*>(x.data), static_cast<const T*>(w.data), static_cast<const T*>(b.data),
        static_cast<T*>(y.data), x.shape[1], eps);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t, void* stream) {
    if (n_in != 3 || n_out != 1 || attrs_len != sizeof(oi::LayerNormAttrs)) return OI_ERR_INVALID_ARG;
    const float eps = static_cast<const oi::LayerNormAttrs*>(attrs)->eps;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_layer_norm<decltype(t)>(in, out, eps, static_cast<cudaStream_t>(stream));
    });
}
