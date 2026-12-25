// bias_act (f32, f16, bf16): the rest of a linear layer with bias, y = act(x + bias)
//   inputs: x [N, H], bias [H] (same float dtype, contiguous)
//   outputs: y [N, H] (may alias x)
//   attrs: BiasActAttrs, act 0: none, 1: gelu (tanh approximation), 2: gelu (erf)
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

// Python declaration: oi.Attrs(act=oi.i32)
struct BiasActAttrs {
    int32_t act;
};

template <class T>
__global__ void bias_act_kernel(const T* x, const T* __restrict__ bias, T* y, int64_t h, int64_t n,
                                int act) {
    for (int64_t i = blockIdx.x * int64_t(kThreads) + threadIdx.x; i < n;
         i += int64_t(gridDim.x) * kThreads) {
        // the sum is an output of its own for whoever computes in T, so it is rounded
        const float v = to_f32(from_f32<T>(to_f32(x[i]) + to_f32(bias[i % h])));
        float r = v;
        if (act == 1) r = 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
        if (act == 2) r = 0.5f * v * (1.f + erff(v * 0.7071067812f));
        y[i] = from_f32<T>(r);
    }
}

template <class T>
int32_t run_bias_act(const oi_tensor_t* in, oi_tensor_t* out, int act, cudaStream_t stream) {
    const oi_tensor_t &x = in[0], &bias = in[1], &y = out[0];
    if (bias.dtype != x.dtype || y.dtype != x.dtype || x.ndim != 2 || !same_shape(x, y) ||
        numel(bias) != x.shape[1] || !is_contiguous(x) || !is_contiguous(bias) || !is_contiguous(y) ||
        act < 0 || act > 2)
        return OI_ERR_INVALID_ARG;
    const int64_t n = numel(x), blocks = (n + kThreads - 1) / kThreads;
    if (n == 0) return OI_OK;
    bias_act_kernel<T><<<static_cast<unsigned>(blocks < 65535 * 16 ? blocks : 65535 * 16), kThreads, 0, stream>>>(
        static_cast<const T*>(x.data), static_cast<const T*>(bias.data), static_cast<T*>(y.data), x.shape[1],
        n, act);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t, void* stream) {
    if (n_in != 2 || n_out != 1 || attrs_len != sizeof(oi::BiasActAttrs)) return OI_ERR_INVALID_ARG;
    const int act = static_cast<const oi::BiasActAttrs*>(attrs)->act;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_bias_act<decltype(t)>(in, out, act, static_cast<cudaStream_t>(stream));
    });
}
