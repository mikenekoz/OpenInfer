// gdn_gates (f32, f16, bf16): per-token decay and write gates for Gated DeltaNet
//   inputs: a [T, H], b [T, H] (same float dtype), A_log [H] (f32), dt_bias [H] (f32)
//   outputs: g [T, H] (f32), beta [T, H] (f32)
//   g = -exp(A_log) * softplus(a + dt_bias); beta = sigmoid(b)
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float softplus(float x) {
    return x > 0.f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}

template <class T>
__global__ void gdn_gates_kernel(const T* a, const T* b, const float* a_log, const float* dt_bias,
                                 float* g, float* beta, int64_t H, int64_t n) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const int64_t h = i % H;
    g[i] = -expf(a_log[h]) * softplus(to_f32(a[i]) + dt_bias[h]);
    beta[i] = 1.f / (1.f + expf(-to_f32(b[i])));
}

template <class T>
int32_t run_gdn_gates(const oi_tensor_t* in, oi_tensor_t* out, cudaStream_t stream) {
    const oi_tensor_t &a = in[0], &b = in[1], &a_log = in[2], &dt_bias = in[3];
    const oi_tensor_t &g = out[0], &beta = out[1];
    if (!dtypes_are(in, 2, DTypeOf<T>::value) || !dtypes_are(in + 2, 2, OI_DTYPE_F32) ||
        !dtypes_are(out, 2, OI_DTYPE_F32))
        return OI_ERR_INVALID_ARG;
    if (a.ndim != 2 || b.ndim != 2 || a_log.ndim != 1 || dt_bias.ndim != 1 || g.ndim != 2 ||
        beta.ndim != 2)
        return OI_ERR_INVALID_ARG;
    const int64_t rows = a.shape[0], H = a.shape[1];
    if (b.shape[0] != rows || b.shape[1] != H ||
        a_log.shape[0] != H || dt_bias.shape[0] != H || g.shape[0] != rows || g.shape[1] != H ||
        beta.shape[0] != rows || beta.shape[1] != H || !is_contiguous(a) || !is_contiguous(b) ||
        !is_contiguous(a_log) || !is_contiguous(dt_bias) || !is_contiguous(g) ||
        !is_contiguous(beta))
        return OI_ERR_INVALID_ARG;

    const int64_t n = rows * H;
    if (n == 0) return OI_OK;
    gdn_gates_kernel<T><<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        static_cast<const T*>(a.data), static_cast<const T*>(b.data),
        static_cast<const float*>(a_log.data), static_cast<const float*>(dt_bias.data),
        static_cast<float*>(g.data), static_cast<float*>(beta.data), H, n);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void*, size_t attrs_len, void*, size_t, void* stream) {
    if (n_in != 4 || n_out != 2 || attrs_len != 0) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_gdn_gates<decltype(t)>(in, out, static_cast<cudaStream_t>(stream));
    });
}
