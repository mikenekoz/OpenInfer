// sigmoid_mul (f32, f16, bf16)
//   inputs: x [...], gate [...] (same shape and float dtype, contiguous)
//   outputs: out [...] = x * sigmoid(gate) (contiguous; may alias x in place)
//   attrs: none
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

template <class T>
__global__ void sigmoid_mul_kernel(const T* x, const T* gate, T* out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = to_f32(gate[i]);
    const float sig = 1.f / (1.f + expf(-g));
    out[i] = from_f32<T>(to_f32(x[i]) * sig);
}

template <class T>
int32_t run_sigmoid_mul(const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out, int32_t n_out,
                        size_t attrs_len, cudaStream_t stream) {
    if (n_in != 2 || n_out != 1 || attrs_len != 0 ||
        !dtypes_are(in, n_in, DTypeOf<T>::value) || !dtypes_are(out, n_out, DTypeOf<T>::value))
        return OI_ERR_INVALID_ARG;
    const oi_tensor_t &x = in[0], &gate = in[1], &y = out[0];
    if (!same_shape(x, gate) || !same_shape(x, y) || !is_contiguous(x) || !is_contiguous(gate) ||
        !is_contiguous(y))
        return OI_ERR_INVALID_ARG;

    const int64_t n = numel(x);
    if (n == 0) return OI_OK;
    const unsigned blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
    sigmoid_mul_kernel<T><<<blocks, kThreads, 0, stream>>>(
        static_cast<const T*>(x.data), static_cast<const T*>(gate.data), static_cast<T*>(y.data),
        n);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void*, size_t attrs_len, void*, size_t,
                         void* stream) {
    if (n_in < 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_sigmoid_mul<decltype(t)>(in, n_in, out, n_out, attrs_len,
                                                static_cast<cudaStream_t>(stream));
    });
}
