// Elementwise kernels
//   add_{dt}      inputs: a, b (same numel)      outputs: c = a + b
//   silu_mul_{dt} inputs: gu [..., 2i] (gate in the first half, up in the second)
//                 outputs: y [..., i] = silu(gate) * up
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

inline unsigned grid_for(int64_t n) {
    int64_t blocks = (n + kThreads - 1) / kThreads;
    return static_cast<unsigned>(blocks < 65535 * 16 ? blocks : 65535 * 16);
}

template <class T>
__global__ void add_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c,
                           int64_t n) {
    for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n;
         i += int64_t(gridDim.x) * blockDim.x)
        c[i] = from_f32<T>(to_f32(a[i]) + to_f32(b[i]));
}

template <class T>
__global__ void silu_mul_kernel(const T* __restrict__ gu, T* __restrict__ y, int64_t inter,
                                int64_t n) {
    for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = i / inter, col = i % inter;
        const float g = to_f32(gu[row * 2 * inter + col]);
        const float u = to_f32(gu[row * 2 * inter + inter + col]);
        y[i] = from_f32<T>(g / (1.f + __expf(-g)) * u);
    }
}

template <class T>
int32_t run_add(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                int32_t n_out, const void*, size_t, void*, size_t, void* stream) {
    if (n_in != 2 || n_out != 1) return OI_ERR_INVALID_ARG;
    const int64_t n = numel(out[0]);
    if (numel(in[0]) != n || numel(in[1]) != n || !is_contiguous(in[0]) || !is_contiguous(in[1]) ||
        !is_contiguous(out[0]))
        return OI_ERR_INVALID_ARG;
    if (n == 0) return OI_OK;
    add_kernel<T><<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T*>(in[0].data), static_cast<const T*>(in[1].data),
        static_cast<T*>(out[0].data), n);
    return launch_status();
}

template <class T>
int32_t run_silu_mul(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                     int32_t n_out, const void*, size_t, void*, size_t, void* stream) {
    if (n_in != 1 || n_out != 1) return OI_ERR_INVALID_ARG;
    const int64_t two_i = last_dim(in[0]);
    if (two_i % 2 != 0 || last_dim(out[0]) * 2 != two_i || numel(out[0]) * 2 != numel(in[0]) ||
        !is_contiguous(in[0]) || !is_contiguous(out[0]))
        return OI_ERR_INVALID_ARG;
    const int64_t n = numel(out[0]);
    if (n == 0) return OI_OK;
    silu_mul_kernel<T><<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const T*>(in[0].data), static_cast<T*>(out[0].data), two_i / 2, n);
    return launch_status();
}

}  // namespace

void register_elementwise(Registry& r) {
#define OI_REG(T, S)                                                                             \
    r.push_back(make_entry<DTypes<DTypeOf<T>::value, DTypeOf<T>::value>, DTypes<DTypeOf<T>::value>>( \
        "add_" #S, "add", run_add<T>));                                                          \
    r.push_back(make_entry<DTypes<DTypeOf<T>::value>, DTypes<DTypeOf<T>::value>>(                \
        "silu_mul_" #S, "silu_mul", run_silu_mul<T>));
    OI_FOR_EACH_FLOAT(OI_REG)
#undef OI_REG
}

}  // namespace oi
