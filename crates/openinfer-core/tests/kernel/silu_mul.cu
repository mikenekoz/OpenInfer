// y = silu(gate) * up, where gu has the gate in the first half of each row and up in the second
#include "../../../../examples/qwen3_5/kernel/common.cuh"

OI_OP("T gu[..., H] -> T y[..., H / 2]")

namespace oi {
namespace {

constexpr int kThreads = 256;

inline unsigned grid_for(int64_t n) {
    int64_t blocks = (n + kThreads - 1) / kThreads;
    return static_cast<unsigned>(blocks < 65535 * 16 ? blocks : 65535 * 16);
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

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const oi_tensor_t& y = out[0];
    const int64_t n = numel(y);
    if (n == 0) return OI_OK;
    return dispatch_float(y.dtype, [&](auto t) {
        using T = decltype(t);
        silu_mul_kernel<T><<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            data<T>(in[0]), data<T>(y), y.shape[y.ndim - 1], n);
        return launch_status();
    });
}
