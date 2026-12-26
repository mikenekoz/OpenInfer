// c = a + b. c may be the same memory as a: each element is read before it is written, and a / c are not
// __restrict__.
#include "../../../../examples/qwen3_5/kernel/common.cuh"

OI_OP("T a[...], T b[...] -> T c[...] over a")

namespace oi {
namespace {

constexpr int kThreads = 256;

inline unsigned grid_for(int64_t n) {
    int64_t blocks = (n + kThreads - 1) / kThreads;
    return static_cast<unsigned>(blocks < 65535 * 16 ? blocks : 65535 * 16);
}

template <class T>
__global__ void add_kernel(const T* a, const T* __restrict__ b, T* c, int64_t n) {
    for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n;
         i += int64_t(gridDim.x) * blockDim.x)
        c[i] = from_f32<T>(to_f32(a[i]) + to_f32(b[i]));
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const int64_t n = numel(out[0]);
    if (n == 0) return OI_OK;
    return dispatch_float(in[0].dtype, [&](auto t) {
        using T = decltype(t);
        add_kernel<T><<<grid_for(n), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            data<T>(in[0]), data<T>(in[1]), data<T>(out[0]), n);
        return launch_status();
    });
}
