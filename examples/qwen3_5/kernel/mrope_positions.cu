// Positions on the three rotary axes: y = positions + offset
#include "common.cuh"

OI_OP("i32 positions[N], i32 offset[3, N] -> i32 y[3, N] over offset")

namespace oi {
namespace {

constexpr int kThreads = 256;

__global__ void mrope_positions_kernel(const int32_t* __restrict__ positions, const int32_t* offset,
                                       int32_t* y, int64_t t) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i < 3 * t) y[i] = positions[i % t] + offset[i];
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const int64_t n = in[0].shape[0];
    if (n == 0) return OI_OK;
    mrope_positions_kernel<<<static_cast<unsigned>((3 * n + kThreads - 1) / kThreads), kThreads, 0,
                             static_cast<cudaStream_t>(stream)>>>(
        data<int32_t>(in[0]), data<int32_t>(in[1]), data<int32_t>(out[0]), n);
    return launch_status();
}
