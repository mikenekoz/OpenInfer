// mrope_positions (i32): positions on the three rotary axes
//   inputs: positions [T], offset [3, T]
//   outputs: y [3, T] = positions + offset (may alias offset)
#include "common.cuh"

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

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void*, size_t, void*, size_t, void* stream) {
    using namespace oi;
    if (n_in != 2 || n_out != 1 || !dtypes_are(in, 2, OI_DTYPE_I32) || out[0].dtype != OI_DTYPE_I32 ||
        in[0].ndim != 1 || in[1].ndim != 2 || in[1].shape[0] != 3 || in[1].shape[1] != in[0].shape[0] ||
        !same_shape(in[1], out[0]) || !is_contiguous(in[0]) || !is_contiguous(in[1]) || !is_contiguous(out[0]))
        return OI_ERR_INVALID_ARG;
    const int64_t t = in[0].shape[0];
    if (t == 0) return OI_OK;
    mrope_positions_kernel<<<static_cast<unsigned>((3 * t + kThreads - 1) / kThreads), kThreads, 0,
                             static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int32_t*>(in[0].data), static_cast<const int32_t*>(in[1].data),
        static_cast<int32_t*>(out[0].data), t);
    return launch_status();
}
