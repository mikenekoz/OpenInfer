// Output projection plus residual connection on the owner rank's tokens: out = merged @ weight^T + residual.
#include "common.cuh"

OI_OP("bf16 merged[M, H, D], bf16 residual[M, H * D], bf16 weight[H * D, H * D] -> bf16 out[M, H * D]")

namespace {

__global__ void o_proj_kernel(const pass_q::bf16* merged, const pass_q::bf16* residual, const pass_q::bf16* weight,
                              pass_q::bf16* out, int32_t hidden) {
    using namespace pass_q;
    const int32_t m = blockIdx.x;
    for (int32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
        float acc = to_f32(residual[m * hidden + col]);
        const bf16* w = weight + col * hidden;
        const bf16* x = merged + m * hidden;
        for (int32_t k = 0; k < hidden; ++k) {
            acc += to_f32(x[k]) * to_f32(w[k]);
        }
        out[m * hidden + col] = from_f32(acc);
    }
}

}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const int32_t slots = static_cast<int32_t>(in[0].shape[0]);
    const int32_t hidden = static_cast<int32_t>(in[1].shape[1]);
    if (slots == 0) return OI_OK;
    o_proj_kernel<<<static_cast<unsigned>(slots), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        data<bf16>(in[0]), data<bf16>(in[1]), data<bf16>(in[2]), data<bf16>(out[0]), hidden);
    return launch_status();
}
