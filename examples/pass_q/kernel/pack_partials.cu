// Pack the 4 partial outputs and FP32 LSEs (indexed by owner rank 0..3) into contiguous AllToAll buffers.
#include "common.cuh"

OI_OP("bf16 o0[M, H, D], bf16 o1[M, H, D], bf16 o2[M, H, D], bf16 o3[M, H, D],"
      "f32 l0[M, H], f32 l1[M, H], f32 l2[M, H], f32 l3[M, H]"
      " -> bf16 packed_o[4, M, H, D], f32 packed_lse[4, M, H]")

namespace {

__global__ void pack_kernel(const pass_q::bf16* o0, const pass_q::bf16* o1, const pass_q::bf16* o2,
                            const pass_q::bf16* o3, const float* l0, const float* l1, const float* l2,
                            const float* l3, pass_q::bf16* packed_o, float* packed_lse, int64_t o_slice,
                            int64_t l_slice) {
    const pass_q::bf16* outs[4] = {o0, o1, o2, o3};
    const float* lses[4] = {l0, l1, l2, l3};
    for (int r = 0; r < 4; ++r) {
        for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < o_slice;
             i += int64_t(gridDim.x) * blockDim.x) {
            packed_o[r * o_slice + i] = outs[r][i];
        }
        for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < l_slice;
             i += int64_t(gridDim.x) * blockDim.x) {
            packed_lse[r * l_slice + i] = lses[r][i];
        }
    }
}

}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const int64_t o_slice = in[0].shape[0] * in[0].shape[1] * in[0].shape[2];
    const int64_t l_slice = in[4].shape[0] * in[4].shape[1];
    if (o_slice == 0) return OI_OK;
    const unsigned grid = static_cast<unsigned>((o_slice + 127) / 128);
    pack_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        data<bf16>(in[0]), data<bf16>(in[1]), data<bf16>(in[2]), data<bf16>(in[3]), data<float>(in[4]),
        data<float>(in[5]), data<float>(in[6]), data<float>(in[7]), data<bf16>(out[0]), data<float>(out[1]), o_slice,
        l_slice);
    return launch_status();
}
