// User AllToAll: return every owner rank's BF16 partial outputs and FP32 LSEs back to that owner rank.
#include "common.cuh"
#include <nccl.h>

OI_OP("bf16 send_o[R, M, H, D], f32 send_lse[R, M, H] -> bf16 recv_o[R, M, H, D], f32 recv_lse[R, M, H]", "comm")

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    const int64_t r = in[0].shape[0];
    if (r != ctx->comm->size) return OI_ERR_INVALID_ARG;
    const size_t o_chunk = static_cast<size_t>(in[0].shape[1] * in[0].shape[2] * in[0].shape[3]);
    const size_t l_chunk = static_cast<size_t>(in[1].shape[1] * in[1].shape[2]);
    if (o_chunk == 0) return OI_OK;

    const auto comm = static_cast<ncclComm_t>(ctx->comm->handle);
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* send_o = pass_q::data<pass_q::bf16>(in[0]);
    const auto* send_l = pass_q::data<float>(in[1]);
    auto* recv_o = pass_q::data<pass_q::bf16>(out[0]);
    auto* recv_l = pass_q::data<float>(out[1]);

    ncclResult_t st = ncclGroupStart();
    for (int peer = 0; peer < r && st == ncclSuccess; ++peer) {
        st = ncclSend(send_o + peer * o_chunk, o_chunk, ncclBfloat16, peer, comm, s);
        if (st == ncclSuccess) st = ncclRecv(recv_o + peer * o_chunk, o_chunk, ncclBfloat16, peer, comm, s);
        if (st == ncclSuccess) st = ncclSend(send_l + peer * l_chunk, l_chunk, ncclFloat32, peer, comm, s);
        if (st == ncclSuccess) st = ncclRecv(recv_l + peer * l_chunk, l_chunk, ncclFloat32, peer, comm, s);
    }
    const ncclResult_t end = ncclGroupEnd();
    return st == ncclSuccess && end == ncclSuccess ? OI_OK : OI_ERR_CUDA;
}
