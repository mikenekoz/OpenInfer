// Pass `(q, batch_id)` one hop forward around the communication ring (`rank -> (rank + 1) % size`)
// and receive `(next_q, next_id)` from `(rank - 1) % size` on the given stream (`link` or `main`).
#include "common.cuh"
#include <nccl.h>

OI_OP("bf16 q[M, H, D], i32 batch_id[M] -> bf16 next_q[M, H, D], i32 next_id[M]", "comm")

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    const int64_t m = in[0].shape[0], h = in[0].shape[1], d = in[0].shape[2];
    const size_t q_elems = static_cast<size_t>(m * h * d);
    const size_t id_elems = static_cast<size_t>(m);
    if (q_elems == 0) return OI_OK;
    const auto comm = static_cast<ncclComm_t>(ctx->comm->handle);
    const auto s = static_cast<cudaStream_t>(stream);
    const int size = ctx->comm->size;
    const int next = (ctx->comm->rank + 1) % size;
    const int prev = (ctx->comm->rank + size - 1) % size;

    ncclResult_t st = ncclGroupStart();
    if (st == ncclSuccess) st = ncclSend(in[0].data, q_elems, ncclBfloat16, next, comm, s);
    if (st == ncclSuccess) st = ncclRecv(out[0].data, q_elems, ncclBfloat16, prev, comm, s);
    if (st == ncclSuccess) st = ncclSend(in[1].data, id_elems, ncclInt32, next, comm, s);
    if (st == ncclSuccess) st = ncclRecv(out[1].data, id_elems, ncclInt32, prev, comm, s);
    const ncclResult_t end = ncclGroupEnd();
    return st == ncclSuccess && end == ncclSuccess ? OI_OK : OI_ERR_CUDA;
}
