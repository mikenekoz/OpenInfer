// x goes to the next rank of the group, y comes from the one before; the last rank's next is the first
#include "common.cuh"

OI_OP("T x[...] -> T y[...]", "comm")

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    int64_t bytes = 0;
    if (!oi::byte_count(in[0], bytes)) return OI_ERR_INVALID_ARG;
    if (bytes == 0) return OI_OK;
    const auto comm = static_cast<ncclComm_t>(ctx->comm->handle);
    const auto s = static_cast<cudaStream_t>(stream);
    const int size = ctx->comm->size, next = (ctx->comm->rank + 1) % size, last = (ctx->comm->rank + size - 1) % size;
    // together: one after the other, every rank would wait for the next to receive
    ncclResult_t st = ncclGroupStart();
    if (st == ncclSuccess) st = ncclSend(in[0].data, static_cast<size_t>(bytes), ncclInt8, next, comm, s);
    if (st == ncclSuccess) st = ncclRecv(out[0].data, static_cast<size_t>(bytes), ncclInt8, last, comm, s);
    const ncclResult_t end = ncclGroupEnd();
    return st == ncclSuccess && end == ncclSuccess ? OI_OK : OI_ERR_CUDA;
}
