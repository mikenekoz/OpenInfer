// y, of any type and shape, comes from rank `peer` of the group, which calls send at the same point. Only the
// framework puts this op into graphs (placement.py), where it is declared too.
#include "common.cuh"

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t*, int32_t, oi_tensor_t* out,
                         int32_t, const void* attrs, size_t, void*, size_t, void* stream) {
    int64_t bytes = 0;
    if (!oi::byte_count(out[0], bytes)) return OI_ERR_INVALID_ARG;
    if (bytes == 0) return OI_OK;
    return ncclRecv(out[0].data, static_cast<size_t>(bytes), ncclInt8, *static_cast<const int32_t*>(attrs),
                    static_cast<ncclComm_t>(ctx->comm->handle), static_cast<cudaStream_t>(stream)) == ncclSuccess
               ? OI_OK
               : OI_ERR_CUDA;
}
