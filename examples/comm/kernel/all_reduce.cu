// y = the sum of every rank's x, on all of them
#include "common.cuh"

OI_OP("T x[...] -> T y[...] over x", "comm")

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    ncclDataType_t type;
    size_t bytes = 0;
    int64_t n = 0;
    if (!oi::nccl_dtype(in[0].dtype, type, bytes) || !oi::count(in[0], in[0].ndim, n)) return OI_ERR_INVALID_ARG;
    if (n == 0) return OI_OK;
    return ncclAllReduce(in[0].data, out[0].data, static_cast<size_t>(n), type, ncclSum,
                         static_cast<ncclComm_t>(ctx->comm->handle), static_cast<cudaStream_t>(stream)) == ncclSuccess
               ? OI_OK
               : OI_ERR_CUDA;
}
