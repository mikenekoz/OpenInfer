// all_reduce (f32, f16, bf16): y = sum over ranks of x
//   inputs:    x (contiguous, any shape)
//   outputs:   y (same shape and dtype as x; contiguous; may alias x)
//   attrs:     none
//   workspace: none
//
// Python declaration:
//   oi.register_op(
//       "all_reduce_bf16", source="kernel/all_reduce.cu",
//       inputs=[oi.bf16], outputs=[oi.bf16],
//       inplace={0: 0}, link=["nccl"], comm=True,
//   )
#include <limits>

#include <nccl.h>

#include "../../qwen3_5/kernel/common.cuh"

namespace oi {
namespace {

bool nccl_dtype(int32_t code, ncclDataType_t& out) {
    switch (code) {
        case OI_DTYPE_F32: out = ncclFloat32; return true;
        case OI_DTYPE_F16: out = ncclFloat16; return true;
        case OI_DTYPE_BF16: out = ncclBfloat16; return true;
        default: return false;
    }
}

bool checked_numel(const oi_tensor_t& t, int64_t& out) {
    if (t.ndim < 0 || t.ndim > OPENINFER_MAX_DIMS) return false;
    int64_t n = 1;
    for (int32_t i = 0; i < t.ndim; ++i) {
        if (t.shape[i] < 0) return false;
        if (t.shape[i] > 0 && n > std::numeric_limits<int64_t>::max() / t.shape[i]) return false;
        n *= t.shape[i];
    }
    out = n;
    return true;
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out, const void*, size_t attrs_len,
                         void*, size_t, void* stream) {
    if (ctx == nullptr || ctx->comm == nullptr || ctx->comm->nccl == nullptr ||
        ctx->comm->size < 2)
        return OI_ERR_INVALID_ARG;
    if (n_in != 1 || n_out != 1 || attrs_len != 0) return OI_ERR_INVALID_ARG;

    const oi_tensor_t& x = in[0];
    const oi_tensor_t& y = out[0];
    ncclDataType_t dt;
    if (!oi::nccl_dtype(x.dtype, dt) || y.dtype != x.dtype) return OI_ERR_INVALID_ARG;

    int64_t n = 0;
    if (!oi::checked_numel(x, n) || !oi::same_shape(x, y) || !oi::is_contiguous(x) ||
        !oi::is_contiguous(y))
        return OI_ERR_INVALID_ARG;
    if (n == 0) return OI_OK;

    const ncclResult_t st = ncclAllReduce(
        x.data, y.data, static_cast<size_t>(n), dt, ncclSum,
        static_cast<ncclComm_t>(ctx->comm->nccl), static_cast<cudaStream_t>(stream));
    return st == ncclSuccess ? OI_OK : OI_ERR_CUDA;
}
