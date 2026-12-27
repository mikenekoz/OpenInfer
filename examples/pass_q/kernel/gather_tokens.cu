// Gather `(req_ids, tokens)` from all ranks and order `oi.next_ids [B]` by the step's batch row order.
#include "order_tokens.cuh"
#include <nccl.h>

OI_OP("i32 req_ids[M], i32 tokens[M], i32 batch_ids[B] -> i32 next_ids[B]", "comm")
OI_ATTRS {
    int32_t ranks;
};

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void* attrs, size_t) {
    const int64_t ranks = static_cast<const oi_attrs*>(attrs)->ranks;
    const int64_t m = in[0].shape[0];
    return 2 * ranks * m * sizeof(int32_t);
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* ws, size_t ws_bytes, void* stream) {
    using namespace pass_q;
    const int32_t ranks = static_cast<const oi_attrs*>(attrs)->ranks;
    const int32_t m = static_cast<int32_t>(in[0].shape[0]);
    const int32_t rows = static_cast<int32_t>(in[2].shape[0]);
    if (ranks != ctx->comm->size || ranks < 2) return OI_ERR_INVALID_ARG;
    if (rows == 0) return OI_OK;
    const size_t total = static_cast<size_t>(ranks * m);
    if (ws_bytes < 2 * total * sizeof(int32_t)) return OI_ERR_INVALID_ARG;

    auto* all_ids = static_cast<int32_t*>(ws);
    auto* all_toks = all_ids + total;
    const auto comm = static_cast<ncclComm_t>(ctx->comm->handle);
    const auto s = static_cast<cudaStream_t>(stream);

    if (m > 0) {
        ncclResult_t st = ncclGroupStart();
        if (st == ncclSuccess) st = ncclAllGather(in[0].data, all_ids, static_cast<size_t>(m), ncclInt32, comm, s);
        if (st == ncclSuccess) st = ncclAllGather(in[1].data, all_toks, static_cast<size_t>(m), ncclInt32, comm, s);
        const ncclResult_t end = ncclGroupEnd();
        if (st != ncclSuccess || end != ncclSuccess) return OI_ERR_CUDA;
    }
    order_by_row<<<1, 64, 0, s>>>(all_ids, all_toks, data<int32_t>(in[2]), data<int32_t>(out[0]),
                                  static_cast<int32_t>(total), rows);
    return launch_status();
}
