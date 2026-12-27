// Single-rank counterpart to gather_tokens.cu (`cp.size == 1` full-attention baseline):
// orders local `(req_ids, tokens)` into `oi.next_ids [B]` by batch row order without NCCL.
#include "order_tokens.cuh"

OI_OP("i32 req_ids[M], i32 tokens[M], i32 batch_ids[B] -> i32 next_ids[B]")

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const int32_t slots = static_cast<int32_t>(in[0].shape[0]);
    const int32_t rows = static_cast<int32_t>(in[2].shape[0]);
    if (rows == 0) return OI_OK;
    order_by_row<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        data<int32_t>(in[0]), data<int32_t>(in[1]), data<int32_t>(in[2]), data<int32_t>(out[0]),
        slots, rows);
    return launch_status();
}
