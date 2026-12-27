// Select the packed tokens owned by `rank` (`(batch_id + pos) % size == rank`) and embed them.
// Unused slots (e.g. padded rows) get zero embeddings and `owned_id = -1`, `owned_t = -1`.
#include "common.cuh"

OI_OP("i32 token_ids[N], i32 positions[N], i32 offsets[B + 1], i32 batch_ids[B], bf16 table[V, H]"
      " -> bf16 h[(N + size - 1) // size, H], i32 owned_id[(N + size - 1) // size], i32 owned_t[(N + size - 1) // size]")
OI_ATTRS {
    int32_t rank, size;
};

namespace {

__global__ void select_embed_kernel(const int32_t* token_ids, const int32_t* positions, const int32_t* offsets,
                                    const int32_t* batch_ids, const pass_q::bf16* table, pass_q::bf16* h,
                                    int32_t* owned_id, int32_t* owned_t, int32_t n_tokens, int32_t rows,
                                    int32_t vocab, int32_t hidden, int32_t slots, int32_t rank, int32_t size) {
    using namespace pass_q;
    int32_t m = 0;
    for (int32_t b = 0; b < rows; ++b) {
        const int32_t bid = batch_ids[b];
        for (int32_t t = offsets[b]; t < offsets[b + 1]; ++t) {
            if (t >= n_tokens || bid < 0) __trap();
            if (owner_of(bid, positions[t], size) != rank) continue;
            const int32_t tok = token_ids[t];
            if (m >= slots || tok < 0 || tok >= vocab) __trap();
            if (threadIdx.x == 0) {
                owned_id[m] = bid;
                owned_t[m] = t;
            }
            for (int32_t d = threadIdx.x; d < hidden; d += blockDim.x)
                h[m * hidden + d] = table[tok * hidden + d];
            ++m;
        }
    }
    for (; m < slots; ++m) {
        if (threadIdx.x == 0) owned_id[m] = owned_t[m] = -1;
        for (int32_t d = threadIdx.x; d < hidden; d += blockDim.x) h[m * hidden + d] = from_f32(0.f);
    }
}

}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const int32_t n_tokens = static_cast<int32_t>(in[0].shape[0]);
    const int32_t rows = static_cast<int32_t>(in[3].shape[0]);
    const int32_t vocab = static_cast<int32_t>(in[4].shape[0]);
    const int32_t hidden = static_cast<int32_t>(in[4].shape[1]);
    const int32_t slots = static_cast<int32_t>(out[0].shape[0]);
    if (slots == 0) return OI_OK;
    select_embed_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        data<int32_t>(in[0]), data<int32_t>(in[1]), data<int32_t>(in[2]), data<int32_t>(in[3]), data<bf16>(in[4]),
        data<bf16>(out[0]), data<int32_t>(out[1]), data<int32_t>(out[2]), n_tokens, rows, vocab, hidden, slots,
        a.rank, a.size);
    return launch_status();
}
