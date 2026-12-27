// Deterministic sampling head on the rank that owns each request's sampling token:
// RMSNorm -> FP32 LM head logits -> greedy argmax (lowest id breaks ties), producing (batch_id, token_id).
#include "common.cuh"

OI_OP("bf16 h[M, H], bf16 norm[H], bf16 lm_head[V, H], i32 owned_t[M], i32 sample_indices[B], i32 batch_ids[B]"
      " -> i32 req_ids[M], i32 tokens[M]")
OI_ATTRS {
    float eps;
};

namespace {

constexpr int kMaxHidden = 512;

__global__ void sample_owned_kernel(const pass_q::bf16* h, const pass_q::bf16* norm, const pass_q::bf16* lm_head,
                                    const int32_t* owned_t, const int32_t* sample_indices, const int32_t* batch_ids,
                                    int32_t* req_ids, int32_t* tokens, int32_t hidden, int32_t vocab, int32_t rows,
                                    float eps) {
    using namespace pass_q;
    float normed[kMaxHidden];
    const int32_t m = blockIdx.x;
    const int32_t t = owned_t[m];
    int32_t sampled_row = -1;
    if (t >= 0) {
        for (int32_t b = 0; b < rows; ++b) {
            if (sample_indices[b] == t) {
                sampled_row = b;
                break;
            }
        }
    }
    req_ids[m] = -1;
    tokens[m] = -1;
    if (sampled_row < 0) return;

    float ss = 0.f;
    for (int32_t d = 0; d < hidden; ++d) {
        const float v = to_f32(h[m * hidden + d]);
        ss += v * v;
    }
    const float rstd = rsqrtf(ss / static_cast<float>(hidden) + eps);
    for (int32_t d = 0; d < hidden; ++d) {
        normed[d] = to_f32(h[m * hidden + d]) * rstd * to_f32(norm[d]);
    }
    float best_logit = -INFINITY;
    int32_t best_id = -1;
    for (int32_t v = 0; v < vocab; ++v) {
        float acc = 0.f;
        const bf16* w = lm_head + v * hidden;
        for (int32_t d = 0; d < hidden; ++d) acc += normed[d] * to_f32(w[d]);
        if (acc > best_logit) {
            best_logit = acc;
            best_id = v;
        }
    }
    req_ids[m] = batch_ids[sampled_row];
    tokens[m] = best_id;
}

}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const int32_t slots = static_cast<int32_t>(in[0].shape[0]);
    const int32_t hidden = static_cast<int32_t>(in[0].shape[1]);
    const int32_t vocab = static_cast<int32_t>(in[2].shape[0]);
    const int32_t rows = static_cast<int32_t>(in[4].shape[0]);
    if (hidden > kMaxHidden) return OI_ERR_INVALID_ARG;
    if (slots == 0) return OI_OK;
    sample_owned_kernel<<<static_cast<unsigned>(slots), 1, 0, static_cast<cudaStream_t>(stream)>>>(
        data<bf16>(in[0]), data<bf16>(in[1]), data<bf16>(in[2]), data<int32_t>(in[3]), data<int32_t>(in[4]),
        data<int32_t>(in[5]), data<int32_t>(out[0]), data<int32_t>(out[1]), hidden, vocab, rows, a.eps);
    return launch_status();
}
