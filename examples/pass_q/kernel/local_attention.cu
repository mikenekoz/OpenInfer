// Local GQA causal attention of `q` (which originated on `owner`) against THIS rank's local KV shard.
// Produces locally normalized BF16 `out [M, H, D]` and FP32 `lse [M, H]` (`-inf` when no local keys <= q_pos).
#include "common.cuh"

OI_OP("bf16 q[M, H, D], i32 q_id[M], cache bf16 k[block, Hk, D], cache bf16 v[block, Hk, D], i32 pages[B, Pmax],"
      "i32 offsets[B + 1], i32 positions[N], i32 batch_ids[B]"
      " -> bf16 out[M, H, D], f32 lse[M, H]")
OI_ATTRS {
    int32_t owner, rank, size;
    float scale;
};

namespace {

constexpr int kMaxDim = 128;

__global__ void local_attention_kernel(const pass_q::bf16* q, const int32_t* q_id, const pass_q::bf16* k_cache,
                                       const pass_q::bf16* v_cache, const int32_t* pages, const int32_t* offsets,
                                       const int32_t* positions, const int32_t* batch_ids, pass_q::bf16* out,
                                       float* lse, int32_t heads, int32_t kv_heads, int32_t dim, int32_t block,
                                       int32_t rows, int32_t max_pages, int64_t k_unit_stride, int64_t v_unit_stride,
                                       int32_t owner, int32_t rank, int32_t size, float scale) {
    using namespace pass_q;
    const int32_t m = blockIdx.x / heads;
    const int32_t head = blockIdx.x % heads;
    const int32_t kv_head = head * kv_heads / heads;
    const int32_t bid = q_id[m];
    bf16* dst = out + (m * heads + head) * dim;

    if (bid < 0) {
        for (int32_t d = 0; d < dim; ++d) dst[d] = from_f32(0.f);
        lse[m * heads + head] = -INFINITY;
        return;
    }

    // Find active batch row `b` matching `bid` and the `occ`-th token owned by `owner` in that row.
    int32_t row = -1;
    for (int32_t b = 0; b < rows; ++b) {
        if (offsets[b] < offsets[b + 1] && batch_ids[b] == bid) {
            row = b;
            break;
        }
    }
    if (row < 0) __trap();

    int32_t occ = 0;
    for (int32_t j = 0; j < m; ++j) {
        if (q_id[j] == bid) ++occ;
    }
    int32_t q_pos = -1;
    int32_t seen = 0;
    for (int32_t t = offsets[row]; t < offsets[row + 1]; ++t) {
        if (owner_of(bid, positions[t], size) == owner) {
            if (seen == occ) {
                q_pos = positions[t];
                break;
            }
            ++seen;
        }
    }
    if (q_pos < 0) __trap();

    float q_vec[kMaxDim];
    float acc[kMaxDim];
    for (int32_t d = 0; d < dim; ++d) {
        q_vec[d] = to_f32(q[(m * heads + head) * dim + d]);
        acc[d] = 0.f;
    }

    float max_s = -INFINITY;
    float sum_exp = 0.f;
    const int64_t kv_width = static_cast<int64_t>(kv_heads) * dim;

    for (int64_t step_k = 0;; ++step_k) {
        const int64_t p = local_kv_pos(step_k, rank, bid, size);
        if (p > q_pos) break;
        const int64_t page_idx = step_k / block;
        if (page_idx >= max_pages) __trap();
        const int32_t unit = pages[row * max_pages + page_idx];
        const int64_t in_unit = step_k % block;
        const bf16* k_ptr = k_cache + unit * k_unit_stride + in_unit * kv_width + kv_head * dim;
        const bf16* v_ptr = v_cache + unit * v_unit_stride + in_unit * kv_width + kv_head * dim;

        float score = 0.f;
        for (int32_t d = 0; d < dim; ++d) {
            score += q_vec[d] * to_f32(k_ptr[d]);
        }
        score *= scale;

        if (score > max_s) {
            const float rescale = expf(max_s - score);
            max_s = score;
            sum_exp = sum_exp * rescale + 1.f;
            for (int32_t d = 0; d < dim; ++d) acc[d] = acc[d] * rescale + to_f32(v_ptr[d]);
        } else {
            const float w = expf(score - max_s);
            sum_exp += w;
            for (int32_t d = 0; d < dim; ++d) acc[d] += w * to_f32(v_ptr[d]);
        }
    }

    if (sum_exp == 0.f) {
        for (int32_t d = 0; d < dim; ++d) dst[d] = from_f32(0.f);
        lse[m * heads + head] = -INFINITY;
    } else {
        const float inv = 1.f / sum_exp;
        for (int32_t d = 0; d < dim; ++d) dst[d] = from_f32(acc[d] * inv);
        lse[m * heads + head] = max_s + logf(sum_exp);
    }
}

}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const int32_t slots = static_cast<int32_t>(in[0].shape[0]);
    const int32_t heads = static_cast<int32_t>(in[0].shape[1]);
    const int32_t dim = static_cast<int32_t>(in[0].shape[2]);
    const int32_t block = static_cast<int32_t>(in[2].shape[1]);
    const int32_t kv_heads = static_cast<int32_t>(in[2].shape[2]);
    const int32_t rows = static_cast<int32_t>(in[4].shape[0]);
    const int32_t max_pages = static_cast<int32_t>(in[4].shape[1]);
    if (dim > kMaxDim || kv_heads <= 0 || heads % kv_heads != 0 || block <= 0 || a.size <= 0)
        return OI_ERR_INVALID_ARG;
    if (slots == 0) return OI_OK;
    local_attention_kernel<<<static_cast<unsigned>(slots * heads), 1, 0, static_cast<cudaStream_t>(stream)>>>(
        data<bf16>(in[0]), data<int32_t>(in[1]), data<bf16>(in[2]), data<bf16>(in[3]), data<int32_t>(in[4]),
        data<int32_t>(in[5]), data<int32_t>(in[6]), data<int32_t>(in[7]), data<bf16>(out[0]), data<float>(out[1]),
        heads, kv_heads, dim, block, rows, max_pages, in[2].stride[0], in[3].stride[0], a.owner, a.rank, a.size,
        a.scale);
    return launch_status();
}
