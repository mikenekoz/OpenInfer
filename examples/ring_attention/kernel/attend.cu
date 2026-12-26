// Causal attention of queries over the keys and values that this rank has, added to what they got from other
// ranks before. `offsets` are those of the queries' rows.
//
// The state of a query and head is a softmax that can be continued: with s the scores of all keys seen so far
// and m their maximum, sum exp(s - m) v [D], sum exp(s - m), m. It starts as 0, 0, -inf.
#include "striped.cuh"

OI_OP("f32 state[N, H, D + 2], bf16 q[N, H, D], cache bf16 k[S, Hk, D], cache bf16 v[S, Hk, D], i32 pages[B, M],"
      "i32 offsets[B + 1], i32 positions[N] -> f32 after[N, H, D + 2] over state")
OI_ATTRS {
    float scale;
    int32_t rank, size;
};

namespace oi {
namespace {

constexpr int kThreads = 128;  // also the keys taken at a time
constexpr int kMaxDim = 512;

__global__ void attend(const float* before, float* after, const __nv_bfloat16* q, const __nv_bfloat16* k,
                       const __nv_bfloat16* v, const int32_t* pages, const int32_t* offsets, const int32_t* positions,
                       int64_t rows, int64_t max_pages, int64_t heads, int64_t kv_heads, int64_t dim, int64_t k_stride,
                       int64_t v_stride, float scale, Stripe own) {
    __shared__ float query[kMaxDim], sum[kMaxDim], score[kThreads], top[kThreads / 32];
    const int tid = threadIdx.x;
    const int64_t n = blockIdx.x / heads, head = blockIdx.x % heads, width = dim + 2;
    const float* from = before + (n * heads + head) * width;
    float* to = after + (n * heads + head) * width;
    for (int64_t d = tid; d < dim; d += kThreads) {
        query[d] = to_f32(q[(n * heads + head) * dim + d]);
        sum[d] = from[d];
    }
    float total = from[dim], best = from[dim + 1];
    const int64_t row = row_of(offsets, rows, n);
    // the keys at positions up to the query's own
    const int64_t keys = row == rows ? 0 : own.before(positions[n] + 1);
    const int64_t in_unit = (head * kv_heads / heads) * dim;
    __syncthreads();
    for (int64_t first = 0; first < keys; first += kThreads) {
        const int64_t here = keys - first < kThreads ? keys - first : kThreads;
        const auto at = [&](int64_t j, int64_t stride) {
            return pages[row * max_pages + (first + j) / own.block] * stride + (first + j) % own.block * kv_heads * dim + in_unit;
        };
        float s = -INFINITY;
        if (tid < here) {
            const __nv_bfloat16* key = k + at(tid, k_stride);
            s = 0.f;
            for (int64_t d = 0; d < dim; ++d) s += query[d] * to_f32(key[d]);
            s *= scale;
        }
        score[tid] = s;
        for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
        if (tid % 32 == 0) top[tid / 32] = s;
        __syncthreads();
        float now = best;
        for (float t : top) now = fmaxf(now, t);
        const float old = best == -INFINITY ? 0.f : expf(best - now);
        total *= old;
        for (int64_t j = 0; j < here; ++j) total += expf(score[j] - now);
        for (int64_t d = tid; d < dim; d += kThreads) {
            float x = sum[d] * old;
            for (int64_t j = 0; j < here; ++j) x += expf(score[j] - now) * to_f32(v[at(j, v_stride) + d]);
            sum[d] = x;
        }
        best = now;
        __syncthreads();
    }
    for (int64_t d = tid; d < dim; d += kThreads) to[d] = sum[d];
    if (tid == 0) to[dim] = total, to[dim + 1] = best;
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const oi_tensor_t &q = in[1], &k = in[2], &v = in[3], &pages = in[4];
    const int64_t n = q.shape[0], heads = q.shape[1], dim = q.shape[2], kv_heads = k.shape[2];
    if (heads % kv_heads != 0 || dim > kMaxDim) return OI_ERR_INVALID_ARG;
    if (n == 0) return OI_OK;
    using bf16 = __nv_bfloat16;
    attend<<<static_cast<unsigned>(n * heads), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        data<float>(in[0]), data<float>(out[0]), data<bf16>(q), data<bf16>(k), data<bf16>(v), data<int32_t>(pages),
        data<int32_t>(in[5]), data<int32_t>(in[6]), pages.shape[0], pages.shape[1], heads, kv_heads, dim, k.stride[0],
        v.stride[0], a.scale, Stripe{a.rank, a.size, k.shape[1]});
    return launch_status();
}
