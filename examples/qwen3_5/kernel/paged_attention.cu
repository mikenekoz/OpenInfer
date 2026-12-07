// paged_attention (f32, f16, bf16)
//   inputs: q [T, Hq, D], k_cache, v_cache [units, block_size, Hkv, D] (cache parts),
//           block_table [B, M], cu_seqlens [B + 1], kv_lens [B] (i32)
//   output: o [T, Hq, D]
//   attrs:  AttentionAttrs
// Query row j of sequence b (rows cu_seqlens[b] .. cu_seqlens[b+1], n_b of them) sees cached
// positions 0 ..= kv_lens[b] - n_b + j: kv_lens counts this step's tokens, already written by
// kv_write. Position p is in unit block_table[b, p / block_size]. Rows that see nothing, and
// rows past cu_seqlens[B] (padding), get zeros. GQA: query head h reads KV head h / (Hq / Hkv).
#include "common.cuh"
#include <math_constants.h>

namespace oi {
namespace {

// Python declaration: oi.Attrs(scale=oi.f32)
struct AttentionAttrs {
    float scale;
};

// The sequence a packed row belongs to, or `batch` for rows past the last sequence.
__device__ int64_t sequence_of(int64_t row, const int32_t* cu_seqlens, int64_t batch) {
    int64_t lo = 0, hi = batch;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (row < cu_seqlens[mid + 1]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

// One block per (row, query head), one thread per element of the head; online softmax in fp32.
template <class T>
__global__ void __launch_bounds__(1024) paged_attention_kernel(
    const T* q, const T* k_cache, const T* v_cache, const int32_t* table, const int32_t* cu_seqlens,
    const int32_t* kv_lens, T* o, int64_t hq, int64_t hkv, int64_t dim, int64_t block_size, int64_t k_stride,
    int64_t v_stride, int64_t batch, int64_t table_width, float scale) {
    const int d = threadIdx.x;
    const int64_t i = blockIdx.x;
    const int64_t row = i / hq, kv_head = (i % hq) / (hq / hkv);
    const int64_t b = sequence_of(row, cu_seqlens, batch);
    // positions after this row's own token belong to later rows of the same sequence
    const int64_t count = b < batch ? kv_lens[b] - (cu_seqlens[b + 1] - row - 1) : 0;
    const float query = d < dim ? to_f32(q[i * dim + d]) : 0.f;
    float max_score = -CUDART_INF_F, sum = 0.f, acc = 0.f;
    for (int64_t p = 0; p < count; ++p) {
        const int64_t unit = table[b * table_width + p / block_size];
        const int64_t offset = ((p % block_size) * hkv + kv_head) * dim + d;
        const float product = d < dim ? query * to_f32(k_cache[unit * k_stride + offset]) : 0.f;
        const float score = scale * block_sum(product);
        const float next_max = fmaxf(max_score, score);
        const float rescale = expf(max_score - next_max), weight = expf(score - next_max);
        sum = sum * rescale + weight;
        if (d < dim) acc = acc * rescale + weight * to_f32(v_cache[unit * v_stride + offset]);
        max_score = next_max;
    }
    if (d < dim) o[i * dim + d] = from_f32<T>(count > 0 ? acc / sum : 0.f);
}

template <class T>
int32_t run_paged_attention(const oi_tensor_t* in, oi_tensor_t* out, float scale, cudaStream_t stream) {
    const oi_tensor_t &q = in[0], &kc = in[1], &vc = in[2], &table = in[3], &cu = in[4], &lens = in[5];
    const oi_tensor_t& o = out[0];
    if (!dtypes_are(in, 3, DTypeOf<T>::value) || !dtypes_are(in + 3, 3, OI_DTYPE_I32) ||
        o.dtype != DTypeOf<T>::value || !valid_kv_caches(kc, vc))
        return OI_ERR_INVALID_ARG;
    if (q.ndim != 3 || o.ndim != 3 || table.ndim != 2 || cu.ndim != 1 || lens.ndim != 1) return OI_ERR_INVALID_ARG;
    const int64_t rows = q.shape[0], hq = q.shape[1], dim = q.shape[2], batch = table.shape[0];
    if (hq == 0 || hq % kc.shape[2] != 0 || dim != kc.shape[3] || dim > 1024 || o.shape[0] != rows ||
        o.shape[1] != hq || o.shape[2] != dim || cu.shape[0] != batch + 1 || lens.shape[0] != batch ||
        !is_contiguous(q) || !is_contiguous(o) || !is_contiguous(table) || !is_contiguous(cu) ||
        !is_contiguous(lens))
        return OI_ERR_INVALID_ARG;

    if (rows == 0) return OI_OK;
    const int threads = static_cast<int>((dim + 31) / 32) * 32;
    paged_attention_kernel<T><<<static_cast<unsigned>(rows * hq), threads, 0, stream>>>(
        static_cast<const T*>(q.data), static_cast<const T*>(kc.data), static_cast<const T*>(vc.data),
        static_cast<const int32_t*>(table.data), static_cast<const int32_t*>(cu.data),
        static_cast<const int32_t*>(lens.data), static_cast<T*>(o.data), hq, kc.shape[2], dim, kc.shape[1],
        kc.stride[0], vc.stride[0], batch, table.shape[1], scale);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t, void* stream) {
    if (n_in != 6 || n_out != 1 || attrs == nullptr || attrs_len != sizeof(oi::AttentionAttrs))
        return OI_ERR_INVALID_ARG;
    const float scale = static_cast<const oi::AttentionAttrs*>(attrs)->scale;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_paged_attention<decltype(t)>(in, out, scale, static_cast<cudaStream_t>(stream));
    });
}
