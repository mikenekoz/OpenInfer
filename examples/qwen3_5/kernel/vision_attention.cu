// vision_attention (bf16): bidirectional attention within each image, with 2D rotary positions
//   inputs: qkv [N, 3, H, D] (bf16; the projection without its bias), bias [3 * H * D] (bf16),
//           hw [N, 2] (i32; each patch's row and column), cu_items [B + 1] (i32)
//   outputs: o [N, H * D] (bf16)
//   attrs: VisionAttentionAttrs. An item is `per_item` patches, a multiple of 4; image b has the
//          items cu_items[b] .. cu_items[b + 1].
//   workspace: q and k (rotated) [H, N, D], v [H, D, N], all bf16
//
// D is 64. The first quarter of the pairs (d, d + D/2) rotates by the row, the next by the column.
//
// The attention is computed in tiles, scores never leaving the registers: a block has 64 queries,
// 16 per warp, and goes through the keys 64 at a time. Tensor cores do both products
// (m16n8k16, fp32 accumulators); the weights a warp gets from the first are laid out as the second
// takes them.
#include "common.cuh"

namespace oi {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kDim = 64;
constexpr int kRows = 64;   // queries per block, 16 per warp
constexpr int kKeys = 64;   // keys per round
constexpr int kThreads = kRows / 16 * 32;
constexpr int kN = 8;       // columns of an mma: 64 of them take kKeys / kN

// Python declaration: oi.Attrs(theta=oi.f32, per_item=oi.i32)
struct VisionAttentionAttrs {
    float theta;
    int32_t per_item;
};

// One block per patch: add the bias, rotate q and k, and store each head's rows together, v
// transposed.
__global__ void split_kernel(const bf16* __restrict__ qkv, const bf16* __restrict__ bias,
                             const int32_t* __restrict__ hw, bf16* __restrict__ out, int64_t n, int64_t heads,
                             int64_t dim, float theta) {
    const int64_t row = blockIdx.x, half = dim / 2, quarter = dim / 4;
    const bf16* in = qkv + row * 3 * heads * dim;
    for (int64_t e = threadIdx.x; e < 3 * heads * half; e += blockDim.x) {
        const int64_t part = e / (heads * half), head = e / half % heads, j = e % half;
        const int64_t at = (part * heads + head) * dim + j;
        const float x0 = to_f32(from_f32<bf16>(to_f32(in[at]) + to_f32(bias[at])));
        const float x1 = to_f32(from_f32<bf16>(to_f32(in[at + half]) + to_f32(bias[at + half])));
        float y0 = x0, y1 = x1;
        if (part < 2) {
            const float freq = powf(theta, -static_cast<float>(j % quarter) / static_cast<float>(quarter));
            float s, c;
            sincosf(static_cast<float>(hw[2 * row + (j >= quarter)]) * freq, &s, &c);
            y0 = x0 * c - x1 * s;
            y1 = x1 * c + x0 * s;
        }
        bf16* dst = out + (part * heads + head) * n * dim;
        if (part < 2) {
            dst[row * dim + j] = from_f32<bf16>(y0);
            dst[row * dim + j + half] = from_f32<bf16>(y1);
        } else {
            dst[j * n + row] = from_f32<bf16>(y0);
            dst[(j + half) * n + row] = from_f32<bf16>(y1);
        }
    }
}

// C += A B with A [16, 16], B [16, 8]. A thread of lane l has, of A, rows l / 4 and l / 4 + 8 at
// columns 2 (l % 4) and 2 (l % 4) + 1, then the same 8 columns on; of B, column l / 4 at those same
// rows; of C, its two rows at columns 2 (l % 4) and 2 (l % 4) + 1.
__device__ __forceinline__ void mma(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// The four lanes that share rows of an mma.
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// One block per (head, kRows patches). Softmax over the image's keys, a round at a time: `top` is a
// row's largest score so far, `sum` and `acc` its weights and weighted values relative to that.
// Rows of a block can belong to different images: it goes through the keys of all of them, and
// each row leaves out those of the others.
__global__ void attention_kernel(const bf16* __restrict__ qkv, const int32_t* __restrict__ cu, bf16* __restrict__ o,
                                 int64_t n, int64_t heads, int64_t images, int64_t per_item, float scale) {
    __shared__ uint2 k_smem[kKeys * kDim / 4];   // [key][d]
    __shared__ uint2 v_smem[kDim * kKeys / 4];   // [d][key]
    const auto* ks = reinterpret_cast<const uint32_t*>(k_smem);
    const auto* vs = reinterpret_cast<const uint32_t*>(v_smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane / 4, pair = lane % 4;
    const int64_t head = blockIdx.x, row0 = int64_t(blockIdx.y) * kRows;
    const bf16* q = qkv + head * n * kDim;
    const auto* k = reinterpret_cast<const uint2*>(qkv + (heads + head) * n * kDim);
    const bf16* v = qkv + (2 * heads + head) * n * kDim;

    // this thread's two rows, and the keys of their images
    int64_t row[2], first[2], last[2];
    for (int i = 0; i < 2; ++i) {
        row[i] = row0 + 16 * warp + group + 8 * i;
        const int64_t item = (row[i] < n ? row[i] : n - 1) / per_item;
        int64_t lo = 0, hi = images - 1;
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (cu[mid] <= item) lo = mid; else hi = mid - 1;
        }
        first[i] = cu[lo] * per_item;
        last[i] = cu[lo + 1] * per_item;
    }
    // the block's: threads 0 and the last have its first and last row
    __shared__ int64_t range[2];
    if (threadIdx.x == 0) range[0] = first[0];
    if (threadIdx.x == kThreads - 1) range[1] = last[1];
    __syncthreads();
    const int64_t start = range[0], end = range[1];

    uint32_t qa[kDim / 16][4];
    for (int d = 0; d < kDim / 16; ++d)
        for (int i = 0; i < 4; ++i) {
            const int64_t r = row[i % 2];
            const bf16* at = q + r * kDim + 16 * d + 8 * (i / 2) + 2 * pair;
            qa[d][i] = r < n ? *reinterpret_cast<const uint32_t*>(at) : 0u;
        }

    float acc[kDim / kN][4] = {};
    float top[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};
    for (int64_t c = start; c < end; c += kKeys) {
        const int count = static_cast<int>(end - c < kKeys ? end - c : kKeys);
        __syncthreads();
        for (int e = threadIdx.x; e < kKeys * kDim / 4; e += kThreads) {
            const uint2 zero = make_uint2(0u, 0u);
            k_smem[e] = e < count * kDim / 4 ? k[c * (kDim / 4) + e] : zero;
            const int d = e / (kKeys / 4), key = e % (kKeys / 4) * 4;
            v_smem[e] = key < count ? *reinterpret_cast<const uint2*>(v + d * n + c + key) : zero;
        }
        __syncthreads();

        // scores [16, kKeys]
        float s[kKeys / kN][4] = {};
        float best[2] = {top[0], top[1]};
#pragma unroll
        for (int j = 0; j < kKeys / kN; ++j) {
            const uint32_t* kr = ks + (j * kN + group) * (kDim / 2);
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) {
                const uint32_t b[2] = {kr[8 * d + pair], kr[8 * d + pair + 4]};
                mma(s[j], qa[d], b);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t key = c + j * kN + 2 * pair + i % 2;
                s[j][i] = key >= first[i / 2] && key < last[i / 2] ? s[j][i] * scale : -INFINITY;
                best[i / 2] = fmaxf(best[i / 2], s[j][i]);
            }
        }
        float decay[2], added[2] = {0.f, 0.f};
        for (int i = 0; i < 2; ++i) {
            best[i] = quad_max(best[i]);
            decay[i] = best[i] == top[i] ? 1.f : __expf(top[i] - best[i]);
            top[i] = best[i];
        }
#pragma unroll
        for (int j = 0; j < kKeys / kN; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // -inf leaves out a key; a row none of whose keys came yet has no top either
                const float w = s[j][i] == -INFINITY ? 0.f : __expf(s[j][i] - top[i / 2]);
                s[j][i] = w;
                added[i / 2] += w;
            }
        for (int i = 0; i < 2; ++i) sum[i] = sum[i] * decay[i] + quad_sum(added[i]);

        // acc [16, kDim] += weights [16, kKeys] v [kKeys, kDim]
#pragma unroll
        for (int d = 0; d < kDim / kN; ++d) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[d][i] *= decay[i / 2];
            const uint32_t* vr = vs + (d * kN + group) * (kKeys / 2);
#pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                const uint32_t a[4] = {pack(s[2 * j][0], s[2 * j][1]), pack(s[2 * j][2], s[2 * j][3]),
                                       pack(s[2 * j + 1][0], s[2 * j + 1][1]), pack(s[2 * j + 1][2], s[2 * j + 1][3])};
                const uint32_t b[2] = {vr[8 * j + pair], vr[8 * j + pair + 4]};
                mma(acc[d], a, b);
            }
        }
    }
    for (int d = 0; d < kDim / kN; ++d)
        for (int i = 0; i < 4; i += 2) {
            const int64_t r = row[i / 2];
            if (r >= n) continue;
            bf16* out = o + (r * heads + head) * kDim + d * kN + 2 * pair;
            *reinterpret_cast<uint32_t*>(out) = pack(acc[d][i] / sum[i / 2], acc[d][i + 1] / sum[i / 2]);
        }
}

struct Shape {
    int64_t n, heads, dim, images;
};

bool shape_of(const oi_tensor_t* in, int32_t n_in, Shape* s) {
    if (n_in != 4 || in[0].ndim != 4 || in[0].shape[1] != 3 || in[3].ndim != 1) return false;
    *s = {in[0].shape[0], in[0].shape[2], in[0].shape[3], in[3].shape[0] - 1};
    return true;
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n_in, const void*, size_t) {
    oi::Shape s;
    if (!oi::shape_of(max_inputs, n_in, &s)) return 0;
    return static_cast<size_t>(3 * s.n * s.heads * s.dim) * sizeof(oi::bf16);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                         void* stream) {
    using namespace oi;
    Shape s;
    if (!shape_of(in, n_in, &s) || n_out != 1 || attrs_len != sizeof(VisionAttentionAttrs)) return OI_ERR_INVALID_ARG;
    const auto& a = *static_cast<const VisionAttentionAttrs*>(attrs);
    const oi_tensor_t &qkv = in[0], &bias = in[1], &hw = in[2], &cu = in[3], &o = out[0];
    if (!dtypes_are(in, 2, OI_DTYPE_BF16) || !dtypes_are(in + 2, 2, OI_DTYPE_I32) || o.dtype != OI_DTYPE_BF16 ||
        s.dim != kDim || s.images < 1 || a.per_item < 4 || a.per_item % 4 != 0 ||
        s.n % a.per_item != 0 || numel(bias) != 3 * s.heads * s.dim || hw.ndim != 2 || hw.shape[0] != s.n ||
        hw.shape[1] != 2 || numel(o) != s.n * s.heads * s.dim || !is_contiguous(qkv) || !is_contiguous(bias) ||
        !is_contiguous(hw) || !is_contiguous(cu) || !is_contiguous(o) ||
        ws_bytes < static_cast<size_t>(3 * s.n * s.heads * s.dim) * sizeof(bf16))
        return OI_ERR_INVALID_ARG;
    if (s.n == 0) return OI_OK;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    split_kernel<<<static_cast<unsigned>(s.n), 256, 0, cu_stream>>>(
        static_cast<const bf16*>(qkv.data), static_cast<const bf16*>(bias.data), static_cast<const int32_t*>(hw.data),
        static_cast<bf16*>(ws), s.n, s.heads, s.dim, a.theta);
    if (int32_t err = launch_status()) return err;
    const dim3 grid(static_cast<unsigned>(s.heads), static_cast<unsigned>((s.n + kRows - 1) / kRows));
    attention_kernel<<<grid, kThreads, 0, cu_stream>>>(
        static_cast<const bf16*>(ws), static_cast<const int32_t*>(cu.data), static_cast<bf16*>(o.data), s.n, s.heads,
        s.images, a.per_item, 1.f / sqrtf(static_cast<float>(kDim)));
    return launch_status();
}
