// The first half of a vision block: every patch attends to all of its image, with 2D rotary positions.
//
//   x = layernorm(h);  q, k, v = x qkv^T + qkv_bias;  q, k = rope(q, k; hw)
//   y = attention(q, k, v) o^T + o_bias + h
//
// `hw` is each patch's row and column. An item is `per_item` patches, a multiple of 4; image b has the items
// offsets[b] .. offsets[b + 1].
#include "common.cuh"
#include "gemm.cuh"
#include "vision.cuh"

OI_OP("bf16 h[N, H], bf16 norm[H], bf16 norm_bias[H], bf16 qkv[3 * H, H], bf16 qkv_bias[3 * H], bf16 o[H, H],"
      "bf16 o_bias[H], i32 hw[N, 2], i32 offsets[B + 1] -> bf16 y[N, H] over h")
OI_ATTRS {
    int32_t heads, per_item;
    float theta, eps;
};

namespace oi {
namespace {

// D is 64. The first quarter of the pairs (d, d + D/2) rotates by the row, the next by the column.
//
// The attention is computed in tiles, scores never leaving the registers: a block has 64 queries,
// 16 per warp, and goes through the keys 64 at a time. Tensor cores do both products
// (m16n8k16, fp32 accumulators); the weights a warp gets from the first are laid out as the second
// takes them.
constexpr int kDim = 64;
constexpr int kRows = 64;   // queries per block, 16 per warp
constexpr int kKeys = 64;   // keys per round
constexpr int kThreads = kRows / 16 * 32;
constexpr int kN = 8;       // columns of an mma: 64 of them take kKeys / kN

// One block per patch. Rotate q and k and store each head's rows together, v transposed.
// Each lane rotates the same pair in every head it visits, for both q and k.
__global__ void split_kernel(const bf16* qkv, const int32_t* hw, bf16* out, int n, int heads, float theta) {
    constexpr int half = kDim / 2, quarter = kDim / 4;
    int row = blockIdx.x, j = threadIdx.x % half;
    float freq = powf(theta, -float(j % quarter) / quarter);
    float s, c;
    sincosf(hw[2 * row + (j >= quarter)] * freq, &s, &c);

    qkv += row * 3 * heads * kDim;
    for (int head = threadIdx.x / half; head < heads; head += blockDim.x / half) {
        for (int part = 0; part < 2; ++part) {
            int at = (part * heads + head) * kDim + j;
            float x0 = to_f32(qkv[at]), x1 = to_f32(qkv[at + half]);
            bf16* dst = out + ((part * heads + head) * n + row) * kDim;
            dst[j] = from_f32<bf16>(x0 * c - x1 * s);
            dst[j + half] = from_f32<bf16>(x1 * c + x0 * s);
        }
        int at = (2 * heads + head) * kDim + j;
        out[at * n + row] = qkv[at];
        out[(at + half) * n + row] = qkv[at + half];
    }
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
// The rows of a block are of one image, whose keys it goes through from the first on: so what a patch gets does
// not depend on the other images of the call. The grid has room for one block more per image, as each can end
// with one that is not full.
__global__ void attention_kernel(const bf16* __restrict__ qkv, const int32_t* __restrict__ cu, bf16* __restrict__ o,
                                 int n, int heads, int images, int per_item, float scale) {
    __shared__ uint2 k_smem[kKeys * kDim / 4];   // [key][d]
    __shared__ uint2 v_smem[kDim * kKeys / 4];   // [d][key]
    const auto* ks = reinterpret_cast<const uint32_t*>(k_smem);
    const auto* vs = reinterpret_cast<const uint32_t*>(v_smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane / 4, pair = lane % 4;
    const int head = blockIdx.x;
    // blocks are counted through the images, first to last
    int tile = blockIdx.y, image = 0;
    for (; image < images; ++image) {
        const int tiles = ((cu[image + 1] - cu[image]) * per_item + kRows - 1) / kRows;
        if (tile < tiles) break;
        tile -= tiles;
    }
    if (image == images) return;
    const int first = cu[image] * per_item, end = cu[image + 1] * per_item;  // the image's patches
    const bf16* q = qkv + head * n * kDim;
    const auto* k = reinterpret_cast<const uint2*>(qkv + (heads + head) * n * kDim);
    const bf16* v = qkv + (2 * heads + head) * n * kDim;

    // this thread's two rows; in the image's last block they can be past its end
    int row[2];
    for (int i = 0; i < 2; ++i) row[i] = first + tile * kRows + 16 * warp + group + 8 * i;

    uint32_t qa[kDim / 16][4];
    for (int d = 0; d < kDim / 16; ++d)
        for (int i = 0; i < 4; ++i) {
            const int r = row[i % 2];
            const bf16* at = q + r * kDim + 16 * d + 8 * (i / 2) + 2 * pair;
            qa[d][i] = r < end ? *reinterpret_cast<const uint32_t*>(at) : 0u;
        }

    float acc[kDim / kN][4] = {};
    float top[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};
    for (int c = first; c < end; c += kKeys) {
        const int count = min(end - c, kKeys);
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
                const uint32_t rhs[2] = {kr[8 * d + pair], kr[8 * d + pair + 4]};
                mma(s[j], Fragment{{qa[d][0], qa[d][1], qa[d][2], qa[d][3]}}, rhs[0], rhs[1]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key = c + j * kN + 2 * pair + i % 2;
                s[j][i] = key < end ? s[j][i] * scale : -INFINITY;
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
                // -inf leaves out what is past the image's last key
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
                const uint32_t rhs[2] = {vr[8 * j + pair], vr[8 * j + pair + 4]};
                mma(acc[d], Fragment{{a[0], a[1], a[2], a[3]}}, rhs[0], rhs[1]);
            }
        }
    }
    for (int d = 0; d < kDim / kN; ++d)
        for (int i = 0; i < 4; i += 2) {
            const int r = row[i / 2];
            if (r >= end) continue;  // the next image's, which another block computes
            bf16* out = o + (r * heads + head) * kDim + d * kN + 2 * pair;
            *reinterpret_cast<uint32_t*>(out) = pack(acc[d][i] / sum[i / 2], acc[d][i + 1] / sum[i / 2]);
        }
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void*, size_t) {
    return 6 * oi::numel(in[0]) * sizeof(oi::bf16);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    int N = in[0].shape[0], H = in[0].shape[1], images = in[8].shape[0] - 1;
    if (a.heads < 1 || H != a.heads * kDim || a.per_item < 4 || a.per_item % 4 || N % a.per_item)
        return OI_ERR_INVALID_ARG;
    if (!N) return OI_OK;

    auto s = static_cast<cudaStream_t>(stream);
    const bf16* h = data<bf16>(in[0]);
    bf16* qkv = static_cast<bf16*>(workspace);  // [N, 3, heads, D], then attention's output [N, H]
    bf16* split = qkv + 3 * N * H;            // normalized patches, then q, k [heads, N, D] and v [heads, D, N]

    layer_norm<<<N, 256, 0, s>>>(h, data<bf16>(in[1]), data<bf16>(in[2]), split, H, a.eps);
    gemm(split, data<bf16>(in[3]), qkv, N, 3 * H, H, s, nullptr, data<bf16>(in[4]));
    split_kernel<<<N, 256, 0, s>>>(qkv, data<int32_t>(in[7]), split, N, a.heads, a.theta);
    dim3 grid(a.heads, (N + kRows - 1) / kRows + images);
    attention_kernel<<<grid, kThreads, 0, s>>>(split, data<int32_t>(in[8]), qkv, N, a.heads, images,
                                               a.per_item, 1.f / sqrtf(float(kDim)));
    gemm(qkv, data<bf16>(in[5]), data<bf16>(out[0]), N, H, H, s, h, data<bf16>(in[6]));
    return launch_status();
}
