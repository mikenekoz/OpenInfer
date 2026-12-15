// full_attention (bf16): whole Qwen3 full-attention layer
//   inputs:
//     0: x           [T, H]               (bf16; stride[1] == 1, ld_x >= H and % 8 == 0 when T > 1)
//     1: w_qkv       [(Hq + 2*Hkv)*D, H]  (bf16; contiguous; q rows, then k rows, then v rows)
//     2: w_o         [H, Hq*D]            (bf16; contiguous)
//     3: w_qk_norm   [2*D]                (bf16; contiguous; q norm weight [0..D), k [D..2*D))
//     4: positions   [T]                  (i32; contiguous)
//     5: cu_seqlens  [B + 1]              (i32; contiguous; row b owns cu_seqlens[b]..cu_seqlens[b+1])
//     6: seq_lens    [B]                  (i32; contiguous; cached length including this step)
//     7: block_table [B, M]               (i32; contiguous; physical unit per logical block)
//     8: write_slots [T]                  (i32; contiguous; unit*block_size + offset; < 0 writes nothing)
//   outputs:
//     0: y           [T, H]               (bf16; contiguous)
//     1: k_cache     [units, block_size, Hkv, D] (bf16; cache part, read & written)
//     2: v_cache     [units, block_size, Hkv, D] (bf16; cache part, read & written)
//   attrs: none (H and Hq*D multiples of 8; D even <= 1024; tensor pointers & workspace 16-byte aligned)
//
//   semantics (HF Qwen3Attention):
//     [q|k|v] = x * w_qkv^T; q, k <- rmsnorm(eps=1e-6, weight w, no offset) -> NeoX RoPE (theta=1e6,
//     full D, fp32, rounded to bf16 once); k, v written to caches at write_slots (negative slots
//     skipped); causal GQA paged attention (scale = D^-0.5, rows past cu_seqlens[B] zeroed,
//     strictly batch-invariant 2-level reduction tree); y = o * w_o^T.
//
//   workspace:
//     [0 .. off_q)        qkv [T, (Hq + 2*Hkv)*D] in steps 1-2, reused as o [T, Hq, D] in steps 3-4
//     [off_q .. off_scr)  q [T, Hq, D] in steps 2-3
//     [off_scr .. end)    scratch shared by cuBLASLt GEMMs (<= 32 MiB) and Split-K attention (<= 36 MiB)
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../../qwen3_5/kernel/common.cuh"
#include "../../qwen3_5/kernel/paged_attention.cuh"
#include "gemm.cuh"

namespace oi {
namespace {

constexpr float kRmsNormEps = 1e-6f;
constexpr double kRopeTheta = 1e6;
constexpr int kNormWarpsPerBlock = 4;
constexpr int kNormThreads = kNormWarpsPerBlock * 32;
constexpr int kFastDim128 = 128;
constexpr int kPrefillRowsPerWarp = 2;

// Validated tensor geometry for a full_attention launch.
struct FullAttentionArgs {
    int64_t T;
    int64_t H;
    int64_t D;
    int64_t Hq;
    int64_t Hkv;
    int64_t q_dim;
    int64_t qkv_dim;
    int64_t B;
    int64_t M;
    int64_t units;
    int64_t block_size;
    int64_t ld_x;
};

int32_t check_full_attention(const oi_tensor_t* in, int32_t n_in, const oi_tensor_t* out,
                             int32_t n_out, size_t attrs_len, FullAttentionArgs* a) {
    if (n_in != 9 || n_out != 3 || attrs_len != 0) return OI_ERR_INVALID_ARG;
    if (!dtypes_are(in, 4, OI_DTYPE_BF16) || !dtypes_are(in + 4, 5, OI_DTYPE_I32) ||
        !dtypes_are(out, 3, OI_DTYPE_BF16))
        return OI_ERR_INVALID_ARG;

    const oi_tensor_t &x = in[0], &w_qkv = in[1], &w_o = in[2], &w_qk = in[3];
    const oi_tensor_t &pos = in[4], &cu = in[5], &lens = in[6], &table = in[7], &slots = in[8];
    const oi_tensor_t &y = out[0], &kc = out[1], &vc = out[2];

    if (x.ndim != 2 || w_qkv.ndim != 2 || w_o.ndim != 2 || w_qk.ndim != 1 || pos.ndim != 1 ||
        cu.ndim != 1 || lens.ndim != 1 || table.ndim != 2 || slots.ndim != 1 || y.ndim != 2 ||
        !valid_kv_caches(kc, vc))
        return OI_ERR_INVALID_ARG;

    const int64_t T = x.shape[0];
    const int64_t H = x.shape[1];
    if (T < 0 || H <= 0 || (H % 8) != 0) return OI_ERR_INVALID_ARG;

    const int64_t two_d = w_qk.shape[0];
    if (two_d <= 0 || (two_d % 2) != 0) return OI_ERR_INVALID_ARG;
    const int64_t D = two_d / 2;
    if ((D % 2) != 0 || D > 1024) return OI_ERR_INVALID_ARG;

    const int64_t q_dim = w_o.shape[1];
    if (w_o.shape[0] != H || q_dim <= 0 || (q_dim % D) != 0 || (q_dim % 8) != 0)
        return OI_ERR_INVALID_ARG;
    const int64_t Hq = q_dim / D;

    const int64_t qkv_dim = w_qkv.shape[0];
    if (w_qkv.shape[1] != H || qkv_dim <= q_dim || ((qkv_dim - q_dim) % (2 * D)) != 0)
        return OI_ERR_INVALID_ARG;
    const int64_t Hkv = (qkv_dim - q_dim) / (2 * D);
    if (Hkv <= 0 || (Hq % Hkv) != 0) return OI_ERR_INVALID_ARG;

    const int64_t units = kc.shape[0];
    const int64_t block_size = kc.shape[1];
    if (units < 0 || block_size <= 0 || kc.shape[2] != Hkv || kc.shape[3] != D)
        return OI_ERR_INVALID_ARG;

    const int64_t B = table.shape[0];
    const int64_t M = table.shape[1];
    if (B < 0 || M < 0 || M > INT64_MAX / block_size) return OI_ERR_INVALID_ARG;
    if (pos.shape[0] != T || slots.shape[0] != T || cu.shape[0] != B + 1 || lens.shape[0] != B ||
        y.shape[0] != T || y.shape[1] != H)
        return OI_ERR_INVALID_ARG;

    const int64_t ld_x = (T > 1) ? x.stride[0] : H;
    if (T > 0 && x.stride[1] != 1) return OI_ERR_INVALID_ARG;
    if (T > 1 && (ld_x < H || (ld_x % 8) != 0)) return OI_ERR_INVALID_ARG;
    if (!is_contiguous(w_qkv) || !is_contiguous(w_o) || !is_contiguous(w_qk) ||
        !is_contiguous(pos) || !is_contiguous(cu) || !is_contiguous(lens) ||
        !is_contiguous(table) || !is_contiguous(slots) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;

    if (!is_aligned_16(x.data) || !is_aligned_16(w_qkv.data) || !is_aligned_16(w_o.data) ||
        !is_aligned_16(y.data))
        return OI_ERR_INVALID_ARG;
    if (T > 0) {
        if (x.data == nullptr || w_qkv.data == nullptr || w_o.data == nullptr ||
            w_qk.data == nullptr || pos.data == nullptr || cu.data == nullptr ||
            slots.data == nullptr || y.data == nullptr)
            return OI_ERR_INVALID_ARG;
        if (B > 0 && lens.data == nullptr) return OI_ERR_INVALID_ARG;
        if (B > 0 && M > 0 && table.data == nullptr) return OI_ERR_INVALID_ARG;
        if (units > 0 && (kc.data == nullptr || vc.data == nullptr)) return OI_ERR_INVALID_ARG;
    }

    a->T = T;
    a->H = H;
    a->D = D;
    a->Hq = Hq;
    a->Hkv = Hkv;
    a->q_dim = q_dim;
    a->qkv_dim = qkv_dim;
    a->B = B;
    a->M = M;
    a->units = units;
    a->block_size = block_size;
    a->ld_x = ld_x;
    return OI_OK;
}

bool full_attention_layout(int64_t T, int64_t qkv_dim, int64_t q_dim, size_t* off_q,
                           size_t* off_scratch) {
    if (T <= 0 || qkv_dim <= 0 || q_dim <= 0) {
        *off_q = 0;
        *off_scratch = 0;
        return true;
    }
    const unsigned __int128 qkv_bytes =
        static_cast<unsigned __int128>(T) * static_cast<unsigned __int128>(qkv_dim) *
        sizeof(__nv_bfloat16);
    const unsigned __int128 q_bytes =
        static_cast<unsigned __int128>(T) * static_cast<unsigned __int128>(q_dim) *
        sizeof(__nv_bfloat16);
    const unsigned __int128 qkv_aligned =
        (qkv_bytes + 255u) & ~static_cast<unsigned __int128>(255u);
    const unsigned __int128 q_aligned =
        (q_bytes + 255u) & ~static_cast<unsigned __int128>(255u);
    const unsigned __int128 total = qkv_aligned + q_aligned;
    if (total > static_cast<unsigned __int128>(SIZE_MAX)) return false;
    *off_q = static_cast<size_t>(qkv_aligned);
    *off_scratch = static_cast<size_t>(total);
    return true;
}

// ---------- Fused QK-RMSNorm + NeoX RoPE + KV Cache Write ----------
// 1 warp (32 lanes) per (token, head) across all Hq + 2*Hkv heads:
//   - Q heads: fp32 RMSNorm -> NeoX RoPE -> single bf16 round -> workspace q[t, h, d]
//   - K heads: skip if slot invalid; else fp32 RMSNorm -> NeoX RoPE -> single bf16 round -> k_cache
//   - V heads: skip if slot invalid; else copy -> v_cache
__global__ void __launch_bounds__(kNormThreads) full_attn_qk_norm_rope_kv_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ w_qk_norm,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ write_slots,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
    int64_t units, int64_t block_size, int64_t k_stride, int64_t v_stride,
    float neg_two_log2_theta_over_d) {
    const int64_t total_heads = Hq + 2 * Hkv;
    const int64_t warp_id =
        static_cast<int64_t>(blockIdx.x) * kNormWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= T * total_heads) return;

    const int lane = threadIdx.x & 31;
    const int64_t t = warp_id / total_heads;
    const int64_t head = warp_id % total_heads;
    const __nv_bfloat16* src = qkv + (t * total_heads + head) * D;

    if (head >= Hq + Hkv) {
        const int32_t slot = write_slots[t];
        if (slot < 0 || static_cast<int64_t>(slot) / block_size >= units) return;
        const int64_t hv = head - Hq - Hkv;
        const int64_t unit = static_cast<int64_t>(slot) / block_size;
        const int64_t tok_off = static_cast<int64_t>(slot) % block_size;
        __nv_bfloat16* dst = v_cache + unit * v_stride + (tok_off * Hkv + hv) * D;
        for (int64_t d = lane; d < D; d += 32) dst[d] = src[d];
        return;
    }

    __nv_bfloat16* dst = nullptr;
    const __nv_bfloat16* w = nullptr;
    if (head < Hq) {
        dst = q_out + (t * Hq + head) * D;
        w = w_qk_norm;
    } else {
        const int32_t slot = write_slots[t];
        if (slot < 0 || static_cast<int64_t>(slot) / block_size >= units) return;
        const int64_t hk = head - Hq;
        const int64_t unit = static_cast<int64_t>(slot) / block_size;
        const int64_t tok_off = static_cast<int64_t>(slot) % block_size;
        dst = k_cache + unit * k_stride + (tok_off * Hkv + hk) * D;
        w = w_qk_norm + D;
    }

    const int64_t half = D >> 1;
    const float pos_f = static_cast<float>(positions[t]);

    if (half <= 128) {
        float x0[4], x1[4];
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t j = lane + static_cast<int64_t>(k) * 32;
            if (j < half) {
                const float v0 = to_f32(src[j]);
                const float v1 = to_f32(src[j + half]);
                x0[k] = v0;
                x1[k] = v1;
                ss = __fmaf_rn(v0, v0, __fmaf_rn(v1, v1, ss));
            }
        }
        const float inv = rsqrtf(warp_sum(ss) / static_cast<float>(D) + kRmsNormEps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t j = lane + static_cast<int64_t>(k) * 32;
            if (j < half) {
                const float q0 = x0[k] * inv * to_f32(w[j]);
                const float q1 = x1[k] * inv * to_f32(w[j + half]);
                const float inv_freq = exp2f(static_cast<float>(j) * neg_two_log2_theta_over_d);
                float s, c;
                sincosf(pos_f * inv_freq, &s, &c);
                dst[j] = from_f32<__nv_bfloat16>(q0 * c - q1 * s);
                dst[j + half] = from_f32<__nv_bfloat16>(q1 * c + q0 * s);
            }
        }
    } else {
        float ss = 0.f;
        for (int64_t j = lane; j < half; j += 32) {
            const float v0 = to_f32(src[j]);
            const float v1 = to_f32(src[j + half]);
            ss = __fmaf_rn(v0, v0, __fmaf_rn(v1, v1, ss));
        }
        const float inv = rsqrtf(warp_sum(ss) / static_cast<float>(D) + kRmsNormEps);
        for (int64_t j = lane; j < half; j += 32) {
            const float q0 = to_f32(src[j]) * inv * to_f32(w[j]);
            const float q1 = to_f32(src[j + half]) * inv * to_f32(w[j + half]);
            const float inv_freq = exp2f(static_cast<float>(j) * neg_two_log2_theta_over_d);
            float s, c;
            sincosf(pos_f * inv_freq, &s, &c);
            dst[j] = from_f32<__nv_bfloat16>(q0 * c - q1 * s);
            dst[j + half] = from_f32<__nv_bfloat16>(q1 * c + q0 * s);
        }
    }
}

// ---------- Fast Paged Attention for D == 128 (bf16, 16-byte aligned) ----------
// Uses the exact same chunk_size_for / group_chunks_for / 2-level merge tree and ascending
// butterfly dot-product order as paged_attention.cuh, guaranteeing strict batch invariance
// across Split-K decode, Single-Pass, and multi-warp Tiled-Q prefill.

// Bank-conflict-free shared-memory tile for 16 tokens x 128 bf16 (4 KiB per tile).
struct alignas(16) SmemTile128 {
    uint2 data[kSubTile][32];

    __device__ __forceinline__ void load_row_async(int t, int lane16,
                                                   const __nv_bfloat16* gmem_row) {
        cp_async_16(reinterpret_cast<uint4*>(data[t]) + lane16,
                    reinterpret_cast<const uint4*>(gmem_row) + lane16);
    }

    __device__ __forceinline__ void unpack(int t, int lane, float out[4]) const {
        const uint2 raw = data[t][lane];
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p[0]);
        const float2 f1 = __bfloat1622float2(p[1]);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    }
};

__device__ __forceinline__ void load_vec4_bf16(const __nv_bfloat16* ptr, int lane, float out[4]) {
    const uint2 raw = reinterpret_cast<const uint2*>(ptr)[lane];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
}

__device__ __forceinline__ void store_vec4_bf16(__nv_bfloat16* ptr, int lane, const float val[4]) {
    uint2 raw;
    auto* p = reinterpret_cast<__nv_bfloat162*>(&raw);
    p[0] = __halves2bfloat162(__float2bfloat16_rn(val[0]), __float2bfloat16_rn(val[1]));
    p[1] = __halves2bfloat162(__float2bfloat16_rn(val[2]), __float2bfloat16_rn(val[3]));
    reinterpret_cast<uint2*>(ptr)[lane] = raw;
}

__device__ __forceinline__ float dot4_partial(const float q[4], const float k[4]) {
    float s0 = __fmul_rn(q[0], k[0]);
    float s1 = __fmul_rn(q[1], k[1]);
    s0 = __fmaf_rn(q[2], k[2], s0);
    s1 = __fmaf_rn(q[3], k[3], s1);
    return __fadd_rn(s0, s1);
}

__device__ __forceinline__ float dot4_warp(const float q[4], const float k[4], float scale) {
    return __fmul_rn(scale, warp_sum_asc(dot4_partial(q, k)));
}

__device__ __forceinline__ void merge_chunk4(bool first_chunk, float& m, float& l, float acc[4],
                                             float mc, float lc, const float acc_c[4]) {
    if (first_chunk) {
        m = mc;
        l = lc;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc_c[i];
    } else {
        const float new_m = fmaxf(m, mc);
        const float s_old = (m == new_m) ? 1.f : expf(m - new_m);
        const float s_new = (mc == new_m) ? 1.f : expf(mc - new_m);
        l = __fmaf_rn(l, s_old, __fmul_rn(lc, s_new));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = __fmaf_rn(acc[i], s_old, __fmul_rn(acc_c[i], s_new));
        }
        m = new_m;
    }
}

// Lower half-warp loads K and upper half-warp loads V in parallel via 16-byte cp.async.
__device__ __forceinline__ void issue_kv_subtile_128(
    SmemTile128& smem_k, SmemTile128& smem_v, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ table_row,
    int64_t kv_head, int64_t hkv, int64_t block_size, int64_t k_stride, int64_t v_stride,
    int64_t p0, int tile_len, int warp, int lane, int num_warps) {
    const bool load_v = (lane >= 16);
    const int lane16 = lane & 15;
    SmemTile128& smem_dst = load_v ? smem_v : smem_k;
    if (block_size == kSubTile) {
        const int64_t unit = static_cast<int64_t>(table_row[p0 >> 4]);
        const __nv_bfloat16* unit_base =
            load_v ? (v_cache + unit * v_stride) : (k_cache + unit * k_stride);
        for (int t = warp; t < tile_len; t += num_warps) {
            const int64_t row_off = (static_cast<int64_t>(t) * hkv + kv_head) * kFastDim128;
            smem_dst.load_row_async(t, lane16, unit_base + row_off);
        }
    } else {
        const __nv_bfloat16* cache_base = load_v ? v_cache : k_cache;
        const int64_t c_stride = load_v ? v_stride : k_stride;
        for (int t = warp; t < tile_len; t += num_warps) {
            const int64_t p = p0 + t;
            const int64_t unit = static_cast<int64_t>(table_row[p / block_size]);
            const int64_t row_off = ((p % block_size) * hkv + kv_head) * kFastDim128;
            smem_dst.load_row_async(t, lane16, cache_base + unit * c_stride + row_off);
        }
    }
    cp_async_commit();
}

__device__ __forceinline__ void process_subtile_1row_d128(
    const SmemTile128& smem_k, const SmemTile128& smem_v, const float q_reg[4], int tile_len,
    float scale, int lane, bool& first_sub, float& m_chunk, float& l_chunk, float acc_chunk[4]) {
    float my_score = -CUDART_INF_F;
    if (tile_len == kSubTile) {
#pragma unroll
        for (int t0 = 0; t0 < kSubTile; t0 += 4) {
            float k0[4], k1[4], k2[4], k3[4];
            smem_k.unpack(t0 + 0, lane, k0);
            smem_k.unpack(t0 + 1, lane, k1);
            smem_k.unpack(t0 + 2, lane, k2);
            smem_k.unpack(t0 + 3, lane, k3);
            const float sum4 = reduce4_scatter(dot4_partial(q_reg, k0), dot4_partial(q_reg, k1),
                                               dot4_partial(q_reg, k2), dot4_partial(q_reg, k3),
                                               lane);
            if ((lane & ~3) == t0) my_score = __fmul_rn(scale, sum4);
        }
    } else {
        for (int t = 0; t < tile_len; ++t) {
            float k_f[4];
            smem_k.unpack(t, lane, k_f);
            const float s = dot4_warp(q_reg, k_f, scale);
            if (lane == t) my_score = s;
        }
    }

    const float tmax = subtile_max_warp(my_score, lane, tile_len);
    float next_m;
    if (first_sub) {
        next_m = tmax;
        l_chunk = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc_chunk[i] = 0.f;
        first_sub = false;
    } else {
        next_m = fmaxf(m_chunk, tmax);
        const float rescale = (m_chunk == next_m) ? 1.f : expf(m_chunk - next_m);
        l_chunk = __fmul_rn(l_chunk, rescale);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc_chunk[i] = __fmul_rn(acc_chunk[i], rescale);
    }

    const float my_w = (lane < tile_len) ? expf(my_score - next_m) : 0.f;
    if (tile_len == kSubTile) {
#pragma unroll
        for (int t = 0; t < kSubTile; ++t) {
            const float w = __shfl_sync(0xffffffffu, my_w, t);
            l_chunk = __fadd_rn(l_chunk, w);
            float v_f[4];
            smem_v.unpack(t, lane, v_f);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc_chunk[i] = __fmaf_rn(w, v_f[i], acc_chunk[i]);
        }
    } else {
        for (int t = 0; t < tile_len; ++t) {
            const float w = __shfl_sync(0xffffffffu, my_w, t);
            l_chunk = __fadd_rn(l_chunk, w);
            float v_f[4];
            smem_v.unpack(t, lane, v_f);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc_chunk[i] = __fmaf_rn(w, v_f[i], acc_chunk[i]);
        }
    }
    m_chunk = next_m;
}

// Split-K Pass 1 for D == 128 (paired with oi::launch_combine from paged_attention.cuh).
__global__ void __launch_bounds__(256) full_attn_splitk_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ table,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ kv_lens,
    float* __restrict__ ws_o, float2* __restrict__ ws_ml, int64_t hq, int64_t hkv,
    int64_t g_groups, int64_t block_size, int64_t k_stride, int64_t v_stride, int64_t batch,
    int64_t table_width, int64_t max_chunks, float scale) {
    const int64_t chunk_idx = blockIdx.x;
    const int64_t row = blockIdx.z;
    const int64_t b = sequence_of(row, cu_seqlens, batch);
    const int64_t count = visible_count(row, b, cu_seqlens, kv_lens, batch);
    if (count <= 0) return;

    const int64_t csize = chunk_size_for(count);
    const int64_t p_start = chunk_idx * csize;
    if (p_start >= count) return;
    const int64_t p_end = (p_start + csize < count) ? (p_start + csize) : count;

    __shared__ SmemTile128 smem_k[2];
    __shared__ SmemTile128 smem_v[2];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int64_t G = hq / hkv;
    const int64_t kv_head = blockIdx.y / g_groups;
    const int64_t g_idx = (blockIdx.y % g_groups) * kMaxWarps + warp;
    const bool valid_head = (g_idx < G);
    const int64_t h = kv_head * G + g_idx;
    const int32_t* table_row = table + b * table_width;

    const int first_len =
        static_cast<int>((p_end - p_start < kSubTile) ? (p_end - p_start) : kSubTile);
    issue_kv_subtile_128(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head, hkv,
                         block_size, k_stride, v_stride, p_start, first_len, warp, lane, num_warps);

    float q_reg[4];
    if (valid_head) {
        load_vec4_bf16(q + (row * hq + h) * kFastDim128, lane, q_reg);
    }

    float m_chunk = -CUDART_INF_F, l_chunk = 0.f;
    float acc_chunk[4] = {};
    bool first_sub = true;

    const int n_tiles = static_cast<int>((p_end - p_start + kSubTile - 1) / kSubTile);
    for (int s = 0; s < n_tiles; ++s) {
        const int cur = s & 1;
        const int64_t p0 = p_start + static_cast<int64_t>(s) * kSubTile;
        const int tile_len = static_cast<int>((p_end - p0 < kSubTile) ? (p_end - p0) : kSubTile);
        const bool has_next = (s + 1 < n_tiles);

        if (has_next) {
            const int nxt = (s + 1) & 1;
            const int64_t p_nxt = p0 + kSubTile;
            const int nxt_len =
                static_cast<int>((p_end - p_nxt < kSubTile) ? (p_end - p_nxt) : kSubTile);
            issue_kv_subtile_128(smem_k[nxt], smem_v[nxt], k_cache, v_cache, table_row, kv_head,
                                 hkv, block_size, k_stride, v_stride, p_nxt, nxt_len, warp, lane,
                                 num_warps);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (valid_head) {
            process_subtile_1row_d128(smem_k[cur], smem_v[cur], q_reg, tile_len, scale, lane,
                                      first_sub, m_chunk, l_chunk, acc_chunk);
        }
        if (has_next) __syncthreads();
    }

    if (valid_head) {
        const int64_t slot = (row * hq + h) * max_chunks + chunk_idx;
        float* dst_o = ws_o + slot * kFastDim128;
        reinterpret_cast<float4*>(dst_o)[lane] =
            make_float4(acc_chunk[0], acc_chunk[1], acc_chunk[2], acc_chunk[3]);
        if (lane == 0) ws_ml[slot] = make_float2(m_chunk, l_chunk);
    }
}

// Single-row helper for D == 128 shared by single-pass and prefill boundary tiles.
__device__ __forceinline__ void run_single_row_d128(
    SmemTile128* smem_k, SmemTile128* smem_v, const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache, const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ table, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ kv_lens, __nv_bfloat16* __restrict__ o, int64_t row,
    int64_t kv_head, int64_t h, bool active_head, int64_t hq, int64_t hkv, int64_t block_size,
    int64_t k_stride, int64_t v_stride, int64_t batch, int64_t table_width, float scale, int warp,
    int lane, int num_warps) {
    const int64_t b = sequence_of(row, cu_seqlens, batch);
    const int64_t count = visible_count(row, b, cu_seqlens, kv_lens, batch);
    if (count <= 0) {
        if (active_head) {
            const float z[4] = {0.f, 0.f, 0.f, 0.f};
            store_vec4_bf16(o + (row * hq + h) * kFastDim128, lane, z);
        }
        return;
    }

    const int32_t* table_row = table + b * table_width;
    const int first_len = static_cast<int>((count < kSubTile) ? count : kSubTile);
    issue_kv_subtile_128(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head, hkv,
                         block_size, k_stride, v_stride, 0, first_len, warp, lane, num_warps);

    float q_reg[4];
    if (active_head) {
        load_vec4_bf16(q + (row * hq + h) * kFastDim128, lane, q_reg);
    }

    const int subtiles_per_chunk = static_cast<int>(chunk_size_for(count) / kSubTile);
    const int chunks_per_group = static_cast<int>(group_chunks_for(count));
    const int n_tiles = static_cast<int>((count + kSubTile - 1) / kSubTile);

    float m_tot = -CUDART_INF_F, l_tot = 0.f, acc_tot[4] = {};
    float m_grp = -CUDART_INF_F, l_grp = 0.f, acc_grp[4] = {};
    float m_chunk = -CUDART_INF_F, l_chunk = 0.f, acc_chunk[4] = {};
    bool first_grp = true;
    bool first_in_grp = true;
    bool first_sub = true;
    int sub_in_chunk = 0;
    int chk_in_grp = 0;

    for (int s = 0; s < n_tiles; ++s) {
        const int cur = s & 1;
        const int64_t p0 = static_cast<int64_t>(s) * kSubTile;
        const int tile_len = static_cast<int>((count - p0 < kSubTile) ? (count - p0) : kSubTile);
        const bool has_next = (s + 1 < n_tiles);

        if (has_next) {
            const int nxt = (s + 1) & 1;
            const int64_t p_nxt = p0 + kSubTile;
            const int nxt_len =
                static_cast<int>((count - p_nxt < kSubTile) ? (count - p_nxt) : kSubTile);
            issue_kv_subtile_128(smem_k[nxt], smem_v[nxt], k_cache, v_cache, table_row, kv_head,
                                 hkv, block_size, k_stride, v_stride, p_nxt, nxt_len, warp, lane,
                                 num_warps);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (active_head) {
            process_subtile_1row_d128(smem_k[cur], smem_v[cur], q_reg, tile_len, scale, lane,
                                      first_sub, m_chunk, l_chunk, acc_chunk);
            ++sub_in_chunk;
            if (sub_in_chunk == subtiles_per_chunk || !has_next) {
                merge_chunk4(first_in_grp, m_grp, l_grp, acc_grp, m_chunk, l_chunk, acc_chunk);
                first_in_grp = false;
                first_sub = true;
                sub_in_chunk = 0;
                ++chk_in_grp;
                if (chk_in_grp == chunks_per_group || !has_next) {
                    merge_chunk4(first_grp, m_tot, l_tot, acc_tot, m_grp, l_grp, acc_grp);
                    first_grp = false;
                    first_in_grp = true;
                    chk_in_grp = 0;
                }
            }
        }
        if (has_next) __syncthreads();
    }

    if (active_head) {
        const float inv_l = __fdiv_rn(1.f, l_tot);
        float out_v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) out_v[i] = __fmul_rn(acc_tot[i], inv_l);
        store_vec4_bf16(o + (row * hq + h) * kFastDim128, lane, out_v);
    }
}

__global__ void __launch_bounds__(256) full_attn_single_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ table,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ kv_lens,
    __nv_bfloat16* __restrict__ o, int64_t hq, int64_t hkv, int64_t g_groups, int64_t block_size,
    int64_t k_stride, int64_t v_stride, int64_t batch, int64_t table_width, float scale) {
    __shared__ SmemTile128 smem_k[2];
    __shared__ SmemTile128 smem_v[2];

    const int64_t head_groups = hkv * g_groups;
    const int64_t row = static_cast<int64_t>(blockIdx.x) / head_groups;
    const int64_t hg = static_cast<int64_t>(blockIdx.x) % head_groups;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int64_t G = hq / hkv;
    const int64_t kv_head = hg / g_groups;
    const int64_t g_idx = (hg % g_groups) * kMaxWarps + warp;
    const bool valid_head = (g_idx < G);
    const int64_t h = kv_head * G + g_idx;

    run_single_row_d128(smem_k, smem_v, q, k_cache, v_cache, table, cu_seqlens, kv_lens, o, row,
                        kv_head, h, valid_head, hq, hkv, block_size, k_stride, v_stride, batch,
                        table_width, scale, warp, lane, num_warps);
}

// Multi-warp Tiled-Q prefill for D == 128: packs q_groups = 8 / g_warps query-row groups
// (2 rows per warp -> 8 rows/CTA at G=2) sharing 16 KiB of 2-stage cp.async KV SMEM, keeping
// all accumulators in registers while matching Split-K bit-for-bit per row.
__global__ void __launch_bounds__(256) full_attn_prefill_d128_bf16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ table,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ kv_lens,
    __nv_bfloat16* __restrict__ o, int64_t rows, int64_t hq, int64_t hkv, int64_t g_groups,
    int g_warps, int q_groups, int64_t block_size, int64_t k_stride, int64_t v_stride,
    int64_t batch, int64_t table_width, float scale) {
    __shared__ SmemTile128 smem_k[2];
    __shared__ SmemTile128 smem_v[2];

    const int bm_cta = q_groups * kPrefillRowsPerWarp;
    const int64_t head_groups = hkv * g_groups;
    const int64_t q_tiles = (rows + bm_cta - 1) / bm_cta;
    const int64_t tile_idx = (q_tiles - 1) - (static_cast<int64_t>(blockIdx.x) / head_groups);
    const int64_t hg = static_cast<int64_t>(blockIdx.x) % head_groups;
    const int64_t r_cta_base = tile_idx * bm_cta;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int q_grp = warp / g_warps;
    const int w_in_grp = warp % g_warps;

    const int64_t G = hq / hkv;
    const int64_t kv_head = hg / g_groups;
    const int64_t g_idx = (hg % g_groups) * kMaxWarps + w_in_grp;
    const bool valid_head = (g_idx < G);
    const int64_t h = kv_head * G + g_idx;

    bool can_share = (r_cta_base + bm_cta <= rows);
    int64_t b0 = batch;
    int64_t first_cnt = 0;
    int64_t max_count_cta = 0;
    if (can_share) {
        b0 = sequence_of(r_cta_base, cu_seqlens, batch);
        if (b0 >= batch || r_cta_base + bm_cta > static_cast<int64_t>(cu_seqlens[b0 + 1])) {
            can_share = false;
        } else {
            first_cnt = visible_count(r_cta_base, b0, cu_seqlens, kv_lens, batch);
            if (first_cnt <= 0) {
                can_share = false;
            } else {
                max_count_cta = first_cnt + bm_cta - 1;
            }
        }
    }

    if (!can_share) {
        for (int m = 0; m < bm_cta; ++m) {
            const int64_t r = r_cta_base + m;
            if (r < rows) {
                run_single_row_d128(smem_k, smem_v, q, k_cache, v_cache, table, cu_seqlens,
                                    kv_lens, o, r, kv_head, h, (q_grp == 0) && valid_head, hq, hkv,
                                    block_size, k_stride, v_stride, batch, table_width, scale,
                                    warp, lane, num_warps);
                __syncthreads();
            }
        }
        return;
    }

    const int32_t* table_row = table + b0 * table_width;
    const int n_tiles = static_cast<int>((max_count_cta + kSubTile - 1) / kSubTile);
    const int first_len = static_cast<int>((max_count_cta < kSubTile) ? max_count_cta : kSubTile);
    issue_kv_subtile_128(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head, hkv,
                         block_size, k_stride, v_stride, 0, first_len, warp, lane, num_warps);

    const int64_t r_w_base = r_cta_base + q_grp * kPrefillRowsPerWarp;
    int64_t cnt[kPrefillRowsPerWarp];
    int sub_per_chk[kPrefillRowsPerWarp];
    int chk_per_grp[kPrefillRowsPerWarp];
    int sub_in_chk[kPrefillRowsPerWarp] = {};
    int chk_in_grp[kPrefillRowsPerWarp] = {};
    float q_reg[kPrefillRowsPerWarp][4];
    float m_tot[kPrefillRowsPerWarp], l_tot[kPrefillRowsPerWarp], acc_tot[kPrefillRowsPerWarp][4];
    float m_grp[kPrefillRowsPerWarp], l_grp[kPrefillRowsPerWarp], acc_grp[kPrefillRowsPerWarp][4];
    float m_chk[kPrefillRowsPerWarp], l_chk[kPrefillRowsPerWarp], acc_chk[kPrefillRowsPerWarp][4];
    bool first_grp[kPrefillRowsPerWarp], first_in_grp[kPrefillRowsPerWarp],
        first_sub[kPrefillRowsPerWarp];

#pragma unroll
    for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
        cnt[m] = first_cnt + q_grp * kPrefillRowsPerWarp + m;
        sub_per_chk[m] = static_cast<int>(chunk_size_for(cnt[m]) / kSubTile);
        chk_per_grp[m] = static_cast<int>(group_chunks_for(cnt[m]));
        m_tot[m] = -CUDART_INF_F;
        l_tot[m] = 0.f;
        m_grp[m] = -CUDART_INF_F;
        l_grp[m] = 0.f;
        m_chk[m] = -CUDART_INF_F;
        l_chk[m] = 0.f;
        first_grp[m] = true;
        first_in_grp[m] = true;
        first_sub[m] = true;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc_tot[m][i] = 0.f;
            acc_grp[m][i] = 0.f;
            acc_chk[m][i] = 0.f;
        }
        if (valid_head) {
            load_vec4_bf16(q + ((r_w_base + m) * hq + h) * kFastDim128, lane, q_reg[m]);
        }
    }

    for (int s = 0; s < n_tiles; ++s) {
        const int cur = s & 1;
        const int64_t p0 = static_cast<int64_t>(s) * kSubTile;
        const int tile_len_max =
            static_cast<int>((max_count_cta - p0 < kSubTile) ? (max_count_cta - p0) : kSubTile);
        const bool has_next = (s + 1 < n_tiles);

        if (has_next) {
            const int nxt = (s + 1) & 1;
            const int64_t p_nxt = p0 + kSubTile;
            const int nxt_len = static_cast<int>(
                (max_count_cta - p_nxt < kSubTile) ? (max_count_cta - p_nxt) : kSubTile);
            issue_kv_subtile_128(smem_k[nxt], smem_v[nxt], k_cache, v_cache, table_row, kv_head,
                                 hkv, block_size, k_stride, v_stride, p_nxt, nxt_len, warp, lane,
                                 num_warps);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (valid_head && p0 < cnt[kPrefillRowsPerWarp - 1]) {
            if (p0 + kSubTile <= cnt[0]) {
                float my_score[kPrefillRowsPerWarp];
#pragma unroll
                for (int m = 0; m < kPrefillRowsPerWarp; ++m) my_score[m] = -CUDART_INF_F;

#pragma unroll
                for (int t0 = 0; t0 < kSubTile; t0 += 4) {
                    float k0[4], k1[4], k2[4], k3[4];
                    smem_k[cur].unpack(t0 + 0, lane, k0);
                    smem_k[cur].unpack(t0 + 1, lane, k1);
                    smem_k[cur].unpack(t0 + 2, lane, k2);
                    smem_k[cur].unpack(t0 + 3, lane, k3);
#pragma unroll
                    for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
                        const float sum4 = reduce4_scatter(
                            dot4_partial(q_reg[m], k0), dot4_partial(q_reg[m], k1),
                            dot4_partial(q_reg[m], k2), dot4_partial(q_reg[m], k3), lane);
                        if ((lane & ~3) == t0) my_score[m] = __fmul_rn(scale, sum4);
                    }
                }

                float my_w[kPrefillRowsPerWarp];
#pragma unroll
                for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
                    const float tmax = subtile_max_warp(my_score[m], lane, kSubTile);
                    float next_m;
                    if (first_sub[m]) {
                        next_m = tmax;
                        l_chk[m] = 0.f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) acc_chk[m][i] = 0.f;
                        first_sub[m] = false;
                    } else {
                        next_m = fmaxf(m_chk[m], tmax);
                        const float rescale = (m_chk[m] == next_m) ? 1.f : expf(m_chk[m] - next_m);
                        l_chk[m] = __fmul_rn(l_chk[m], rescale);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            acc_chk[m][i] = __fmul_rn(acc_chk[m][i], rescale);
                    }
                    my_w[m] = (lane < kSubTile) ? expf(my_score[m] - next_m) : 0.f;
                    m_chk[m] = next_m;
                }

#pragma unroll
                for (int t = 0; t < kSubTile; ++t) {
                    float v_f[4];
                    smem_v[cur].unpack(t, lane, v_f);
#pragma unroll
                    for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
                        const float w = __shfl_sync(0xffffffffu, my_w[m], t);
                        l_chk[m] = __fadd_rn(l_chk[m], w);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            acc_chk[m][i] = __fmaf_rn(w, v_f[i], acc_chk[m][i]);
                    }
                }
            } else {
                int tlen[kPrefillRowsPerWarp];
                float my_score[kPrefillRowsPerWarp];
#pragma unroll
                for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
                    const int64_t rem = cnt[m] - p0;
                    tlen[m] = (rem <= 0)
                                  ? 0
                                  : (rem < tile_len_max ? static_cast<int>(rem) : tile_len_max);
                    my_score[m] = -CUDART_INF_F;
                }
                const int w_max_len = tlen[kPrefillRowsPerWarp - 1];

                for (int t = 0; t < w_max_len; ++t) {
                    float k_f[4];
                    smem_k[cur].unpack(t, lane, k_f);
#pragma unroll
                    for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
                        if (t < tlen[m]) {
                            const float sc = dot4_warp(q_reg[m], k_f, scale);
                            if (lane == t) my_score[m] = sc;
                        }
                    }
                }

                float my_w[kPrefillRowsPerWarp];
#pragma unroll
                for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
                    if (tlen[m] > 0) {
                        const float tmax = subtile_max_warp(my_score[m], lane, tlen[m]);
                        float next_m;
                        if (first_sub[m]) {
                            next_m = tmax;
                            l_chk[m] = 0.f;
#pragma unroll
                            for (int i = 0; i < 4; ++i) acc_chk[m][i] = 0.f;
                            first_sub[m] = false;
                        } else {
                            next_m = fmaxf(m_chk[m], tmax);
                            const float rescale =
                                (m_chk[m] == next_m) ? 1.f : expf(m_chk[m] - next_m);
                            l_chk[m] = __fmul_rn(l_chk[m], rescale);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                acc_chk[m][i] = __fmul_rn(acc_chk[m][i], rescale);
                        }
                        my_w[m] = (lane < tlen[m]) ? expf(my_score[m] - next_m) : 0.f;
                        m_chk[m] = next_m;
                    } else {
                        my_w[m] = 0.f;
                    }
                }

                for (int t = 0; t < w_max_len; ++t) {
                    float v_f[4];
                    smem_v[cur].unpack(t, lane, v_f);
#pragma unroll
                    for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
                        if (t < tlen[m]) {
                            const float w = __shfl_sync(0xffffffffu, my_w[m], t);
                            l_chk[m] = __fadd_rn(l_chk[m], w);
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                acc_chk[m][i] = __fmaf_rn(w, v_f[i], acc_chk[m][i]);
                        }
                    }
                }
            }

#pragma unroll
            for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
                if (p0 < cnt[m]) {
                    ++sub_in_chk[m];
                    const bool row_done = (p0 + kSubTile >= cnt[m]);
                    if (sub_in_chk[m] == sub_per_chk[m] || row_done) {
                        merge_chunk4(first_in_grp[m], m_grp[m], l_grp[m], acc_grp[m], m_chk[m],
                                     l_chk[m], acc_chk[m]);
                        first_in_grp[m] = false;
                        first_sub[m] = true;
                        sub_in_chk[m] = 0;
                        ++chk_in_grp[m];
                        if (chk_in_grp[m] == chk_per_grp[m] || row_done) {
                            merge_chunk4(first_grp[m], m_tot[m], l_tot[m], acc_tot[m], m_grp[m],
                                         l_grp[m], acc_grp[m]);
                            first_grp[m] = false;
                            first_in_grp[m] = true;
                            chk_in_grp[m] = 0;
                        }
                    }
                }
            }
        }
        if (has_next) __syncthreads();
    }

    if (valid_head) {
#pragma unroll
        for (int m = 0; m < kPrefillRowsPerWarp; ++m) {
            const float inv_l = __fdiv_rn(1.f, l_tot[m]);
            float out_v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) out_v[i] = __fmul_rn(acc_tot[m][i], inv_l);
            store_vec4_bf16(o + ((r_w_base + m) * hq + h) * kFastDim128, lane, out_v);
        }
    }
}

int32_t run_attention_d128(const FullAttentionArgs& a, const __nv_bfloat16* q_ptr,
                           const oi_tensor_t& kc, const oi_tensor_t& vc, const oi_tensor_t& table,
                           const oi_tensor_t& cu, const oi_tensor_t& lens, __nv_bfloat16* o_ptr,
                           float scale, void* scratch, size_t scratch_bytes, cudaStream_t stream) {
    const int64_t max_kv = a.M * a.block_size;
    const int64_t max_chunks = max_chunks_for(max_kv);
    size_t o_aligned = 0, need_ws = 0;
    const bool ws_ok = split_workspace_layout(a.T, a.Hq, a.D, max_chunks, &o_aligned, &need_ws);
    const bool use_splitk = ws_ok && a.T <= kMaxSplitRows && max_chunks > 1 && scratch != nullptr &&
                            scratch_bytes >= need_ws && is_aligned_16(scratch);

    const int64_t G = a.Hq / a.Hkv;
    const int64_t g_groups = (G + kMaxWarps - 1) / kMaxWarps;
    const int g_warps = static_cast<int>(G < kMaxWarps ? G : kMaxWarps);

    if (use_splitk) {
        auto* ws_o = static_cast<float*>(scratch);
        auto* ws_ml = reinterpret_cast<float2*>(static_cast<char*>(scratch) + o_aligned);
        const dim3 grid1(static_cast<unsigned>(max_chunks),
                         static_cast<unsigned>(a.Hkv * g_groups), static_cast<unsigned>(a.T));
        full_attn_splitk_d128_bf16_kernel<<<grid1, g_warps * 32, 0, stream>>>(
            q_ptr, static_cast<const __nv_bfloat16*>(kc.data),
            static_cast<const __nv_bfloat16*>(vc.data), static_cast<const int32_t*>(table.data),
            static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data), ws_o,
            ws_ml, a.Hq, a.Hkv, g_groups, a.block_size, kc.stride[0], vc.stride[0], a.B, a.M,
            max_chunks, scale);
        if (int32_t err = launch_status()) return err;

        return launch_combine<__nv_bfloat16>(ws_o, ws_ml, static_cast<const int32_t*>(cu.data),
                                             static_cast<const int32_t*>(lens.data), o_ptr, a.T,
                                             a.Hq, a.D, a.B, max_chunks, stream);
    }

    if (a.T >= kPrefillRowsPerWarp && a.T > a.B) {
        const int q_groups = kMaxWarps / g_warps;
        const int bm_cta = q_groups * kPrefillRowsPerWarp;
        const int64_t q_tiles = (a.T + bm_cta - 1) / bm_cta;
        const unsigned grid = static_cast<unsigned>(q_tiles * a.Hkv * g_groups);
        const int threads = q_groups * g_warps * 32;
        full_attn_prefill_d128_bf16_kernel<<<grid, threads, 0, stream>>>(
            q_ptr, static_cast<const __nv_bfloat16*>(kc.data),
            static_cast<const __nv_bfloat16*>(vc.data), static_cast<const int32_t*>(table.data),
            static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data), o_ptr,
            a.T, a.Hq, a.Hkv, g_groups, g_warps, q_groups, a.block_size, kc.stride[0], vc.stride[0],
            a.B, a.M, scale);
        return launch_status();
    }

    const unsigned grid = static_cast<unsigned>(a.T * a.Hkv * g_groups);
    full_attn_single_d128_bf16_kernel<<<grid, g_warps * 32, 0, stream>>>(
        q_ptr, static_cast<const __nv_bfloat16*>(kc.data),
        static_cast<const __nv_bfloat16*>(vc.data), static_cast<const int32_t*>(table.data),
        static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data), o_ptr, a.Hq,
        a.Hkv, g_groups, a.block_size, kc.stride[0], vc.stride[0], a.B, a.M, scale);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n_inputs, const void*,
                              size_t attrs_len) {
    if (max_inputs == nullptr || n_inputs != 9 || attrs_len != 0) return 0;
    if (max_inputs[0].ndim != 2 || max_inputs[1].ndim != 2 || max_inputs[2].ndim != 2) return 0;
    const int64_t T = max_inputs[0].shape[0];
    const int64_t qkv_dim = max_inputs[1].shape[0];
    const int64_t q_dim = max_inputs[2].shape[1];
    if (T <= 0 || qkv_dim <= 0 || q_dim <= 0) return 0;
    size_t off_q = 0, off_scratch = 0;
    if (!oi::full_attention_layout(T, qkv_dim, q_dim, &off_q, &off_scratch)) return 0;
    return off_scratch + std::max(oi::kGemmWorkspaceBytes, oi::kMaxWorkspaceBytes);
}

OI_EXPORT int32_t oi_init(const oi_init_args_t* args, void** op_state) {
    return oi::gemm_init(args, op_state);
}

OI_EXPORT void oi_destroy(void* op_state) { oi::gemm_destroy(op_state); }

OI_EXPORT int32_t oi_prepare(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                             const oi_tensor_t* out, int32_t n_out, const void*, size_t attrs_len,
                             size_t ws_bytes) {
    if (ctx == nullptr || ctx->op_state == nullptr) return OI_ERR_INVALID_ARG;
    oi::FullAttentionArgs a{};
    if (int32_t err = oi::check_full_attention(in, n_in, out, n_out, attrs_len, &a)) return err;
    if (a.T == 0) return OI_OK;

    size_t off_q = 0, off_scratch = 0;
    if (!oi::full_attention_layout(a.T, a.qkv_dim, a.q_dim, &off_q, &off_scratch) ||
        ws_bytes < off_scratch)
        return OI_ERR_INVALID_ARG;
    const size_t scratch_bytes = ws_bytes - off_scratch;

    auto& state = *static_cast<oi::GemmState*>(ctx->op_state);
    if (int32_t err = oi::gemm_prepare(state, a.T, a.qkv_dim, a.H, a.ld_x, a.qkv_dim, OI_DTYPE_BF16,
                                       scratch_bytes))
        return err;
    return oi::gemm_prepare(state, a.T, a.H, a.q_dim, a.q_dim, a.H, OI_DTYPE_BF16, scratch_bytes);
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out, const void*, size_t attrs_len, void* ws,
                         size_t ws_bytes, void* stream) {
    if (ctx == nullptr || ctx->op_state == nullptr) return OI_ERR_INVALID_ARG;
    oi::FullAttentionArgs a{};
    if (int32_t err = oi::check_full_attention(in, n_in, out, n_out, attrs_len, &a)) return err;
    if (a.T == 0) return OI_OK;

    size_t off_q = 0, off_scratch = 0;
    if (ws == nullptr || !oi::is_aligned_16(ws) ||
        !oi::full_attention_layout(a.T, a.qkv_dim, a.q_dim, &off_q, &off_scratch) ||
        ws_bytes < off_scratch)
        return OI_ERR_INVALID_ARG;

    auto* base = static_cast<char*>(ws);
    auto* qkv_ptr = reinterpret_cast<__nv_bfloat16*>(base);
    auto* q_ptr = reinterpret_cast<__nv_bfloat16*>(base + off_q);
    // qkv is dead after norm+rope+kv_write, and q_dim < qkv_dim, so o reuses offset 0.
    auto* o_ptr = qkv_ptr;
    const size_t scratch_bytes = ws_bytes - off_scratch;
    void* scratch_ptr = (scratch_bytes > 0) ? static_cast<void*>(base + off_scratch) : nullptr;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    auto& state = *static_cast<oi::GemmState*>(ctx->op_state);

    // 1. QKV projection: [T, (Hq + 2*Hkv)*D] = x * w_qkv^T
    if (int32_t err = oi::gemm_run(state, in[0].data, in[1].data, qkv_ptr, a.T, a.qkv_dim, a.H,
                                   a.ld_x, a.qkv_dim, OI_DTYPE_BF16, scratch_ptr, scratch_bytes,
                                   cu_stream))
        return err;

    // 2. Fused QK-RMSNorm + NeoX RoPE + KV cache write
    const int64_t total_warps = a.T * (a.Hq + 2 * a.Hkv);
    const unsigned norm_blocks =
        static_cast<unsigned>((total_warps + oi::kNormWarpsPerBlock - 1) / oi::kNormWarpsPerBlock);
    const float neg_two_log2_theta_over_d =
        static_cast<float>(-2.0 * std::log2(oi::kRopeTheta) / static_cast<double>(a.D));
    oi::full_attn_qk_norm_rope_kv_write_bf16_kernel<<<norm_blocks, oi::kNormThreads, 0,
                                                      cu_stream>>>(
        qkv_ptr, static_cast<const __nv_bfloat16*>(in[3].data),
        static_cast<const int32_t*>(in[4].data), static_cast<const int32_t*>(in[8].data), q_ptr,
        static_cast<__nv_bfloat16*>(out[1].data), static_cast<__nv_bfloat16*>(out[2].data), a.T,
        a.Hq, a.Hkv, a.D, a.units, a.block_size, out[1].stride[0], out[2].stride[0],
        neg_two_log2_theta_over_d);
    if (int32_t err = oi::launch_status()) return err;

    // 3. Causal GQA paged attention
    const float scale = 1.f / std::sqrt(static_cast<float>(a.D));
    const oi_tensor_t &kc = out[1], &vc = out[2];
    const bool fast_d128 =
        (a.D == oi::kFastDim128) && oi::is_aligned_16(kc.data) && oi::is_aligned_16(vc.data) &&
        ((kc.stride[0] * static_cast<int64_t>(sizeof(__nv_bfloat16))) & 15) == 0 &&
        ((vc.stride[0] * static_cast<int64_t>(sizeof(__nv_bfloat16))) & 15) == 0;
    if (fast_d128) {
        if (int32_t err = oi::run_attention_d128(a, q_ptr, kc, vc, in[7], in[5], in[6], o_ptr,
                                                 scale, scratch_ptr, scratch_bytes, cu_stream))
            return err;
    } else {
        oi_tensor_t q_desc{};
        q_desc.data = q_ptr;
        q_desc.ndim = 3;
        q_desc.shape[0] = a.T;
        q_desc.shape[1] = a.Hq;
        q_desc.shape[2] = a.D;
        q_desc.stride[0] = a.q_dim;
        q_desc.stride[1] = a.D;
        q_desc.stride[2] = 1;
        q_desc.dtype = OI_DTYPE_BF16;

        oi_tensor_t o_desc = q_desc;
        o_desc.data = o_ptr;

        const oi_tensor_t attn_in[6] = {q_desc, kc, vc, in[7], in[5], in[6]};
        oi_tensor_t attn_out[1] = {o_desc};
        if (int32_t err = oi::run_paged_attention<__nv_bfloat16>(
                attn_in, attn_out, scale, scratch_ptr, scratch_bytes, cu_stream))
            return err;
    }

    // 4. Output projection: y[T, H] = o[T, Hq*D] * w_o[H, Hq*D]^T
    return oi::gemm_run(state, o_ptr, in[2].data, out[0].data, a.T, a.H, a.q_dim, a.q_dim, a.H,
                        OI_DTYPE_BF16, scratch_ptr, scratch_bytes, cu_stream);
}
