// paged_attention (f32, f16, bf16)
//   inputs: q [T, Hq, D], k_cache, v_cache [units, block_size, Hkv, D] (cache parts),
//           block_table [B, M], cu_seqlens [B + 1], kv_lens [B] (i32)
//   output: o [T, Hq, D]
//   attrs:  AttentionAttrs
// Query row j of sequence b (rows cu_seqlens[b] .. cu_seqlens[b+1], n_b of them) sees cached
// positions 0 ..= kv_lens[b] - n_b + j: kv_lens counts this step's tokens, already written by
// kv_write. Position p is in unit block_table[b, p / block_size]. Rows that see nothing, and
// rows past cu_seqlens[B] (padding), get zeros. GQA: query head h reads KV head h / (Hq / Hkv).
//
// Design:
//   - Strict batch invariance: a row's chunk size chunk_size_for(count), combine group size
//     group_chunks_for(count), sub-tile size (16), per-element FMA/reduction order (ascending
//     xor 1..16 tree), 2-level chunk merge tree (sequential within each fixed group, then
//     sequential across groups 0 .. n_groups-1), and final scaling depend ONLY on that row's
//     own visible count and compile-time constants—never on T, B, M, or execution path.
//   - Decode (small T, workspace available): Split-K Flash-Decoding across chunks with 2-stage
//     cp.async double-buffering and 4-token butterfly reduce-scatter, followed by a 16-warp
//     parallel 2-level combine kernel.
//   - Large batches / Prefill / no workspace: Single-Pass or Tiled-Q Prefill (BM rows sharing
//     KV loads) computing the exact same chunk reductions and 2-level merges.
//   - CUDA Graph capture safe: grid sizes depend only on tensor shapes; per-row context lengths
//     and active chunk counts are resolved on device from kv_lens and cu_seqlens.
#include "common.cuh"
#include <cstdint>
#include <cstring>
#include <math_constants.h>

namespace oi {
namespace {

// Python declaration: oi.Attrs(scale=oi.f32)
struct AttentionAttrs {
    float scale;  // softmax attention scale (typically head_dim^-0.5)
};

constexpr int kSubTile = 16;
constexpr int kMaxWarps = 8;
constexpr int kFastDim = 256;
constexpr int64_t kMaxSplitRows = 32;
constexpr size_t kMaxWorkspaceBytes = size_t{36} << 20;  // 36 MiB cap

inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~size_t{255u};
}

// Pure function of a row's visible KV count: determines chunk size (always a multiple of 16)
// independent of B, T, M, or execution path.
__host__ __device__ __forceinline__ int64_t chunk_size_for(int64_t count) {
    if (count <= 512) return 16;     // ctx=256  -> 16 chunks
    if (count <= 4096) return 32;    // ctx=4096 -> 128 chunks (256 blocks at B=1, Hkv=2)
    if (count <= 16384) return 64;   // ctx=8192 -> 128 chunks, 16384 -> 256 chunks
    return 128;                      // ctx=32768 -> 256 chunks (512 blocks at B=1, Hkv=2)
}

// Pure function of a row's visible KV count: number of consecutive chunks merged per group
// before merging groups 0 .. n_groups-1. Fixed so Split-K parallel combine and Single-Pass /
// Prefill execute the exact same 2-level merge tree bit-for-bit.
__host__ __device__ __forceinline__ int64_t group_chunks_for(int64_t count) {
    if (count <= 512) return 4;      // 16 chunks -> 4 groups of 4 (8 serial steps)
    if (count <= 4096) return 8;     // 128 chunks -> 16 groups of 8 (24 serial steps)
    return 16;                       // 256 chunks -> 16 groups of 16 (32 serial steps)
}

__host__ __device__ __forceinline__ int64_t num_chunks_for(int64_t count) {
    if (count <= 0) return 0;
    const int64_t c = chunk_size_for(count);
    return (count + c - 1) / c;
}

// Exact upper bound on num_chunks_for(c) over all 0 <= c <= max_kv.
inline int64_t max_chunks_for(int64_t max_kv) {
    if (max_kv <= 0) return 0;
    int64_t best = 0;
    auto upd = [&](int64_t v) {
        if (v > best) best = v;
    };
    auto cap = [&](int64_t hi) { return max_kv < hi ? max_kv : hi; };
    upd((cap(512) + 15) / 16);
    if (max_kv > 512) upd((cap(4096) + 31) / 32);
    if (max_kv > 4096) upd((cap(16384) + 63) / 64);
    if (max_kv > 16384) upd((max_kv + 127) / 128);
    return best;
}

// Workspace layout for Split-K:
//   [0 .. o_bytes_aligned): float o_partial[rows, hq, max_chunks, dim]
//   [o_bytes_aligned ..  ): float2 ml_partial[rows, hq, max_chunks]  (.x = m, .y = l)
inline bool split_workspace_layout(int64_t rows, int64_t hq, int64_t dim, int64_t max_chunks,
                                   size_t* o_aligned_out, size_t* total_out) {
    if (rows <= 0 || hq <= 0 || dim <= 0 || max_chunks <= 1) {
        *o_aligned_out = 0;
        *total_out = 0;
        return true;
    }
    const unsigned __int128 slots = static_cast<unsigned __int128>(rows) *
                                    static_cast<unsigned __int128>(hq) *
                                    static_cast<unsigned __int128>(max_chunks);
    const unsigned __int128 o_bytes =
        slots * static_cast<unsigned __int128>(dim) * sizeof(float);
    const unsigned __int128 ml_bytes = slots * sizeof(float2);
    const unsigned __int128 total =
        ((o_bytes + 255u) & ~static_cast<unsigned __int128>(255u)) + ml_bytes;
    if (total > static_cast<unsigned __int128>(SIZE_MAX)) return false;
    *o_aligned_out = align_up_256(static_cast<size_t>(o_bytes));
    *total_out = static_cast<size_t>(total);
    return true;
}

// The sequence a packed row belongs to, or `batch` for rows past the last sequence.
__device__ __forceinline__ int64_t sequence_of(int64_t row, const int32_t* cu_seqlens,
                                               int64_t batch) {
    int64_t lo = 0, hi = batch;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (row < cu_seqlens[mid + 1]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ int64_t visible_count(int64_t row, int64_t b, const int32_t* cu_seqlens,
                                                 const int32_t* kv_lens, int64_t batch) {
    if (b >= batch) return 0;
    const int64_t c = static_cast<int64_t>(kv_lens[b]) -
                      (static_cast<int64_t>(cu_seqlens[b + 1]) - row - 1);
    return c > 0 ? c : 0;
}

// ---------- cp.async primitives (sm_80+) ----------

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
#else
    *static_cast<uint4*>(smem_ptr) = *static_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// ---------- Vectorized 8-element pack/unpack helpers for D == 256 ----------

template <class T>
__device__ __forceinline__ void load_vec8_gmem(const T* ptr, int lane, float out[8]);

template <>
__device__ __forceinline__ void load_vec8_gmem<__nv_bfloat16>(const __nv_bfloat16* ptr, int lane,
                                                              float out[8]) {
    const uint4 raw = reinterpret_cast<const uint4*>(ptr)[lane];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void load_vec8_gmem<__half>(const __half* ptr, int lane, float out[8]) {
    const uint4 raw = reinterpret_cast<const uint4*>(ptr)[lane];
    const auto* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(p[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void load_vec8_gmem<float>(const float* ptr, int lane, float out[8]) {
    const float4 a = reinterpret_cast<const float4*>(ptr)[2 * lane];
    const float4 b = reinterpret_cast<const float4*>(ptr)[2 * lane + 1];
    out[0] = a.x;
    out[1] = a.y;
    out[2] = a.z;
    out[3] = a.w;
    out[4] = b.x;
    out[5] = b.y;
    out[6] = b.z;
    out[7] = b.w;
}

template <class T>
__device__ __forceinline__ void store_vec8_gmem(T* ptr, int lane, const float val[8]);

template <>
__device__ __forceinline__ void store_vec8_gmem<__nv_bfloat16>(__nv_bfloat16* ptr, int lane,
                                                               const float val[8]) {
    uint4 raw;
    auto* p = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __halves2bfloat162(__float2bfloat16_rn(val[2 * i]),
                                  __float2bfloat16_rn(val[2 * i + 1]));
    }
    reinterpret_cast<uint4*>(ptr)[lane] = raw;
}

template <>
__device__ __forceinline__ void store_vec8_gmem<__half>(__half* ptr, int lane, const float val[8]) {
    uint4 raw;
    auto* p = reinterpret_cast<__half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __halves2half2(__float2half_rn(val[2 * i]), __float2half_rn(val[2 * i + 1]));
    }
    reinterpret_cast<uint4*>(ptr)[lane] = raw;
}

template <>
__device__ __forceinline__ void store_vec8_gmem<float>(float* ptr, int lane, const float val[8]) {
    reinterpret_cast<float4*>(ptr)[2 * lane] = make_float4(val[0], val[1], val[2], val[3]);
    reinterpret_cast<float4*>(ptr)[2 * lane + 1] = make_float4(val[4], val[5], val[6], val[7]);
}

// Bank-conflict-free shared-memory tile for 16 tokens x 256 elements.
// 16-bit types use 2-stage double buffering (32 KiB total); f32 uses 1 stage (32 KiB total).
template <class T>
struct SmemTile256 {
    static constexpr int kStages = 2;
    uint4 data[kSubTile][32];

    __device__ __forceinline__ void load_row_async(int t, int lane, const T* gmem_row) {
        cp_async_16(&data[t][lane], reinterpret_cast<const uint4*>(gmem_row) + lane);
    }

    __device__ __forceinline__ void unpack(int t, int lane, float out[8]) const;
};

template <>
__device__ __forceinline__ void SmemTile256<__nv_bfloat16>::unpack(int t, int lane,
                                                                   float out[8]) const {
    const uint4 raw = data[t][lane];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void SmemTile256<__half>::unpack(int t, int lane, float out[8]) const {
    const uint4 raw = data[t][lane];
    const auto* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(p[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <>
struct SmemTile256<float> {
    static constexpr int kStages = 1;
    float4 lo[kSubTile][32];
    float4 hi[kSubTile][32];

    __device__ __forceinline__ void load_row_async(int t, int lane, const float* gmem_row) {
        const auto* v = reinterpret_cast<const float4*>(gmem_row);
        cp_async_16(&lo[t][lane], v + 2 * lane);
        cp_async_16(&hi[t][lane], v + 2 * lane + 1);
    }

    __device__ __forceinline__ void unpack(int t, int lane, float out[8]) const {
        const float4 a = lo[t][lane];
        const float4 b = hi[t][lane];
        out[0] = a.x;
        out[1] = a.y;
        out[2] = a.z;
        out[3] = a.w;
        out[4] = b.x;
        out[5] = b.y;
        out[6] = b.z;
        out[7] = b.w;
    }
};

// ---------- Canonical arithmetic helpers (shared across ALL paths for bit-exactness) ----------

__device__ __forceinline__ float dot8_partial(const float q[8], const float k[8]) {
    float s0 = __fmul_rn(q[0], k[0]);
    float s1 = __fmul_rn(q[1], k[1]);
    s0 = __fmaf_rn(q[2], k[2], s0);
    s1 = __fmaf_rn(q[3], k[3], s1);
    s0 = __fmaf_rn(q[4], k[4], s0);
    s1 = __fmaf_rn(q[5], k[5], s1);
    s0 = __fmaf_rn(q[6], k[6], s0);
    s1 = __fmaf_rn(q[7], k[7], s1);
    return __fadd_rn(s0, s1);
}

// Ascending butterfly warp sum (xor 1, 2, 4, 8, 16), matching reduce4_scatter's exact tree order.
__device__ __forceinline__ float warp_sum_asc(float v) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// 4-token butterfly reduce-scatter: 6 shuffles total instead of 20 (3.3x fewer SHFLs), using the
// exact same ascending xor 1, 2, 4, 8, 16 addition tree as warp_sum_asc.
// Output: lane `l` holds the full 32-lane sum of token (l & 3).
__device__ __forceinline__ float reduce4_scatter(float p0, float p1, float p2, float p3, int lane) {
    const bool odd = (lane & 1) != 0;
    float a = odd ? p1 : p0;
    float b = odd ? p3 : p2;
    const float send_a = odd ? p0 : p1;
    const float send_b = odd ? p2 : p3;
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, send_a, 1));
    b = __fadd_rn(b, __shfl_xor_sync(0xffffffffu, send_b, 1));

    const bool hi2 = (lane & 2) != 0;
    float v = hi2 ? b : a;
    const float send_v = hi2 ? a : b;
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, send_v, 2));

    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    return v;
}

__device__ __forceinline__ float dot8_warp(const float q[8], const float k[8], float scale) {
    return __fmul_rn(scale, warp_sum_asc(dot8_partial(q, k)));
}

// Compute max over lanes 0..tile_len-1 (tile_len <= 16) and broadcast to all 32 lanes.
__device__ __forceinline__ float subtile_max_warp(float my_score, int lane, int tile_len) {
    float tmax = (lane < tile_len) ? my_score : -CUDART_INF_F;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
    }
    return __shfl_sync(0xffffffffu, tmax, 0);
}

// Merge one chunk/group (mc, lc, acc_c) into running (m, l, acc) using fixed IEEE rounding.
__device__ __forceinline__ void merge_chunk_scalar(bool first_chunk, float& m, float& l, float& acc,
                                                   float mc, float lc, float acc_c) {
    if (first_chunk) {
        m = mc;
        l = lc;
        acc = acc_c;
    } else {
        const float new_m = fmaxf(m, mc);
        const float s_old = (m == new_m) ? 1.f : expf(m - new_m);
        const float s_new = (mc == new_m) ? 1.f : expf(mc - new_m);
        l = __fmaf_rn(l, s_old, __fmul_rn(lc, s_new));
        acc = __fmaf_rn(acc, s_old, __fmul_rn(acc_c, s_new));
        m = new_m;
    }
}

__device__ __forceinline__ void merge_chunk8(bool first_chunk, float& m, float& l, float acc[8],
                                             float mc, float lc, const float acc_c[8]) {
    if (first_chunk) {
        m = mc;
        l = lc;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc_c[i];
    } else {
        const float new_m = fmaxf(m, mc);
        const float s_old = (m == new_m) ? 1.f : expf(m - new_m);
        const float s_new = (mc == new_m) ? 1.f : expf(mc - new_m);
        l = __fmaf_rn(l, s_old, __fmul_rn(lc, s_new));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __fmaf_rn(acc[i], s_old, __fmul_rn(acc_c[i], s_new));
        }
        m = new_m;
    }
}

// Issue async cooperative loads for positions [p0, p0 + tile_len) into one SMEM stage.
template <class T>
__device__ __forceinline__ void issue_kv_subtile_256(
    SmemTile256<T>& smem_k, SmemTile256<T>& smem_v, const T* __restrict__ k_cache,
    const T* __restrict__ v_cache, const int32_t* __restrict__ table_row, int64_t kv_head,
    int64_t hkv, int64_t block_size, int64_t k_stride, int64_t v_stride, int64_t p0, int tile_len,
    int warp, int lane, int num_warps) {
    if (block_size == kSubTile) {
        const int64_t unit = static_cast<int64_t>(table_row[p0 >> 4]);
        const T* k_unit = k_cache + unit * k_stride;
        const T* v_unit = v_cache + unit * v_stride;
        for (int t = warp; t < tile_len; t += num_warps) {
            const int64_t row_off = (static_cast<int64_t>(t) * hkv + kv_head) * kFastDim;
            smem_k.load_row_async(t, lane, k_unit + row_off);
            smem_v.load_row_async(t, lane, v_unit + row_off);
        }
    } else {
        for (int t = warp; t < tile_len; t += num_warps) {
            const int64_t p = p0 + t;
            const int64_t unit = static_cast<int64_t>(table_row[p / block_size]);
            const int64_t row_off = ((p % block_size) * hkv + kv_head) * kFastDim;
            smem_k.load_row_async(t, lane, k_cache + unit * k_stride + row_off);
            smem_v.load_row_async(t, lane, v_cache + unit * v_stride + row_off);
        }
    }
    cp_async_commit();
}

// Accumulate one ready SMEM sub-tile (1..16 tokens) into a chunk's (m_chunk, l_chunk, acc_chunk).
template <class T>
__device__ __forceinline__ void process_subtile_1row_d256(
    const SmemTile256<T>& smem_k, const SmemTile256<T>& smem_v, const float q_reg[8], int tile_len,
    float scale, int lane, bool& first_sub, float& m_chunk, float& l_chunk, float acc_chunk[8]) {
    float my_score = -CUDART_INF_F;
    if (tile_len == kSubTile) {
#pragma unroll
        for (int t0 = 0; t0 < kSubTile; t0 += 4) {
            float k0[8], k1[8], k2[8], k3[8];
            smem_k.unpack(t0 + 0, lane, k0);
            smem_k.unpack(t0 + 1, lane, k1);
            smem_k.unpack(t0 + 2, lane, k2);
            smem_k.unpack(t0 + 3, lane, k3);
            const float p0 = dot8_partial(q_reg, k0);
            const float p1 = dot8_partial(q_reg, k1);
            const float p2 = dot8_partial(q_reg, k2);
            const float p3 = dot8_partial(q_reg, k3);
            const float sum4 = reduce4_scatter(p0, p1, p2, p3, lane);
            if ((lane & ~3) == t0) my_score = __fmul_rn(scale, sum4);
        }
    } else {
        for (int t = 0; t < tile_len; ++t) {
            float k_f[8];
            smem_k.unpack(t, lane, k_f);
            const float s = dot8_warp(q_reg, k_f, scale);
            if (lane == t) my_score = s;
        }
    }

    const float tmax = subtile_max_warp(my_score, lane, tile_len);
    float next_m;
    if (first_sub) {
        next_m = tmax;
        first_sub = false;
    } else {
        next_m = fmaxf(m_chunk, tmax);
        const float rescale = (m_chunk == next_m) ? 1.f : expf(m_chunk - next_m);
        l_chunk = __fmul_rn(l_chunk, rescale);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc_chunk[i] = __fmul_rn(acc_chunk[i], rescale);
    }

    const float my_w = (lane < tile_len) ? expf(my_score - next_m) : 0.f;
    if (tile_len == kSubTile) {
#pragma unroll
        for (int t = 0; t < kSubTile; ++t) {
            const float w = __shfl_sync(0xffffffffu, my_w, t);
            l_chunk = __fadd_rn(l_chunk, w);
            float v_f[8];
            smem_v.unpack(t, lane, v_f);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_chunk[i] = __fmaf_rn(w, v_f[i], acc_chunk[i]);
        }
    } else {
        for (int t = 0; t < tile_len; ++t) {
            const float w = __shfl_sync(0xffffffffu, my_w, t);
            l_chunk = __fadd_rn(l_chunk, w);
            float v_f[8];
            smem_v.unpack(t, lane, v_f);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_chunk[i] = __fmaf_rn(w, v_f[i], acc_chunk[i]);
        }
    }
    m_chunk = next_m;
}

// ---------- Fast Path (D == 256, 16-byte aligned) Kernels ----------

// Split-K Pass 1 (D == 256): grid = (max_chunks, head_groups, rows), block = warps * 32.
template <class T>
__global__ void __launch_bounds__(256) paged_attention_splitk_d256_kernel(
    const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const int32_t* __restrict__ table, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ kv_lens, float* __restrict__ ws_o, float2* __restrict__ ws_ml,
    int64_t hq, int64_t hkv, int64_t g_groups, int64_t block_size, int64_t k_stride,
    int64_t v_stride, int64_t batch, int64_t table_width, int64_t max_chunks, float scale) {
    const int64_t chunk_idx = blockIdx.x;
    const int64_t row = blockIdx.z;
    const int64_t b = sequence_of(row, cu_seqlens, batch);
    const int64_t count = visible_count(row, b, cu_seqlens, kv_lens, batch);
    if (count <= 0) return;

    const int64_t csize = chunk_size_for(count);
    const int64_t p_start = chunk_idx * csize;
    if (p_start >= count) return;
    const int64_t p_end = (p_start + csize < count) ? (p_start + csize) : count;

    constexpr int kStages = SmemTile256<T>::kStages;
    __shared__ SmemTile256<T> smem_k[kStages];
    __shared__ SmemTile256<T> smem_v[kStages];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int64_t G = hq / hkv;
    const int64_t kv_head = blockIdx.y / g_groups;
    const int64_t g_idx = (blockIdx.y % g_groups) * kMaxWarps + warp;
    const bool valid_head = (g_idx < G);
    const int64_t h = kv_head * G + g_idx;
    const int32_t* table_row = table + b * table_width;

    // Issue sub-tile 0 async copy BEFORE loading Q so Q and KV global latencies overlap.
    const int first_len =
        static_cast<int>((p_end - p_start < kSubTile) ? (p_end - p_start) : kSubTile);
    issue_kv_subtile_256<T>(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head, hkv,
                            block_size, k_stride, v_stride, p_start, first_len, warp, lane,
                            num_warps);

    float q_reg[8];
    if (valid_head) {
        load_vec8_gmem<T>(q + (row * hq + h) * kFastDim, lane, q_reg);
    }

    float m_chunk = -CUDART_INF_F, l_chunk = 0.f;
    float acc_chunk[8] = {};
    bool first_sub = true;

    const int n_tiles = static_cast<int>((p_end - p_start + kSubTile - 1) / kSubTile);
    for (int s = 0; s < n_tiles; ++s) {
        const int cur = (kStages == 2) ? (s & 1) : 0;
        const int64_t p0 = p_start + static_cast<int64_t>(s) * kSubTile;
        const int tile_len = static_cast<int>((p_end - p0 < kSubTile) ? (p_end - p0) : kSubTile);
        const bool has_next = (s + 1 < n_tiles);

        if constexpr (kStages == 2) {
            if (has_next) {
                const int nxt = (s + 1) & 1;
                const int64_t p_nxt = p0 + kSubTile;
                const int nxt_len =
                    static_cast<int>((p_end - p_nxt < kSubTile) ? (p_end - p_nxt) : kSubTile);
                issue_kv_subtile_256<T>(smem_k[nxt], smem_v[nxt], k_cache, v_cache, table_row,
                                        kv_head, hkv, block_size, k_stride, v_stride, p_nxt,
                                        nxt_len, warp, lane, num_warps);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (valid_head) {
            process_subtile_1row_d256<T>(smem_k[cur], smem_v[cur], q_reg, tile_len, scale, lane,
                                         first_sub, m_chunk, l_chunk, acc_chunk);
        }

        if (has_next) {
            __syncthreads();
            if constexpr (kStages == 1) {
                const int64_t p_nxt = p0 + kSubTile;
                const int nxt_len =
                    static_cast<int>((p_end - p_nxt < kSubTile) ? (p_end - p_nxt) : kSubTile);
                issue_kv_subtile_256<T>(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head,
                                        hkv, block_size, k_stride, v_stride, p_nxt, nxt_len, warp,
                                        lane, num_warps);
            }
        }
    }

    if (valid_head) {
        const int64_t slot = (row * hq + h) * max_chunks + chunk_idx;
        float* dst_o = ws_o + slot * kFastDim;
        reinterpret_cast<float4*>(dst_o)[2 * lane] =
            make_float4(acc_chunk[0], acc_chunk[1], acc_chunk[2], acc_chunk[3]);
        reinterpret_cast<float4*>(dst_o)[2 * lane + 1] =
            make_float4(acc_chunk[4], acc_chunk[5], acc_chunk[6], acc_chunk[7]);
        if (lane == 0) {
            ws_ml[slot] = make_float2(m_chunk, l_chunk);
        }
    }
}

// Continuous-pipeline single-row helper for D == 256 using the exact same 2-level group merge
// tree as the 16-warp parallel combine kernel.
template <class T>
__device__ __forceinline__ void run_single_row_d256(
    SmemTile256<T>* smem_k, SmemTile256<T>* smem_v, const T* __restrict__ q,
    const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const int32_t* __restrict__ table, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ kv_lens, T* __restrict__ o, int64_t row, int64_t kv_head, int64_t h,
    bool valid_head, int64_t hq, int64_t hkv, int64_t block_size, int64_t k_stride,
    int64_t v_stride, int64_t batch, int64_t table_width, float scale, int warp, int lane,
    int num_warps) {
    constexpr int kStages = SmemTile256<T>::kStages;
    const int64_t b = sequence_of(row, cu_seqlens, batch);
    const int64_t count = visible_count(row, b, cu_seqlens, kv_lens, batch);
    if (count <= 0) {
        if (valid_head) {
            const float z[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            store_vec8_gmem<T>(o + (row * hq + h) * kFastDim, lane, z);
        }
        return;
    }

    const int32_t* table_row = table + b * table_width;
    const int first_len = static_cast<int>((count < kSubTile) ? count : kSubTile);
    issue_kv_subtile_256<T>(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head, hkv,
                            block_size, k_stride, v_stride, 0, first_len, warp, lane, num_warps);

    float q_reg[8];
    if (valid_head) {
        load_vec8_gmem<T>(q + (row * hq + h) * kFastDim, lane, q_reg);
    }

    const int subtiles_per_chunk = static_cast<int>(chunk_size_for(count) / kSubTile);
    const int chunks_per_group = static_cast<int>(group_chunks_for(count));
    const int n_tiles = static_cast<int>((count + kSubTile - 1) / kSubTile);

    float m_tot = -CUDART_INF_F, l_tot = 0.f, acc_tot[8] = {};
    float m_grp = -CUDART_INF_F, l_grp = 0.f, acc_grp[8] = {};
    float m_chunk = -CUDART_INF_F, l_chunk = 0.f, acc_chunk[8] = {};
    bool first_grp = true;
    bool first_in_grp = true;
    bool first_sub = true;
    int sub_in_chunk = 0;
    int chk_in_grp = 0;

    for (int s = 0; s < n_tiles; ++s) {
        const int cur = (kStages == 2) ? (s & 1) : 0;
        const int64_t p0 = static_cast<int64_t>(s) * kSubTile;
        const int tile_len = static_cast<int>((count - p0 < kSubTile) ? (count - p0) : kSubTile);
        const bool has_next = (s + 1 < n_tiles);

        if constexpr (kStages == 2) {
            if (has_next) {
                const int nxt = (s + 1) & 1;
                const int64_t p_nxt = p0 + kSubTile;
                const int nxt_len =
                    static_cast<int>((count - p_nxt < kSubTile) ? (count - p_nxt) : kSubTile);
                issue_kv_subtile_256<T>(smem_k[nxt], smem_v[nxt], k_cache, v_cache, table_row,
                                        kv_head, hkv, block_size, k_stride, v_stride, p_nxt,
                                        nxt_len, warp, lane, num_warps);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (valid_head) {
            if (first_sub) {
                m_chunk = -CUDART_INF_F;
                l_chunk = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_chunk[i] = 0.f;
            }
            process_subtile_1row_d256<T>(smem_k[cur], smem_v[cur], q_reg, tile_len, scale, lane,
                                         first_sub, m_chunk, l_chunk, acc_chunk);
            ++sub_in_chunk;
            if (sub_in_chunk == subtiles_per_chunk || !has_next) {
                merge_chunk8(first_in_grp, m_grp, l_grp, acc_grp, m_chunk, l_chunk, acc_chunk);
                first_in_grp = false;
                first_sub = true;
                sub_in_chunk = 0;
                ++chk_in_grp;
                if (chk_in_grp == chunks_per_group || !has_next) {
                    merge_chunk8(first_grp, m_tot, l_tot, acc_tot, m_grp, l_grp, acc_grp);
                    first_grp = false;
                    first_in_grp = true;
                    chk_in_grp = 0;
                }
            }
        }

        if (has_next) {
            __syncthreads();
            if constexpr (kStages == 1) {
                const int64_t p_nxt = p0 + kSubTile;
                const int nxt_len =
                    static_cast<int>((count - p_nxt < kSubTile) ? (count - p_nxt) : kSubTile);
                issue_kv_subtile_256<T>(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head,
                                        hkv, block_size, k_stride, v_stride, p_nxt, nxt_len, warp,
                                        lane, num_warps);
            }
        }
    }

    if (valid_head) {
        const float inv_l = __fdiv_rn(1.f, l_tot);
        float out_v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) out_v[i] = __fmul_rn(acc_tot[i], inv_l);
        store_vec8_gmem<T>(o + (row * hq + h) * kFastDim, lane, out_v);
    }
}

// Single-Pass (D == 256, 1 row per CTA): grid = rows * head_groups.
template <class T>
__global__ void __launch_bounds__(256) paged_attention_single_d256_kernel(
    const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const int32_t* __restrict__ table, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ kv_lens, T* __restrict__ o, int64_t hq, int64_t hkv,
    int64_t g_groups, int64_t block_size, int64_t k_stride, int64_t v_stride, int64_t batch,
    int64_t table_width, float scale) {
    constexpr int kStages = SmemTile256<T>::kStages;
    __shared__ SmemTile256<T> smem_k[kStages];
    __shared__ SmemTile256<T> smem_v[kStages];

    const int64_t head_groups = hkv * g_groups;
    const int64_t row = blockIdx.x / head_groups;
    const int64_t hg = blockIdx.x % head_groups;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int64_t G = hq / hkv;
    const int64_t kv_head = hg / g_groups;
    const int64_t g_idx = (hg % g_groups) * kMaxWarps + warp;
    const bool valid_head = (g_idx < G);
    const int64_t h = kv_head * G + g_idx;

    run_single_row_d256<T>(smem_k, smem_v, q, k_cache, v_cache, table, cu_seqlens, kv_lens, o, row,
                           kv_head, h, valid_head, hq, hkv, block_size, k_stride, v_stride, batch,
                           table_width, scale, warp, lane, num_warps);
}

// Tiled-Q Prefill (D == 256, BM=2 rows sharing 2-stage cp.async KV loads):
// Keeps outer 2-level group total acc_tot in SMEM (16 KiB + 32 KiB KV = 48 KiB) with 2 blocks/SM
// occupancy while matching Split-K bit-for-bit.
template <class T, int BM>
__global__ void __launch_bounds__(256, 2) paged_attention_prefill_d256_kernel(
    const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const int32_t* __restrict__ table, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ kv_lens, T* __restrict__ o, int64_t rows, int64_t hq, int64_t hkv,
    int64_t g_groups, int64_t block_size, int64_t k_stride, int64_t v_stride, int64_t batch,
    int64_t table_width, float scale) {
    constexpr int kStages = SmemTile256<T>::kStages;
    __shared__ SmemTile256<T> smem_k[kStages];
    __shared__ SmemTile256<T> smem_v[kStages];
    // Outer total accumulator per (row m, warp, element): BM * 8 * 256 * 4 B = 16 KiB for BM=2.
    __shared__ float smem_tot[BM][kMaxWarps][kFastDim];

    const int64_t head_groups = hkv * g_groups;
    const int64_t q_tiles = (rows + BM - 1) / BM;
    const int64_t tile_idx = (q_tiles - 1) - (blockIdx.x / head_groups);
    const int64_t hg = blockIdx.x % head_groups;
    const int64_t r_base = tile_idx * BM;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    const int64_t G = hq / hkv;
    const int64_t kv_head = hg / g_groups;
    const int64_t g_idx = (hg % g_groups) * kMaxWarps + warp;
    const bool valid_head = (g_idx < G);
    const int64_t h = kv_head * G + g_idx;

    int64_t b_arr[BM];
    int64_t cnt_arr[BM];
    int64_t cs_arr[BM];
    int64_t gc_arr[BM];
    bool can_share = (r_base + BM <= rows);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        const int64_t r = r_base + m;
        if (r < rows) {
            b_arr[m] = sequence_of(r, cu_seqlens, batch);
            cnt_arr[m] = visible_count(r, b_arr[m], cu_seqlens, kv_lens, batch);
            cs_arr[m] = (cnt_arr[m] > 0) ? chunk_size_for(cnt_arr[m]) : 0;
            gc_arr[m] = (cnt_arr[m] > 0) ? group_chunks_for(cnt_arr[m]) : 0;
        } else {
            b_arr[m] = batch;
            cnt_arr[m] = 0;
            cs_arr[m] = 0;
            gc_arr[m] = 0;
        }
        if (cnt_arr[m] <= 0 || b_arr[m] != b_arr[0] || cs_arr[m] != cs_arr[0] ||
            gc_arr[m] != gc_arr[0]) {
            can_share = false;
        }
    }

    if (!can_share) {
        for (int m = 0; m < BM; ++m) {
            const int64_t r = r_base + m;
            if (r < rows) {
                run_single_row_d256<T>(smem_k, smem_v, q, k_cache, v_cache, table, cu_seqlens,
                                       kv_lens, o, r, kv_head, h, valid_head, hq, hkv, block_size,
                                       k_stride, v_stride, batch, table_width, scale, warp, lane,
                                       num_warps);
                __syncthreads();
            }
        }
        return;
    }

    const int64_t b0 = b_arr[0];
    const int subtiles_per_chunk = static_cast<int>(cs_arr[0] / kSubTile);
    const int chunks_per_group = static_cast<int>(gc_arr[0]);
    const int64_t min_count = cnt_arr[0];
    const int64_t max_count = cnt_arr[BM - 1];
    const int32_t* table_row = table + b0 * table_width;
    const int n_tiles = static_cast<int>((max_count + kSubTile - 1) / kSubTile);

    const int first_len = static_cast<int>((max_count < kSubTile) ? max_count : kSubTile);
    issue_kv_subtile_256<T>(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head, hkv,
                            block_size, k_stride, v_stride, 0, first_len, warp, lane, num_warps);

    float q_reg[BM][8];
    if (valid_head) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            load_vec8_gmem<T>(q + ((r_base + m) * hq + h) * kFastDim, lane, q_reg[m]);
        }
    }

    float m_tot[BM], l_tot[BM];
    float m_grp[BM], l_grp[BM], acc_grp[BM][8];
    float m_chk[BM], l_chk[BM], acc_chk[BM][8];
    bool first_grp[BM], first_in_grp[BM], first_sub[BM];
    int chk_in_grp[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        m_tot[m] = -CUDART_INF_F;
        l_tot[m] = 0.f;
        m_grp[m] = -CUDART_INF_F;
        l_grp[m] = 0.f;
        m_chk[m] = -CUDART_INF_F;
        l_chk[m] = 0.f;
        first_grp[m] = true;
        first_in_grp[m] = true;
        first_sub[m] = true;
        chk_in_grp[m] = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc_grp[m][i] = 0.f;
            acc_chk[m][i] = 0.f;
        }
    }

    int sub_in_chunk = 0;
    for (int s = 0; s < n_tiles; ++s) {
        const int cur = (kStages == 2) ? (s & 1) : 0;
        const int64_t p0 = static_cast<int64_t>(s) * kSubTile;
        const int tile_len_max =
            static_cast<int>((max_count - p0 < kSubTile) ? (max_count - p0) : kSubTile);
        const bool has_next = (s + 1 < n_tiles);

        if constexpr (kStages == 2) {
            if (has_next) {
                const int nxt = (s + 1) & 1;
                const int64_t p_nxt = p0 + kSubTile;
                const int nxt_len = static_cast<int>(
                    (max_count - p_nxt < kSubTile) ? (max_count - p_nxt) : kSubTile);
                issue_kv_subtile_256<T>(smem_k[nxt], smem_v[nxt], k_cache, v_cache, table_row,
                                        kv_head, hkv, block_size, k_stride, v_stride, p_nxt,
                                        nxt_len, warp, lane, num_warps);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (valid_head) {
            const bool all_full = (p0 + kSubTile <= min_count);
            if (all_full) {
                float my_score[BM];
#pragma unroll
                for (int m = 0; m < BM; ++m) my_score[m] = -CUDART_INF_F;

#pragma unroll
                for (int t0 = 0; t0 < kSubTile; t0 += 4) {
                    float k0[8], k1[8], k2[8], k3[8];
                    smem_k[cur].unpack(t0 + 0, lane, k0);
                    smem_k[cur].unpack(t0 + 1, lane, k1);
                    smem_k[cur].unpack(t0 + 2, lane, k2);
                    smem_k[cur].unpack(t0 + 3, lane, k3);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        const float p0v = dot8_partial(q_reg[m], k0);
                        const float p1v = dot8_partial(q_reg[m], k1);
                        const float p2v = dot8_partial(q_reg[m], k2);
                        const float p3v = dot8_partial(q_reg[m], k3);
                        const float sum4 = reduce4_scatter(p0v, p1v, p2v, p3v, lane);
                        if ((lane & ~3) == t0) my_score[m] = __fmul_rn(scale, sum4);
                    }
                }

                float my_w[BM];
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    const float tmax = subtile_max_warp(my_score[m], lane, kSubTile);
                    float next_m;
                    if (first_sub[m]) {
                        next_m = tmax;
                        l_chk[m] = 0.f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc_chk[m][i] = 0.f;
                        first_sub[m] = false;
                    } else {
                        next_m = fmaxf(m_chk[m], tmax);
                        const float rescale = (m_chk[m] == next_m) ? 1.f : expf(m_chk[m] - next_m);
                        l_chk[m] = __fmul_rn(l_chk[m], rescale);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc_chk[m][i] = __fmul_rn(acc_chk[m][i], rescale);
                        }
                    }
                    my_w[m] = (lane < kSubTile) ? expf(my_score[m] - next_m) : 0.f;
                    m_chk[m] = next_m;
                }

#pragma unroll
                for (int t = 0; t < kSubTile; ++t) {
                    float v_f[8];
                    smem_v[cur].unpack(t, lane, v_f);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        const float w = __shfl_sync(0xffffffffu, my_w[m], t);
                        l_chk[m] = __fadd_rn(l_chk[m], w);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc_chk[m][i] = __fmaf_rn(w, v_f[i], acc_chk[m][i]);
                        }
                    }
                }
            } else {
                int tlen[BM];
                float my_score[BM];
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    const int64_t rem = cnt_arr[m] - p0;
                    tlen[m] = rem <= 0
                                  ? 0
                                  : (rem < tile_len_max ? static_cast<int>(rem) : tile_len_max);
                    my_score[m] = -CUDART_INF_F;
                }

                for (int t = 0; t < tile_len_max; ++t) {
                    float k_f[8];
                    smem_k[cur].unpack(t, lane, k_f);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (t < tlen[m]) {
                            const float sc = dot8_warp(q_reg[m], k_f, scale);
                            if (lane == t) my_score[m] = sc;
                        }
                    }
                }

                float my_w[BM];
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (tlen[m] > 0) {
                        const float tmax = subtile_max_warp(my_score[m], lane, tlen[m]);
                        float next_m;
                        if (first_sub[m]) {
                            next_m = tmax;
                            l_chk[m] = 0.f;
#pragma unroll
                            for (int i = 0; i < 8; ++i) acc_chk[m][i] = 0.f;
                            first_sub[m] = false;
                        } else {
                            next_m = fmaxf(m_chk[m], tmax);
                            const float rescale =
                                (m_chk[m] == next_m) ? 1.f : expf(m_chk[m] - next_m);
                            l_chk[m] = __fmul_rn(l_chk[m], rescale);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc_chk[m][i] = __fmul_rn(acc_chk[m][i], rescale);
                            }
                        }
                        my_w[m] = (lane < tlen[m]) ? expf(my_score[m] - next_m) : 0.f;
                        m_chk[m] = next_m;
                    } else {
                        my_w[m] = 0.f;
                    }
                }

                for (int t = 0; t < tile_len_max; ++t) {
                    float v_f[8];
                    smem_v[cur].unpack(t, lane, v_f);
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (t < tlen[m]) {
                            const float w = __shfl_sync(0xffffffffu, my_w[m], t);
                            l_chk[m] = __fadd_rn(l_chk[m], w);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc_chk[m][i] = __fmaf_rn(w, v_f[i], acc_chk[m][i]);
                            }
                        }
                    }
                }
            }

            ++sub_in_chunk;
            const bool end_of_chunk = (sub_in_chunk == subtiles_per_chunk);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const bool row_done = (p0 + kSubTile >= cnt_arr[m]);
                if (!first_sub[m] && (end_of_chunk || row_done)) {
                    merge_chunk8(first_in_grp[m], m_grp[m], l_grp[m], acc_grp[m], m_chk[m],
                                 l_chk[m], acc_chk[m]);
                    first_in_grp[m] = false;
                    first_sub[m] = true;
                    ++chk_in_grp[m];
                    if (chk_in_grp[m] == chunks_per_group || row_done) {
                        float* dst = &smem_tot[m][warp][lane * 8];
                        if (first_grp[m]) {
                            m_tot[m] = m_grp[m];
                            l_tot[m] = l_grp[m];
#pragma unroll
                            for (int i = 0; i < 8; ++i) dst[i] = acc_grp[m][i];
                            first_grp[m] = false;
                        } else {
                            float cur_tot[8];
#pragma unroll
                            for (int i = 0; i < 8; ++i) cur_tot[i] = dst[i];
                            merge_chunk8(false, m_tot[m], l_tot[m], cur_tot, m_grp[m], l_grp[m],
                                         acc_grp[m]);
#pragma unroll
                            for (int i = 0; i < 8; ++i) dst[i] = cur_tot[i];
                        }
                        first_in_grp[m] = true;
                        chk_in_grp[m] = 0;
                    }
                }
            }
            if (end_of_chunk) sub_in_chunk = 0;
        }

        if (has_next) {
            __syncthreads();
            if constexpr (kStages == 1) {
                const int64_t p_nxt = p0 + kSubTile;
                const int nxt_len = static_cast<int>(
                    (max_count - p_nxt < kSubTile) ? (max_count - p_nxt) : kSubTile);
                issue_kv_subtile_256<T>(smem_k[0], smem_v[0], k_cache, v_cache, table_row, kv_head,
                                        hkv, block_size, k_stride, v_stride, p_nxt, nxt_len, warp,
                                        lane, num_warps);
            }
        }
    }

    if (valid_head) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float inv_l = __fdiv_rn(1.f, l_tot[m]);
            const float* src = &smem_tot[m][warp][lane * 8];
            float out_v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) out_v[i] = __fmul_rn(src[i], inv_l);
            store_vec8_gmem<T>(o + ((r_base + m) * hq + h) * kFastDim, lane, out_v);
        }
    }
}

// ---------- General Path (any 1 <= D <= 1024, any alignment) Kernels ----------

template <class T, int kMaxPerLane>
__device__ __forceinline__ void compute_chunk_general(
    const float q_reg[kMaxPerLane], const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const int32_t* __restrict__ table_row, int64_t kv_head, int64_t hkv, int64_t dim,
    int64_t block_size, int64_t k_stride, int64_t v_stride, int64_t p_start, int64_t p_end,
    float scale, int lane, int n_elem, float& m_chunk, float& l_chunk,
    float acc_chunk[kMaxPerLane]) {
    m_chunk = -CUDART_INF_F;
    l_chunk = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxPerLane; ++i) acc_chunk[i] = 0.f;

    bool first_sub = true;
    for (int64_t p0 = p_start; p0 < p_end; p0 += kSubTile) {
        const int tile_len = static_cast<int>((p_end - p0 < kSubTile) ? (p_end - p0) : kSubTile);
        float my_score = -CUDART_INF_F;
        for (int t = 0; t < tile_len; ++t) {
            const int64_t p = p0 + t;
            const int64_t unit = static_cast<int64_t>(table_row[p / block_size]);
            const T* k_row = k_cache + unit * k_stride + ((p % block_size) * hkv + kv_head) * dim;
            float partial = 0.f;
            for (int i = 0; i < n_elem; ++i) {
                const int d = lane + i * 32;
                if (d < dim) partial = __fmaf_rn(q_reg[i], to_f32(k_row[d]), partial);
            }
            const float s = __fmul_rn(scale, warp_sum_asc(partial));
            if (lane == t) my_score = s;
        }

        const float tmax = subtile_max_warp(my_score, lane, tile_len);
        float next_m;
        if (first_sub) {
            next_m = tmax;
            first_sub = false;
        } else {
            next_m = fmaxf(m_chunk, tmax);
            const float rescale = (m_chunk == next_m) ? 1.f : expf(m_chunk - next_m);
            l_chunk = __fmul_rn(l_chunk, rescale);
            for (int i = 0; i < n_elem; ++i) acc_chunk[i] = __fmul_rn(acc_chunk[i], rescale);
        }

        const float my_w = (lane < tile_len) ? expf(my_score - next_m) : 0.f;
        for (int t = 0; t < tile_len; ++t) {
            const float w = __shfl_sync(0xffffffffu, my_w, t);
            l_chunk = __fadd_rn(l_chunk, w);
            const int64_t p = p0 + t;
            const int64_t unit = static_cast<int64_t>(table_row[p / block_size]);
            const T* v_row = v_cache + unit * v_stride + ((p % block_size) * hkv + kv_head) * dim;
            for (int i = 0; i < n_elem; ++i) {
                const int d = lane + i * 32;
                if (d < dim) acc_chunk[i] = __fmaf_rn(w, to_f32(v_row[d]), acc_chunk[i]);
            }
        }
        m_chunk = next_m;
    }
}

template <class T, int kMaxPerLane>
__global__ void paged_attention_splitk_general_kernel(
    const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const int32_t* __restrict__ table, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ kv_lens, float* __restrict__ ws_o, float2* __restrict__ ws_ml,
    int64_t hq, int64_t hkv, int64_t g_groups, int64_t dim, int64_t block_size, int64_t k_stride,
    int64_t v_stride, int64_t batch, int64_t table_width, int64_t max_chunks, float scale) {
    const int64_t chunk_idx = blockIdx.x;
    const int64_t row = blockIdx.z;
    const int64_t b = sequence_of(row, cu_seqlens, batch);
    const int64_t count = visible_count(row, b, cu_seqlens, kv_lens, batch);
    if (count <= 0) return;

    const int64_t csize = chunk_size_for(count);
    const int64_t p_start = chunk_idx * csize;
    if (p_start >= count) return;
    const int64_t p_end = (p_start + csize < count) ? (p_start + csize) : count;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t G = hq / hkv;
    const int64_t kv_head = blockIdx.y / g_groups;
    const int64_t g_idx = (blockIdx.y % g_groups) * kMaxWarps + warp;
    if (g_idx >= G) return;
    const int64_t h = kv_head * G + g_idx;

    const int n_elem = static_cast<int>((dim + 31) / 32);
    float q_reg[kMaxPerLane];
    const T* q_row = q + (row * hq + h) * dim;
    for (int i = 0; i < n_elem; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = (d < dim) ? to_f32(q_row[d]) : 0.f;
    }

    float m_chunk, l_chunk, acc_chunk[kMaxPerLane];
    compute_chunk_general<T, kMaxPerLane>(q_reg, k_cache, v_cache, table + b * table_width, kv_head,
                                          hkv, dim, block_size, k_stride, v_stride, p_start, p_end,
                                          scale, lane, n_elem, m_chunk, l_chunk, acc_chunk);

    const int64_t slot = (row * hq + h) * max_chunks + chunk_idx;
    float* dst_o = ws_o + slot * dim;
    for (int i = 0; i < n_elem; ++i) {
        const int d = lane + i * 32;
        if (d < dim) dst_o[d] = acc_chunk[i];
    }
    if (lane == 0) {
        ws_ml[slot] = make_float2(m_chunk, l_chunk);
    }
}

template <class T, int kMaxPerLane>
__global__ void paged_attention_single_general_kernel(
    const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
    const int32_t* __restrict__ table, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ kv_lens, T* __restrict__ o, int64_t hq, int64_t hkv,
    int64_t g_groups, int64_t dim, int64_t block_size, int64_t k_stride, int64_t v_stride,
    int64_t batch, int64_t table_width, float scale) {
    const int64_t head_groups = hkv * g_groups;
    const int64_t row = blockIdx.x / head_groups;
    const int64_t hg = blockIdx.x % head_groups;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t G = hq / hkv;
    const int64_t kv_head = hg / g_groups;
    const int64_t g_idx = (hg % g_groups) * kMaxWarps + warp;
    if (g_idx >= G) return;
    const int64_t h = kv_head * G + g_idx;

    const int n_elem = static_cast<int>((dim + 31) / 32);
    const int64_t b = sequence_of(row, cu_seqlens, batch);
    const int64_t count = visible_count(row, b, cu_seqlens, kv_lens, batch);
    T* o_row = o + (row * hq + h) * dim;
    if (count <= 0) {
        for (int i = 0; i < n_elem; ++i) {
            const int d = lane + i * 32;
            if (d < dim) o_row[d] = from_f32<T>(0.f);
        }
        return;
    }

    float q_reg[kMaxPerLane];
    const T* q_row = q + (row * hq + h) * dim;
    for (int i = 0; i < n_elem; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = (d < dim) ? to_f32(q_row[d]) : 0.f;
    }

    const int64_t csize = chunk_size_for(count);
    const int64_t g_chunks = group_chunks_for(count);
    const int32_t* table_row = table + b * table_width;
    float m_tot = -CUDART_INF_F, l_tot = 0.f, acc_tot[kMaxPerLane];
    float m_grp = -CUDART_INF_F, l_grp = 0.f, acc_grp[kMaxPerLane];
    for (int i = 0; i < n_elem; ++i) {
        acc_tot[i] = 0.f;
        acc_grp[i] = 0.f;
    }

    bool first_grp = true;
    bool first_in_grp = true;
    int64_t chk_in_grp = 0;
    for (int64_t p_start = 0; p_start < count; p_start += csize) {
        const int64_t p_end = (p_start + csize < count) ? (p_start + csize) : count;
        const bool last_chunk = (p_end >= count);
        float m_chunk, l_chunk, acc_chunk[kMaxPerLane];
        compute_chunk_general<T, kMaxPerLane>(q_reg, k_cache, v_cache, table_row, kv_head, hkv, dim,
                                              block_size, k_stride, v_stride, p_start, p_end, scale,
                                              lane, n_elem, m_chunk, l_chunk, acc_chunk);
        if (first_in_grp) {
            m_grp = m_chunk;
            l_grp = l_chunk;
            for (int i = 0; i < n_elem; ++i) acc_grp[i] = acc_chunk[i];
            first_in_grp = false;
        } else {
            const float new_m = fmaxf(m_grp, m_chunk);
            const float s_old = (m_grp == new_m) ? 1.f : expf(m_grp - new_m);
            const float s_new = (m_chunk == new_m) ? 1.f : expf(m_chunk - new_m);
            l_grp = __fmaf_rn(l_grp, s_old, __fmul_rn(l_chunk, s_new));
            for (int i = 0; i < n_elem; ++i) {
                acc_grp[i] = __fmaf_rn(acc_grp[i], s_old, __fmul_rn(acc_chunk[i], s_new));
            }
            m_grp = new_m;
        }
        ++chk_in_grp;
        if (chk_in_grp == g_chunks || last_chunk) {
            if (first_grp) {
                m_tot = m_grp;
                l_tot = l_grp;
                for (int i = 0; i < n_elem; ++i) acc_tot[i] = acc_grp[i];
                first_grp = false;
            } else {
                const float new_m = fmaxf(m_tot, m_grp);
                const float s_old = (m_tot == new_m) ? 1.f : expf(m_tot - new_m);
                const float s_new = (m_grp == new_m) ? 1.f : expf(m_grp - new_m);
                l_tot = __fmaf_rn(l_tot, s_old, __fmul_rn(l_grp, s_new));
                for (int i = 0; i < n_elem; ++i) {
                    acc_tot[i] = __fmaf_rn(acc_tot[i], s_old, __fmul_rn(acc_grp[i], s_new));
                }
                m_tot = new_m;
            }
            first_in_grp = true;
            chk_in_grp = 0;
        }
    }

    const float inv_l = __fdiv_rn(1.f, l_tot);
    for (int i = 0; i < n_elem; ++i) {
        const int d = lane + i * 32;
        if (d < dim) o_row[d] = from_f32<T>(__fmul_rn(acc_tot[i], inv_l));
    }
}

// ---------- Split-K Pass 2: Parallel 2-Level Combine Kernel ----------
// Grid = (rows * hq, ceil(dim / 32)), block = kWarps * 32 (4 or 16 warps).
// In each wave of kWarps groups, warp w reduces group (g0 + w) of g_chunks chunks in parallel
// (with fully unrolled register prefetching—zero stack spills), writes to SMEM, and warp 0 merges
// the wave's group results in exact order 0 .. n_groups - 1 (identical for any kWarps).
template <class T, int kWarps>
__global__ void __launch_bounds__(kWarps * 32) paged_attention_combine_kernel(
    const float* __restrict__ ws_o, const float2* __restrict__ ws_ml,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ kv_lens, T* __restrict__ o,
    int64_t hq, int64_t dim, int64_t batch, int64_t max_chunks) {
    const int64_t rh = blockIdx.x;
    const int64_t row = rh / hq;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t d = static_cast<int64_t>(blockIdx.y) * 32 + lane;
    const bool valid_d = (d < dim);

    const int64_t b = sequence_of(row, cu_seqlens, batch);
    const int64_t count = visible_count(row, b, cu_seqlens, kv_lens, batch);
    if (count <= 0) {
        if (warp == 0 && valid_d) o[rh * dim + d] = from_f32<T>(0.f);
        return;
    }

    __shared__ float smem_acc[kWarps][32];
    __shared__ float2 smem_ml[kWarps];

    const int64_t n_chunks = num_chunks_for(count);
    const int64_t g_chunks = group_chunks_for(count);  // 4, 8, or 16
    const int64_t n_groups = (n_chunks + g_chunks - 1) / g_chunks;
    const int64_t base_slot = rh * max_chunks;
    const float* o_col = ws_o + base_slot * dim + d;
    const float2* ml_base = ws_ml + base_slot;

    float m_tot = -CUDART_INF_F, l_tot = 0.f, acc_tot = 0.f;
    bool first_grp = true;

    for (int64_t g0 = 0; g0 < n_groups; g0 += kWarps) {
        const int64_t g = g0 + warp;
        if (g < n_groups) {
            const int64_t c_start = g * g_chunks;
            const int g_len = static_cast<int>(
                (n_chunks - c_start < g_chunks) ? (n_chunks - c_start) : g_chunks);
            const float2 ml_lane =
                (lane < g_len) ? ml_base[c_start + lane] : make_float2(-CUDART_INF_F, 0.f);
            const float* g_col = o_col + c_start * dim;

            float mg = -CUDART_INF_F, lg = 0.f, accg = 0.f;
            if (g_len == 16) {
                float ac0[8], ac1[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) ac0[k] = valid_d ? g_col[k * dim] : 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) ac1[k] = valid_d ? g_col[(k + 8) * dim] : 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float mc = __shfl_sync(0xffffffffu, ml_lane.x, k);
                    const float lc = __shfl_sync(0xffffffffu, ml_lane.y, k);
                    merge_chunk_scalar(k == 0, mg, lg, accg, mc, lc, ac0[k]);
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float mc = __shfl_sync(0xffffffffu, ml_lane.x, k + 8);
                    const float lc = __shfl_sync(0xffffffffu, ml_lane.y, k + 8);
                    merge_chunk_scalar(false, mg, lg, accg, mc, lc, ac1[k]);
                }
            } else if (g_len == 8) {
                float ac[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) ac[k] = valid_d ? g_col[k * dim] : 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float mc = __shfl_sync(0xffffffffu, ml_lane.x, k);
                    const float lc = __shfl_sync(0xffffffffu, ml_lane.y, k);
                    merge_chunk_scalar(k == 0, mg, lg, accg, mc, lc, ac[k]);
                }
            } else if (g_len == 4) {
                float ac[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) ac[k] = valid_d ? g_col[k * dim] : 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float mc = __shfl_sync(0xffffffffu, ml_lane.x, k);
                    const float lc = __shfl_sync(0xffffffffu, ml_lane.y, k);
                    merge_chunk_scalar(k == 0, mg, lg, accg, mc, lc, ac[k]);
                }
            } else {
                bool first_c = true;
                for (int k = 0; k < g_len; ++k) {
                    const float mc = __shfl_sync(0xffffffffu, ml_lane.x, k);
                    const float lc = __shfl_sync(0xffffffffu, ml_lane.y, k);
                    const float ac = valid_d ? g_col[k * dim] : 0.f;
                    merge_chunk_scalar(first_c, mg, lg, accg, mc, lc, ac);
                    first_c = false;
                }
            }
            smem_acc[warp][lane] = accg;
            if (lane == 0) smem_ml[warp] = make_float2(mg, lg);
        }
        __syncthreads();

        if (warp == 0) {
            const int wave_n =
                static_cast<int>((n_groups - g0 < kWarps) ? (n_groups - g0) : kWarps);
            for (int w = 0; w < wave_n; ++w) {
                const float2 ml = smem_ml[w];
                const float ag = smem_acc[w][lane];
                merge_chunk_scalar(first_grp, m_tot, l_tot, acc_tot, ml.x, ml.y, ag);
                first_grp = false;
            }
        }
        if (g0 + kWarps < n_groups) __syncthreads();
    }

    if (warp == 0 && valid_d) {
        const float inv_l = __fdiv_rn(1.f, l_tot);
        o[rh * dim + d] = from_f32<T>(__fmul_rn(acc_tot, inv_l));
    }
}

template <class T>
int32_t launch_combine(const float* ws_o, const float2* ws_ml, const int32_t* cu,
                       const int32_t* lens, T* o, int64_t rows, int64_t hq, int64_t dim,
                       int64_t batch, int64_t max_chunks, cudaStream_t stream) {
    const dim3 grid2(static_cast<unsigned>(rows * hq), static_cast<unsigned>((dim + 31) / 32));
    if (rows <= 4) {
        paged_attention_combine_kernel<T, 16><<<grid2, 16 * 32, 0, stream>>>(
            ws_o, ws_ml, cu, lens, o, hq, dim, batch, max_chunks);
    } else {
        paged_attention_combine_kernel<T, 4><<<grid2, 4 * 32, 0, stream>>>(
            ws_o, ws_ml, cu, lens, o, hq, dim, batch, max_chunks);
    }
    return launch_status();
}

template <class T, int kMaxPerLane>
int32_t launch_general(const oi_tensor_t& q, const oi_tensor_t& kc, const oi_tensor_t& vc,
                       const oi_tensor_t& table, const oi_tensor_t& cu, const oi_tensor_t& lens,
                       const oi_tensor_t& o, int64_t rows, int64_t hq, int64_t hkv, int64_t dim,
                       int64_t batch, int64_t max_chunks, float scale, bool use_splitk, float* ws_o,
                       float2* ws_ml, cudaStream_t stream) {
    const int64_t G = hq / hkv;
    const int64_t g_groups = (G + kMaxWarps - 1) / kMaxWarps;
    const int warps = static_cast<int>(G < kMaxWarps ? G : kMaxWarps);
    const int threads = warps * 32;

    if (use_splitk) {
        const dim3 grid1(static_cast<unsigned>(max_chunks), static_cast<unsigned>(hkv * g_groups),
                         static_cast<unsigned>(rows));
        paged_attention_splitk_general_kernel<T, kMaxPerLane><<<grid1, threads, 0, stream>>>(
            static_cast<const T*>(q.data), static_cast<const T*>(kc.data),
            static_cast<const T*>(vc.data), static_cast<const int32_t*>(table.data),
            static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data), ws_o,
            ws_ml, hq, hkv, g_groups, dim, kc.shape[1], kc.stride[0], vc.stride[0], batch,
            table.shape[1], max_chunks, scale);
        if (int32_t err = launch_status()) return err;

        return launch_combine<T>(ws_o, ws_ml, static_cast<const int32_t*>(cu.data),
                                 static_cast<const int32_t*>(lens.data), static_cast<T*>(o.data),
                                 rows, hq, dim, batch, max_chunks, stream);
    }

    const unsigned grid = static_cast<unsigned>(rows * hkv * g_groups);
    paged_attention_single_general_kernel<T, kMaxPerLane><<<grid, threads, 0, stream>>>(
        static_cast<const T*>(q.data), static_cast<const T*>(kc.data),
        static_cast<const T*>(vc.data), static_cast<const int32_t*>(table.data),
        static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data),
        static_cast<T*>(o.data), hq, hkv, g_groups, dim, kc.shape[1], kc.stride[0], vc.stride[0],
        batch, table.shape[1], scale);
    return launch_status();
}

template <class T>
int32_t run_paged_attention(const oi_tensor_t* in, oi_tensor_t* out, float scale, void* ws,
                            size_t ws_bytes, cudaStream_t stream) {
    const oi_tensor_t &q = in[0], &kc = in[1], &vc = in[2], &table = in[3], &cu = in[4],
                      &lens = in[5];
    const oi_tensor_t& o = out[0];
    if (!dtypes_are(in, 3, DTypeOf<T>::value) || !dtypes_are(in + 3, 3, OI_DTYPE_I32) ||
        o.dtype != DTypeOf<T>::value || !valid_kv_caches(kc, vc))
        return OI_ERR_INVALID_ARG;
    if (q.ndim != 3 || o.ndim != 3 || table.ndim != 2 || cu.ndim != 1 || lens.ndim != 1)
        return OI_ERR_INVALID_ARG;
    const int64_t rows = q.shape[0], hq = q.shape[1], dim = q.shape[2], batch = table.shape[0];
    const int64_t block_size = kc.shape[1], hkv = kc.shape[2], table_width = table.shape[1];
    if (rows < 0 || batch < 0 || table_width < 0 || block_size <= 0 || hkv <= 0 || hq <= 0 ||
        hq % hkv != 0 || dim <= 0 || dim != kc.shape[3] || dim > 1024 ||
        table_width > INT64_MAX / block_size || o.shape[0] != rows || o.shape[1] != hq ||
        o.shape[2] != dim || cu.shape[0] != batch + 1 || lens.shape[0] != batch ||
        !is_contiguous(q) || !is_contiguous(o) || !is_contiguous(table) || !is_contiguous(cu) ||
        !is_contiguous(lens))
        return OI_ERR_INVALID_ARG;

    if (rows == 0) return OI_OK;

    const int64_t max_kv = table_width * block_size;
    const int64_t max_chunks = max_chunks_for(max_kv);
    size_t o_aligned = 0, need_ws = 0;
    const bool ws_ok = split_workspace_layout(rows, hq, dim, max_chunks, &o_aligned, &need_ws);
    const bool use_splitk = ws_ok && rows <= kMaxSplitRows && max_chunks > 1 && ws != nullptr &&
                            ws_bytes >= need_ws && aligned16(ws);
    auto* ws_o = use_splitk ? static_cast<float*>(ws) : nullptr;
    auto* ws_ml =
        use_splitk ? reinterpret_cast<float2*>(static_cast<char*>(ws) + o_aligned) : nullptr;

    const bool fast_d256 = (dim == kFastDim) && aligned16(q.data) && aligned16(kc.data) &&
                           aligned16(vc.data) && aligned16(o.data) &&
                           ((kc.stride[0] * static_cast<int64_t>(sizeof(T))) & 15) == 0 &&
                           ((vc.stride[0] * static_cast<int64_t>(sizeof(T))) & 15) == 0;

    if (fast_d256) {
        const int64_t G = hq / hkv;
        const int64_t g_groups = (G + kMaxWarps - 1) / kMaxWarps;
        const int warps = static_cast<int>(G < kMaxWarps ? G : kMaxWarps);
        const int threads = warps * 32;

        if (use_splitk) {
            const dim3 grid1(static_cast<unsigned>(max_chunks),
                             static_cast<unsigned>(hkv * g_groups), static_cast<unsigned>(rows));
            paged_attention_splitk_d256_kernel<T><<<grid1, threads, 0, stream>>>(
                static_cast<const T*>(q.data), static_cast<const T*>(kc.data),
                static_cast<const T*>(vc.data), static_cast<const int32_t*>(table.data),
                static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data), ws_o,
                ws_ml, hq, hkv, g_groups, block_size, kc.stride[0], vc.stride[0], batch,
                table_width, max_chunks, scale);
            if (int32_t err = launch_status()) return err;

            return launch_combine<T>(ws_o, ws_ml, static_cast<const int32_t*>(cu.data),
                                     static_cast<const int32_t*>(lens.data),
                                     static_cast<T*>(o.data), rows, hq, dim, batch, max_chunks,
                                     stream);
        }

        // Prefill heuristic: share KV loads across BM=2 rows when rows > batch.
        constexpr int kBM = 2;
        if (rows >= kBM && rows > batch) {
            const int64_t q_tiles = (rows + kBM - 1) / kBM;
            const unsigned grid = static_cast<unsigned>(q_tiles * hkv * g_groups);
            paged_attention_prefill_d256_kernel<T, kBM><<<grid, threads, 0, stream>>>(
                static_cast<const T*>(q.data), static_cast<const T*>(kc.data),
                static_cast<const T*>(vc.data), static_cast<const int32_t*>(table.data),
                static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data),
                static_cast<T*>(o.data), rows, hq, hkv, g_groups, block_size, kc.stride[0],
                vc.stride[0], batch, table_width, scale);
            return launch_status();
        }

        const unsigned grid = static_cast<unsigned>(rows * hkv * g_groups);
        paged_attention_single_d256_kernel<T><<<grid, threads, 0, stream>>>(
            static_cast<const T*>(q.data), static_cast<const T*>(kc.data),
            static_cast<const T*>(vc.data), static_cast<const int32_t*>(table.data),
            static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data),
            static_cast<T*>(o.data), hq, hkv, g_groups, block_size, kc.stride[0], vc.stride[0],
            batch, table_width, scale);
        return launch_status();
    }

    if (dim <= 128) {
        return launch_general<T, 4>(q, kc, vc, table, cu, lens, o, rows, hq, hkv, dim, batch,
                                    max_chunks, scale, use_splitk, ws_o, ws_ml, stream);
    }
    if (dim <= 256) {
        return launch_general<T, 8>(q, kc, vc, table, cu, lens, o, rows, hq, hkv, dim, batch,
                                    max_chunks, scale, use_splitk, ws_o, ws_ml, stream);
    }
    return launch_general<T, 32>(q, kc, vc, table, cu, lens, o, rows, hq, hkv, dim, batch,
                                 max_chunks, scale, use_splitk, ws_o, ws_ml, stream);
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n_inputs, const void* attrs,
                              size_t attrs_len) {
    if (max_inputs == nullptr || n_inputs != 6 || attrs == nullptr ||
        attrs_len != sizeof(oi::AttentionAttrs)) {
        return 0;
    }
    const oi_tensor_t &q = max_inputs[0], &kc = max_inputs[1], &table = max_inputs[3];
    if (q.ndim != 3 || kc.ndim != 4 || table.ndim != 2) return 0;
    const int64_t max_rows = q.shape[0];
    const int64_t hq = q.shape[1];
    const int64_t dim = q.shape[2];
    const int64_t block_size = kc.shape[1];
    const int64_t table_width = table.shape[1];
    if (max_rows <= 0 || hq <= 0 || dim <= 0 || dim > 1024 || block_size <= 0 || table_width <= 0 ||
        table_width > INT64_MAX / block_size) {
        return 0;
    }
    const int64_t max_chunks = oi::max_chunks_for(table_width * block_size);
    if (max_chunks <= 1) return 0;
    const int64_t split_rows = (max_rows < oi::kMaxSplitRows) ? max_rows : oi::kMaxSplitRows;
    size_t o_aligned = 0, total = 0;
    if (!oi::split_workspace_layout(split_rows, hq, dim, max_chunks, &o_aligned, &total)) {
        return oi::kMaxWorkspaceBytes;
    }
    return total < oi::kMaxWorkspaceBytes ? total : oi::kMaxWorkspaceBytes;
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws,
                         size_t ws_bytes, void* stream) {
    if (n_in != 6 || n_out != 1 || attrs == nullptr || attrs_len != sizeof(oi::AttentionAttrs))
        return OI_ERR_INVALID_ARG;
    oi::AttentionAttrs a{};
    std::memcpy(&a, attrs, sizeof(a));
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_paged_attention<decltype(t)>(in, out, a.scale, ws, ws_bytes,
                                                    static_cast<cudaStream_t>(stream));
    });
}
