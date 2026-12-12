// moe_gemm (bf16 -> bf16): grouped GEMM for MoE, generic tensor-core tier.
//   inputs:  x [M, K] bf16 (contiguous),
//            offsets [E+1] i32 (contiguous, device-resident, 0 <= offsets[0] <= ... <= offsets[E] <= M),
//            w [E, N, K] bf16 (contiguous; row-major [N, K] per expert, y = x * W^T)
//   outputs: y [M, N] bf16 (contiguous; rows outside [offsets[0], offsets[E]) untouched)
//   attrs:   none; workspace: none; CUDA-Graph capturable (SM count cached in oi_init).
//
// Generic tier geometry: BM=16, BN=64, BK=64, 4 warps (each warp owns a 16x16 slice via two
// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ops), 3-stage cp.async pipeline with
// XOR-swizzled 128B-wide smem and ldmatrix.x4. Persistent tiles are scheduled m-tile-major
// (m_tile = u / n_tiles, n_tile = u % n_tiles): consecutive CTAs process all n-tiles of an
// m-tile concurrently to share x in L2, while adjacent m-tiles of the same expert are only
// n_tiles (16..32) apart — well inside the ~564 concurrent CTAs on sm_120 — and one expert's
// entire W (2..4 MiB) stays hot in L2, so concurrent blocks also share W tiles when an expert
// has many rows. Fixed K-chunk and MMA order guarantees bitwise batch invariance.
#include <algorithm>
#include <climits>
#include <cstdint>

#include "common.cuh"

namespace oi {
namespace {

constexpr int kBM = 16;
constexpr int kBN = 64;
constexpr int kBK = 64;
constexpr int kStages = 3;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kMaxExperts = 2048;

constexpr uint32_t kAStageBytes = kBM * kBK * sizeof(__nv_bfloat16);
constexpr uint32_t kBStageBytes = kBN * kBK * sizeof(__nv_bfloat16);
constexpr uint32_t kPipeSmemBytes = kStages * (kAStageBytes + kBStageBytes);

// Cached device state owned by an op instance (created in oi_init, freed in oi_destroy).
struct MoeGemmState {
    int32_t sm_count;  // multiprocessor count used to size the persistent grid during capture
};

// Dispatch tier selected by M in oi_run; warp-GEMV (M <= 32) and 64x128 (large M) plug in here.
enum class Tier {
    Generic,  // BM=16, BN=64, BK=64 persistent tensor-core kernel
};

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 ::"r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_zfill(uint32_t smem_addr, const void* gmem_ptr,
                                                     int src_size) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], uint32_t a0, uint32_t a1,
                                                  uint32_t a2, uint32_t a3, uint32_t b0,
                                                  uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// Issue async 16-byte loads for one BK=64 stage: 1 predicated zero-fill chunk of A and 4 chunks
// of B per thread. Passing x with src_size=0 avoids touching out-of-segment global memory.
__device__ __forceinline__ void load_tile_stage(
    uint32_t a_smem_base, uint32_t b_smem_base, int stage, int k_tile,
    uint32_t a_smem_store_off, uint32_t b_smem_store_off0,
    const __nv_bfloat16* x_fallback, const __nv_bfloat16* a_gmem_row, bool a_valid, int a_src_size,
    const __nv_bfloat16* b_gmem_base, int32_t K) {
    const int64_t k_base = int64_t(k_tile) * kBK;
    const uint32_t a_dst =
        a_smem_base + static_cast<uint32_t>(stage) * kAStageBytes + a_smem_store_off;
    const void* a_src = a_valid ? static_cast<const void*>(a_gmem_row + k_base)
                                : static_cast<const void*>(x_fallback);
    cp_async_cg_16_zfill(a_dst, a_src, a_src_size);

    const uint32_t b_dst0 =
        b_smem_base + static_cast<uint32_t>(stage) * kBStageBytes + b_smem_store_off0;
    const __nv_bfloat16* b_src0 = b_gmem_base + k_base;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        cp_async_cg_16(b_dst0 + static_cast<uint32_t>(i) * (16u * 128u),
                       b_src0 + int64_t(i * 16) * K);
    }
}

// Persistent grouped GEMM kernel. Both A [16, 64] and B [64, 64] have 128-byte rows (8 x 16B
// chunks) swizzled by (chunk ^ (row & 7)) so cp.async writes and ldmatrix.x4 reads are bank-
// conflict-free. Each warp loads a 16x16 B slice in one ldmatrix.x4 (matrices 0,2 -> n_sub 0
// k 0..15; matrices 1,3 -> n_sub 1 k 0..15), requiring no transpose for row-major W[N, K].
__global__ void __launch_bounds__(kThreads, 3) moe_gemm_generic_kernel(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ offsets,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ y,
    int32_t E, int32_t N, int32_t K) {
    extern __shared__ uint4 dyn_smem[];
    __shared__ int32_t s_warp_sums[kWarps];

    uint8_t* smem_bytes = reinterpret_cast<uint8_t*>(dyn_smem);
    const uint32_t a_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_bytes));
    const uint32_t b_smem_base = a_smem_base + kStages * kAStageBytes;
    int32_t* s_offsets = reinterpret_cast<int32_t*>(smem_bytes + kPipeSmemBytes);
    int32_t* s_tile_prefix = s_offsets + (E + 1);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int32_t i = tid; i <= E; i += kThreads) {
        s_offsets[i] = offsets[i];
    }
    __syncthreads();

    // Block-wide exclusive/inclusive prefix sum of per-expert M-tile counts over E entries.
    if (tid == 0) {
        s_tile_prefix[0] = 0;
    }
    int32_t running_base = 0;
    for (int32_t base = 0; base < E; base += kThreads) {
        const int32_t e = base + tid;
        int32_t cnt = 0;
        if (e < E) {
            const int32_t seg_len = s_offsets[e + 1] - s_offsets[e];
            cnt = (seg_len > 0) ? ((seg_len + kBM - 1) / kBM) : 0;
        }

        int32_t val = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t up = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) val += up;
        }
        if (lane == 31) {
            s_warp_sums[warp] = val;
        }
        __syncthreads();

        int32_t warp_off = 0;
#pragma unroll
        for (int w_idx = 0; w_idx < kWarps; ++w_idx) {
            if (w_idx < warp) warp_off += s_warp_sums[w_idx];
        }
        const int32_t chunk_total =
            s_warp_sums[0] + s_warp_sums[1] + s_warp_sums[2] + s_warp_sums[3];

        if (e < E) {
            s_tile_prefix[e + 1] = running_base + warp_off + val;
        }
        running_base += chunk_total;
        __syncthreads();
    }

    const int32_t total_m_tiles = s_tile_prefix[E];
    const int32_t n_tiles = N / kBN;
    const int64_t total_tiles = int64_t(total_m_tiles) * n_tiles;
    if (total_tiles == 0) return;

    const int num_k_tiles = K / kBK;

    // Thread-invariant smem offsets for cp.async stores and ldmatrix.x4 loads.
    const int cp_row = tid >> 3;
    const int cp_chunk = tid & 7;
    const uint32_t cp_swizzled_byte = static_cast<uint32_t>((cp_chunk ^ (cp_row & 7)) << 4);
    const uint32_t a_smem_store_off = static_cast<uint32_t>(cp_row * 128) + cp_swizzled_byte;
    const uint32_t b_smem_store_off0 = a_smem_store_off;

    const int ld_row_local = lane & 15;
    const int ld_half = lane >> 4;
    const int ld_base_chunk = ld_half ^ (ld_row_local & 7);
    const uint32_t a_ld_row_byte = static_cast<uint32_t>(ld_row_local * 128);
    const uint32_t b_ld_row_byte = static_cast<uint32_t>((warp * 16 + ld_row_local) * 128);
    uint32_t a_ld_off[4];
    uint32_t b_ld_off[4];
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const uint32_t col_byte = static_cast<uint32_t>((ld_base_chunk ^ (ki * 2)) << 4);
        a_ld_off[ki] = a_ld_row_byte + col_byte;
        b_ld_off[ki] = b_ld_row_byte + col_byte;
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    for (int64_t u = static_cast<int64_t>(blockIdx.x); u < total_tiles;
         u += static_cast<int64_t>(gridDim.x)) {
        const int32_t m_tile = static_cast<int32_t>(u / n_tiles);
        const int32_t n_tile = static_cast<int32_t>(u % n_tiles);

        // upper_bound(s_tile_prefix[0..E], m_tile) - 1 skips empty experts automatically.
        int32_t lo = 0, hi = E;
        while (lo < hi) {
            const int32_t mid = lo + ((hi - lo) >> 1);
            if (s_tile_prefix[mid] <= m_tile) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const int32_t expert = lo - 1;
        const int32_t seg_start = s_offsets[expert];
        const int32_t seg_end = s_offsets[expert + 1];
        const int32_t m_base = seg_start + (m_tile - s_tile_prefix[expert]) * kBM;
        const int32_t n_base = n_tile * kBN;

        const int32_t a_global_row = m_base + cp_row;
        const bool a_valid = (a_global_row < seg_end);
        const int a_src_size = a_valid ? 16 : 0;
        const __nv_bfloat16* a_gmem_row =
            a_valid ? (x + int64_t(a_global_row) * K + cp_chunk * 8) : x;
        const __nv_bfloat16* b_gmem_base =
            w + (int64_t(expert) * N + n_base + cp_row) * K + cp_chunk * 8;

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

#pragma unroll
        for (int s = 0; s < kStages - 1; ++s) {
            if (s < num_k_tiles) {
                load_tile_stage(a_smem_base, b_smem_base, s, s, a_smem_store_off,
                                b_smem_store_off0, x, a_gmem_row, a_valid, a_src_size,
                                b_gmem_base, K);
            }
            cp_async_commit();
        }

        int read_stage = 0;
        int write_stage = kStages - 1;
        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            cp_async_wait<kStages - 2>();
            __syncthreads();

            const int prefetch_k = k_tile + (kStages - 1);
            if (prefetch_k < num_k_tiles) {
                load_tile_stage(a_smem_base, b_smem_base, write_stage, prefetch_k,
                                a_smem_store_off, b_smem_store_off0, x, a_gmem_row, a_valid,
                                a_src_size, b_gmem_base, K);
            }
            cp_async_commit();

            const uint32_t a_stage =
                a_smem_base + static_cast<uint32_t>(read_stage) * kAStageBytes;
            const uint32_t b_stage =
                b_smem_base + static_cast<uint32_t>(read_stage) * kBStageBytes;

            uint32_t a_reg[2][4];
            uint32_t b_reg[2][4];
            ldmatrix_x4(a_reg[0][0], a_reg[0][1], a_reg[0][2], a_reg[0][3], a_stage + a_ld_off[0]);
            ldmatrix_x4(b_reg[0][0], b_reg[0][1], b_reg[0][2], b_reg[0][3], b_stage + b_ld_off[0]);

#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int cur = ki & 1;
                const int nxt = cur ^ 1;
                if (ki < 3) {
                    ldmatrix_x4(a_reg[nxt][0], a_reg[nxt][1], a_reg[nxt][2], a_reg[nxt][3],
                                a_stage + a_ld_off[ki + 1]);
                    ldmatrix_x4(b_reg[nxt][0], b_reg[nxt][1], b_reg[nxt][2], b_reg[nxt][3],
                                b_stage + b_ld_off[ki + 1]);
                }
                mma_m16n8k16_bf16(acc[0], a_reg[cur][0], a_reg[cur][1], a_reg[cur][2],
                                  a_reg[cur][3], b_reg[cur][0], b_reg[cur][2]);
                mma_m16n8k16_bf16(acc[1], a_reg[cur][0], a_reg[cur][1], a_reg[cur][2],
                                  a_reg[cur][3], b_reg[cur][1], b_reg[cur][3]);
            }

            read_stage = (read_stage + 1 == kStages) ? 0 : (read_stage + 1);
            write_stage = (write_stage + 1 == kStages) ? 0 : (write_stage + 1);
        }

        const int32_t row0 = m_base + group_id;
        const int32_t row1 = row0 + 8;
        const int32_t col0 = n_base + warp * 16 + tid_in_group * 2;
        const int32_t col1 = col0 + 8;

        if (row0 < seg_end) {
            __nv_bfloat16* y_row0 = y + int64_t(row0) * N;
            *reinterpret_cast<__nv_bfloat162*>(y_row0 + col0) =
                __floats2bfloat162_rn(acc[0][0], acc[0][1]);
            *reinterpret_cast<__nv_bfloat162*>(y_row0 + col1) =
                __floats2bfloat162_rn(acc[1][0], acc[1][1]);
        }
        if (row1 < seg_end) {
            __nv_bfloat16* y_row1 = y + int64_t(row1) * N;
            *reinterpret_cast<__nv_bfloat162*>(y_row1 + col0) =
                __floats2bfloat162_rn(acc[0][2], acc[0][3]);
            *reinterpret_cast<__nv_bfloat162*>(y_row1 + col1) =
                __floats2bfloat162_rn(acc[1][2], acc[1][3]);
        }

        // Drain empty trailing cp.async commits and sync before the next tile reuses smem stages.
        cp_async_wait<0>();
        __syncthreads();
    }
}

int32_t check(const oi_tensor_t* in, int32_t n_in, const oi_tensor_t* out, int32_t n_out,
              size_t attrs_len) {
    if (n_in != 3 || n_out != 1 || attrs_len != 0) return OI_ERR_INVALID_ARG;
    const oi_tensor_t &x = in[0], &offsets = in[1], &w = in[2], &y = out[0];
    if (x.dtype != OI_DTYPE_BF16 || offsets.dtype != OI_DTYPE_I32 || w.dtype != OI_DTYPE_BF16 ||
        y.dtype != OI_DTYPE_BF16 || x.ndim != 2 || offsets.ndim != 1 || w.ndim != 3 ||
        y.ndim != 2) {
        return OI_ERR_INVALID_ARG;
    }
    const int64_t M = x.shape[0], K = x.shape[1], E = w.shape[0], N = w.shape[1];
    if (M < 0 || K < 0 || E < 0 || N < 0 || w.shape[2] != K || offsets.shape[0] != E + 1 ||
        y.shape[0] != M || y.shape[1] != N || !is_contiguous(x) || !is_contiguous(offsets) ||
        !is_contiguous(w) || !is_contiguous(y)) {
        return OI_ERR_INVALID_ARG;
    }
    if (!is_aligned16(x.data) || !is_aligned16(w.data) || !is_aligned16(y.data)) {
        return OI_ERR_INVALID_ARG;
    }
    if (K == 0 || N == 0 || (K % kBK) != 0 || (N % kBN) != 0 || E > kMaxExperts ||
        M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) {
        return OI_ERR_UNSUPPORTED;
    }
    return OI_OK;
}

Tier select_tier(int64_t /*M*/) {
    return Tier::Generic;
}

int32_t launch_generic(const MoeGemmState& state, const oi_tensor_t& x,
                       const oi_tensor_t& offsets, const oi_tensor_t& w, oi_tensor_t& y,
                       cudaStream_t stream) {
    const int64_t M = x.shape[0], K = x.shape[1], E = w.shape[0], N = w.shape[1];
    const int64_t max_m_tiles = std::min(E, M) + M / kBM;
    const int64_t n_tiles = N / kBN;
    const int64_t max_tiles = max_m_tiles * n_tiles;

    const size_t smem_bytes =
        kPipeSmemBytes + static_cast<size_t>(2 * (E + 1)) * sizeof(int32_t);
    const int64_t blocks_per_sm = (smem_bytes <= 33792u) ? 3 : 2;
    const unsigned grid =
        static_cast<unsigned>(std::min(max_tiles, int64_t(state.sm_count) * blocks_per_sm));

    moe_gemm_generic_kernel<<<grid, kThreads, smem_bytes, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const int32_t*>(offsets.data),
        static_cast<const __nv_bfloat16*>(w.data), static_cast<__nv_bfloat16*>(y.data),
        static_cast<int32_t>(E), static_cast<int32_t>(N), static_cast<int32_t>(K));
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_init(const oi_init_args_t* args, void** op_state) {
    if (args == nullptr || op_state == nullptr || args->attrs_len != 0) {
        return OI_ERR_INVALID_ARG;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, args->device) !=
            cudaSuccess ||
        sm_count <= 0) {
        return OI_ERR_CUDA;
    }
    *op_state = new oi::MoeGemmState{static_cast<int32_t>(sm_count)};
    return OI_OK;
}

OI_EXPORT void oi_destroy(void* op_state) {
    delete static_cast<oi::MoeGemmState*>(op_state);
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out, const void*, size_t attrs_len, void*,
                         size_t, void* stream) {
    if (ctx == nullptr || ctx->op_state == nullptr) return OI_ERR_INVALID_ARG;
    if (int32_t err = oi::check(in, n_in, out, n_out, attrs_len)) return err;
    const int64_t M = in[0].shape[0];
    const int64_t E = in[2].shape[0];
    if (M == 0 || E == 0) return OI_OK;

    const auto& state = *static_cast<const oi::MoeGemmState*>(ctx->op_state);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    switch (oi::select_tier(M)) {
        case oi::Tier::Generic:
            return oi::launch_generic(state, in[0], in[1], in[2], out[0], cu_stream);
    }
    return OI_ERR_UNSUPPORTED;
}
