// moe_dispatch (stable counting sort of token-expert slots + vectorized 16-byte row gather)
//   inputs:  x [T, H] bf16, ids [T, K] i32 (contiguous; H % 8 == 0)
//   outputs: x_sorted [T*K, H] bf16, inv [T, K] i32, offsets [E+1] i32 (contiguous)
//   attrs:   struct MoeDispatchAttrs { int32_t num_experts; } (E >= 1)
//
// Deterministic, CUDA-Graph-capturable 4-pass counting sort over chunks of 256 slots:
//   1. Per-chunk expert histograms into workspace hist[num_chunks, E].
//   2. Exclusive scan over chunks per expert (in-place in hist) + exclusive scan of expert
//      totals into offsets[0..E].
//   3. Per-chunk stable rank (warp match + earlier-warp count) -> inv[s] and
//      sorted_to_token[pos] = s / K.
//   4. Vectorized 16-byte gather x_sorted[pos] = x[sorted_to_token[pos]].
// Out-of-range expert ids are clamped into [0, E-1] so malformed inputs never write OOB.
#include <climits>
#include <cstdint>
#include <cstring>

#include "common.cuh"

namespace oi {
namespace {

struct MoeDispatchAttrs {
    int32_t num_experts;  // total number of experts E (>= 1)
};

constexpr int32_t kChunk = 256;
constexpr int32_t kSmemMaxExperts = 8192;  // 32 KiB dynamic shared memory limit

inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

inline size_t align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

inline size_t hist_bytes(int64_t N, int32_t E) {
    if (N <= 0 || E <= 0) return 0;
    const int64_t num_chunks = (N + kChunk - 1) / kChunk;
    return static_cast<size_t>(num_chunks) * static_cast<size_t>(E) * sizeof(int32_t);
}

inline size_t workspace_bytes_for(int64_t N, int32_t E) {
    if (N <= 0 || E <= 0) return 0;
    const size_t hb = align_up(hist_bytes(N, E), 256);
    const size_t map_bytes = static_cast<size_t>(N) * sizeof(int32_t);
    return hb + map_bytes;
}

__device__ __forceinline__ int32_t clamp_expert(int32_t e, int32_t E) {
    // Ids from moe_route are in [0, E); clamp any out-of-range id into [0, E-1] to prevent OOB.
    if (e < 0) return 0;
    if (e >= E) return E - 1;
    return e;
}

// Pass 1 (fast path, E <= 8192): per-chunk histogram in shared memory, coalesced store to hist.
__global__ void hist_chunks_smem_kernel(const int32_t* __restrict__ ids,
                                        int32_t* __restrict__ hist,
                                        int64_t N, int32_t E) {
    extern __shared__ int32_t smem_hist[];
    const int tid = threadIdx.x;
    const int64_t c = blockIdx.x;

    for (int32_t e = tid; e < E; e += kChunk) {
        smem_hist[e] = 0;
    }
    __syncthreads();

    const int64_t s = c * kChunk + tid;
    if (s < N) {
        atomicAdd(&smem_hist[clamp_expert(ids[s], E)], 1);
    }
    __syncthreads();

    int32_t* dst = hist + c * E;
    for (int32_t e = tid; e < E; e += kChunk) {
        dst[e] = smem_hist[e];
    }
}

// Pass 1 (fallback, E > 8192): direct per-chunk histogram into zeroed global hist.
__global__ void hist_chunks_global_kernel(const int32_t* __restrict__ ids,
                                          int32_t* __restrict__ hist,
                                          int64_t N, int32_t E) {
    const int64_t c = blockIdx.x;
    const int64_t s = c * kChunk + threadIdx.x;
    if (s < N) {
        atomicAdd(&hist[c * E + clamp_expert(ids[s], E)], 1);
    }
}

// Pass 2a: exclusive scan over chunks for each expert (coalesced across experts) and write
// each expert's total count into offsets[e].
__global__ void scan_chunks_kernel(int32_t* __restrict__ hist,
                                   int32_t* __restrict__ offsets,
                                   int32_t num_chunks, int32_t E) {
    const int32_t e = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
    if (e >= E) return;

    int32_t running = 0;
    for (int32_t c = 0; c < num_chunks; ++c) {
        const int64_t idx = static_cast<int64_t>(c) * E + e;
        const int32_t cnt = hist[idx];
        hist[idx] = running;
        running += cnt;
    }
    offsets[e] = running;
}

// Pass 2b: single-block exclusive prefix sum of offsets[0..E-1], writing total count to offsets[E].
__global__ void scan_offsets_kernel(int32_t* __restrict__ offsets, int32_t E) {
    __shared__ int32_t warp_sums[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int32_t carry = 0;
    for (int32_t base = 0; base < E; base += 256) {
        const int32_t idx = base + tid;
        const int32_t val = (idx < E) ? offsets[idx] : 0;

        int32_t inc = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t other = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += other;
        }
        if (lane == 31) warp_sums[warp] = inc;
        __syncthreads();

        if (warp == 0) {
            int32_t w = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int32_t other = __shfl_up_sync(0xffffffffu, w, off);
                if (lane >= off) w += other;
            }
            if (lane < 8) warp_sums[lane] = w;
        }
        __syncthreads();

        const int32_t warp_offset = (warp > 0) ? warp_sums[warp - 1] : 0;
        const int32_t excl = carry + warp_offset + (inc - val);
        if (idx < E) {
            offsets[idx] = excl;
        }
        carry += warp_sums[7];
        __syncthreads();
    }

    if (tid == 0) {
        offsets[E] = carry;
    }
}

// Pass 3: compute each slot's exact stable rank within its chunk and expert, then write
// inv[s] = pos and sorted_to_token[pos] = s / K without atomics.
__global__ void scatter_indices_kernel(const int32_t* __restrict__ ids,
                                       const int32_t* __restrict__ chunk_base,
                                       const int32_t* __restrict__ offsets,
                                       int32_t* __restrict__ inv,
                                       int32_t* __restrict__ sorted_to_token,
                                       int64_t N, int64_t K, int32_t E) {
    __shared__ int32_t smem_e[kChunk];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_start = tid & ~31;
    const int64_t c = blockIdx.x;
    const int64_t s = c * kChunk + tid;

    const int32_t my_e = (s < N) ? clamp_expert(ids[s], E) : -1;
    smem_e[tid] = my_e;
    __syncthreads();

    // Earlier warps share uniform bounds (broadcast shared reads, no divergence);
    // same-warp earlier lanes are counted via __match_any_sync.
    int32_t rank = 0;
    for (int j = 0; j < warp_start; ++j) {
        rank += (smem_e[j] == my_e);
    }
    const uint32_t same_mask = __match_any_sync(0xffffffffu, my_e);
    const uint32_t lower_mask = (1u << lane) - 1u;
    rank += __popc(same_mask & lower_mask);

    if (s < N) {
        const int32_t pos = offsets[my_e] + chunk_base[c * E + my_e] + rank;
        inv[s] = pos;
        sorted_to_token[pos] = static_cast<int32_t>(s / K);
    }
}

// Pass 4: vectorized 16-byte row gather from x[sorted_to_token[pos]] into x_sorted[pos].
__global__ void gather_rows_kernel(const uint4* __restrict__ x,
                                   const int32_t* __restrict__ sorted_to_token,
                                   uint4* __restrict__ x_sorted,
                                   int64_t N, int64_t vec_h) {
    const int64_t pos = blockIdx.x;
    if (pos >= N) return;
    const int64_t src_t = sorted_to_token[pos];
    const uint4* src = x + src_t * vec_h;
    uint4* dst = x_sorted + pos * vec_h;
    for (int64_t v = threadIdx.x; v < vec_h; v += blockDim.x) {
        dst[v] = src[v];
    }
}

int32_t run_moe_dispatch(const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out,
                         const void* attrs, size_t attrs_len,
                         void* ws, size_t ws_bytes,
                         cudaStream_t stream) {
    if (n_in != 2 || n_out != 3 || attrs == nullptr || attrs_len != sizeof(MoeDispatchAttrs)) {
        return OI_ERR_INVALID_ARG;
    }
    MoeDispatchAttrs a{};
    std::memcpy(&a, attrs, sizeof(a));

    const oi_tensor_t &x = in[0], &ids = in[1];
    const oi_tensor_t &x_sorted = out[0], &inv = out[1], &offsets = out[2];
    if (x.dtype != OI_DTYPE_BF16 || ids.dtype != OI_DTYPE_I32 ||
        x_sorted.dtype != OI_DTYPE_BF16 || inv.dtype != OI_DTYPE_I32 ||
        offsets.dtype != OI_DTYPE_I32) {
        return OI_ERR_INVALID_ARG;
    }
    if (x.ndim != 2 || ids.ndim != 2 || x_sorted.ndim != 2 ||
        inv.ndim != 2 || offsets.ndim != 1) {
        return OI_ERR_INVALID_ARG;
    }

    const int32_t E = a.num_experts;
    const int64_t T = x.shape[0];
    const int64_t H = x.shape[1];
    const int64_t K = ids.shape[1];
    if (E < 1 || T < 0 || H <= 0 || (H % 8) != 0 || K <= 0) {
        return OI_ERR_INVALID_ARG;
    }
    if (T > 0 && K > INT32_MAX / T) {
        return OI_ERR_INVALID_ARG;
    }
    const int64_t N = T * K;
    if (ids.shape[0] != T || x_sorted.shape[0] != N || x_sorted.shape[1] != H ||
        inv.shape[0] != T || inv.shape[1] != K ||
        offsets.shape[0] != static_cast<int64_t>(E) + 1) {
        return OI_ERR_INVALID_ARG;
    }
    if (!is_contiguous(x) || !is_contiguous(ids) || !is_contiguous(x_sorted) ||
        !is_contiguous(inv) || !is_contiguous(offsets)) {
        return OI_ERR_INVALID_ARG;
    }

    if (N == 0) {
        const cudaError_t err = cudaMemsetAsync(
            offsets.data, 0, (static_cast<size_t>(E) + 1) * sizeof(int32_t), stream);
        return err == cudaSuccess ? OI_OK : OI_ERR_CUDA;
    }

    if (!aligned16(x.data) || !aligned16(x_sorted.data)) {
        return OI_ERR_INVALID_ARG;
    }
    const size_t needed = workspace_bytes_for(N, E);
    if (ws == nullptr || ws_bytes < needed) {
        return OI_ERR_INVALID_ARG;
    }

    auto* hist = static_cast<int32_t*>(ws);
    auto* sorted_to_token = reinterpret_cast<int32_t*>(
        static_cast<char*>(ws) + align_up(hist_bytes(N, E), 256));
    const auto* ids_ptr = static_cast<const int32_t*>(ids.data);
    auto* inv_ptr = static_cast<int32_t*>(inv.data);
    auto* offsets_ptr = static_cast<int32_t*>(offsets.data);

    const auto num_chunks = static_cast<int32_t>((N + kChunk - 1) / kChunk);
    if (E <= kSmemMaxExperts) {
        const size_t smem = static_cast<size_t>(E) * sizeof(int32_t);
        hist_chunks_smem_kernel<<<static_cast<unsigned>(num_chunks), kChunk, smem, stream>>>(
            ids_ptr, hist, N, E);
    } else {
        if (cudaMemsetAsync(hist, 0, hist_bytes(N, E), stream) != cudaSuccess) {
            return OI_ERR_CUDA;
        }
        hist_chunks_global_kernel<<<static_cast<unsigned>(num_chunks), kChunk, 0, stream>>>(
            ids_ptr, hist, N, E);
    }
    if (int32_t err = launch_status()) return err;

    const unsigned expert_blocks = static_cast<unsigned>((E + 255) / 256);
    scan_chunks_kernel<<<expert_blocks, 256, 0, stream>>>(hist, offsets_ptr, num_chunks, E);
    if (int32_t err = launch_status()) return err;

    scan_offsets_kernel<<<1, 256, 0, stream>>>(offsets_ptr, E);
    if (int32_t err = launch_status()) return err;

    scatter_indices_kernel<<<static_cast<unsigned>(num_chunks), kChunk, 0, stream>>>(
        ids_ptr, hist, offsets_ptr, inv_ptr, sorted_to_token, N, K, E);
    if (int32_t err = launch_status()) return err;

    const int64_t vec_h = H / 8;
    const unsigned gather_threads = (vec_h <= 32) ? 32u : 256u;
    gather_rows_kernel<<<static_cast<unsigned>(N), gather_threads, 0, stream>>>(
        static_cast<const uint4*>(x.data), sorted_to_token,
        static_cast<uint4*>(x_sorted.data), N, vec_h);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n_inputs,
                              const void* attrs, size_t attrs_len) {
    if (max_inputs == nullptr || n_inputs != 2 || attrs == nullptr ||
        attrs_len != sizeof(oi::MoeDispatchAttrs)) {
        return 0;
    }
    oi::MoeDispatchAttrs a{};
    std::memcpy(&a, attrs, sizeof(a));
    if (a.num_experts < 1 || max_inputs[1].ndim != 2) return 0;
    const int64_t max_T = max_inputs[1].shape[0];
    const int64_t K = max_inputs[1].shape[1];
    if (max_T <= 0 || K <= 0 || K > INT32_MAX / max_T) return 0;
    return oi::workspace_bytes_for(max_T * K, a.num_experts);
}

OI_EXPORT int32_t oi_run(const oi_context_t*,
                         const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out,
                         const void* attrs, size_t attrs_len,
                         void* ws, size_t ws_bytes,
                         void* stream) {
    return oi::run_moe_dispatch(in, n_in, out, n_out, attrs, attrs_len, ws, ws_bytes,
                                static_cast<cudaStream_t>(stream));
}
