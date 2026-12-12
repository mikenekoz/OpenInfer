// In-graph sampler (f32 logits): greedy, top-k, top-p, min-p, temperature, and raw logprobs.
//
// Inputs (enum In):
//   0 logits         [B, V] f32   contiguous row-major logits
//   1 temperature    [B]    f32   <= 0 (or top_k == 1) selects greedy
//   2 top_p          [B]    f32   nucleus threshold in (0, 1); >= 1 disables
//   3 top_k          [B]    i32   <= 0 or >= V disables; 1 selects greedy
//   4 min_p          [B]    f32   relative to max weight; <= 0 disables
//   5 seed           [B]    i64   bit pattern of u64 Philox4x32-10 key (lo32, hi32)
//   6 seq_lens       [B]    i32   u32 Philox counter word c0 (c1=c2=c3=0)
//   7 sample_indices [B]    i32   < 0 marks inactive row
//   8 top_logprobs   [B]    i32   -1: none; 0: chosen only; k > 0: also top k raw logprobs (k <= N)
//
// Outputs (enum Out):
//   0 next_ids       [B]    i32   chosen token id (-1 if row has no finite/+inf logit; 0 if inactive)
//   1 logprobs       [B]    f32   raw T=1 log-softmax of chosen token (0 if inactive/invalid/disabled)
//   2 top_ids        [B, N] i32   top k raw logit ids (ties: ascending id), padded with -1
//   3 top_values     [B, N] f32   corresponding raw logprobs, padded with 0
//
// Attrs: struct SampleAttrs { int32_t top_n; } (must match N = out[2].shape[1] = out[3].shape[1]).
//
// Q.40 conversion (must match CPU reference):
//   w_i in [0, 1] is computed in IEEE-754 double, then converted via exact power-of-two scaling
//   and truncation toward zero: q_i = static_cast<uint64_t>(w_i * 2^40) for w_i in (0, 1),
//   0 for !(w_i > 0), and (1ULL << 40) for w_i >= 1.
//
// Execution model: one block per row (grid = B, blockDim = 512), zero workspace, <= 48 KiB static
// shared memory (union across phases) so results are strictly batch-invariant and Graph-safe.

#include "common.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace oi {
namespace {

// Input tensor slot indices matching the Python oi.register_op declaration.
enum In : int32_t {
    IN_LOGITS = 0,         // [B, V] f32
    IN_TEMPERATURE = 1,    // [B] f32
    IN_TOP_P = 2,          // [B] f32
    IN_TOP_K = 3,          // [B] i32
    IN_MIN_P = 4,          // [B] f32
    IN_SEED = 5,           // [B] i64 (u64 bit pattern)
    IN_SEQ_LENS = 6,       // [B] i32
    IN_SAMPLE_INDICES = 7, // [B] i32 (< 0 = inactive)
    IN_TOP_LOGPROBS = 8,   // [B] i32
    IN_COUNT = 9
};

// Output tensor slot indices matching the Python oi.register_op declaration.
enum Out : int32_t {
    OUT_NEXT_IDS = 0,   // [B] i32
    OUT_LOGPROBS = 1,   // [B] f32
    OUT_TOP_IDS = 2,    // [B, N] i32
    OUT_TOP_VALUES = 3, // [B, N] f32
    OUT_COUNT = 4
};

// Kernel attribute payload layout (natural C alignment, no header).
struct SampleAttrs {
    int32_t top_n; // number of columns N in top_ids and top_values (>= 0)
};

constexpr int32_t kThreads = 512;
constexpr int32_t kWarps = kThreads >> 5;
constexpr int32_t kSmemCap = 2048;

constexpr uint32_t kKeyNegInf = 0x007FFFFFu;
constexpr uint32_t kKeyPosInf = 0xFF800000u;

constexpr double kQ40Scale = 1099511627776.0; // 2^40, exact in IEEE-754 double
constexpr uint64_t kQ40One = 1ULL << 40;

// Summary of Pass 1 top-11-bit histogram scan broadcast from thread 0 to the block.
struct HistScanResult {
    uint32_t bin_k;         // boundary top-11-bit bin for eff_top_k
    uint32_t above_k;       // count of tokens strictly above bin_k
    uint32_t count_k;       // count of tokens inside bin_k
    uint32_t bin_lp;        // boundary top-11-bit bin for k_lp
    uint32_t above_lp;      // count of tokens strictly above bin_lp
    uint32_t count_lp;      // count of tokens inside bin_lp
    uint32_t total_ge_lp;   // total count of tokens with bin >= bin_lp
    uint32_t bin_need;      // boundary top-11-bit bin for max(eff_top_k, k_lp)
    uint32_t total_ge_need; // total count of tokens with bin >= bin_need
};

// Per-block static shared memory (~33 KiB <= 48 KiB) reusing the 32 KiB workspace across phases.
struct alignas(16) SharedMem {
    uint64_t red_u64[kWarps]; // warp scratch for u64 reductions and inclusive scans
    double   red_f64[kWarps]; // warp scratch for fixed-order f64 block sum
    uint32_t red_u32[kWarps]; // warp scratch for u32 block sum
    HistScanResult hscan;     // Pass 1 histogram scan results
    uint32_t gather_count;    // shared atomic cursor for candidate gathering
    int32_t  shared_i32;      // scalar i32 broadcast slot
    uint32_t shared_u32_a;    // scalar u32 broadcast slot A
    uint32_t shared_u32_b;    // scalar u32 broadcast slot B
    uint32_t shared_u32_c;    // scalar u32 broadcast slot C
    uint64_t shared_u64;      // scalar u64 broadcast slot

    union {
        struct {
            uint64_t packed[kSmemCap]; // packed (key desc, ~id) or (id asc, orig_idx)
            union {
                double   w[kSmemCap]; // double weights in [0, 1]
                uint64_t q[kSmemCap]; // Q.40 fixed-point weights
            };
        } fast;
        struct {
            uint32_t           hist[kSmemCap]; // 2048-bin radix count histogram
            unsigned long long mass[kSmemCap]; // 2048-bin Q.40 mass or tile sum histogram
        } radix;
    } buf;
};

static_assert(sizeof(SharedMem) <= 48 * 1024, "SharedMem must stay within 48 KiB");

struct Philox4 {
    uint32_t v[4];
};

__device__ __forceinline__ float neg_inf_f() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float sanitize_logit(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return neg_inf_f();
    if (u == 0x80000000u) return 0.0f;
    return x;
}

__device__ __forceinline__ uint32_t float_to_key(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float key_to_float(uint32_t k) {
    uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(k ^ mask);
}

__device__ __forceinline__ uint64_t pack_desc(uint32_t key, int32_t id) {
    return (static_cast<uint64_t>(key) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(id) ^ 0xFFFFFFFFu);
}

__device__ __forceinline__ uint32_t unpack_key(uint64_t packed) {
    return static_cast<uint32_t>(packed >> 32);
}

__device__ __forceinline__ int32_t unpack_id(uint64_t packed) {
    return static_cast<int32_t>(static_cast<uint32_t>(packed) ^ 0xFFFFFFFFu);
}

__device__ __forceinline__ double compute_weight(
    float val, float max_val, uint32_t max_key, double temp) {
    uint32_t key = float_to_key(val);
    if (max_key == kKeyPosInf) {
        return (key == kKeyPosInf) ? 1.0 : 0.0;
    }
    if (key == kKeyNegInf) return 0.0;
    if (key == max_key) return 1.0;
    double diff = static_cast<double>(val) - static_cast<double>(max_val);
    double w = ::exp(diff / temp);
    if (!(w > 0.0)) return 0.0;
    if (w > 1.0) return 1.0;
    return w;
}

__device__ __forceinline__ uint64_t w_to_q40(double w) {
    if (!(w > 0.0)) return 0ULL;
    if (w >= 1.0) return kQ40One;
    return static_cast<uint64_t>(w * kQ40Scale);
}

__device__ __forceinline__ float compute_raw_lp(
    float val, float max_val, double log_denom, uint32_t total_inf_count) {
    uint32_t key = float_to_key(val);
    if (total_inf_count > 0u) {
        if (key == kKeyPosInf) {
            return (total_inf_count == 1u)
                       ? 0.0f
                       : static_cast<float>(-::log(static_cast<double>(total_inf_count)));
        }
        return neg_inf_f();
    }
    if (key == kKeyNegInf) return neg_inf_f();
    double lp = (static_cast<double>(val) - static_cast<double>(max_val)) - log_denom;
    if (lp > 0.0) lp = 0.0;
    return static_cast<float>(lp);
}

__device__ __forceinline__ Philox4 philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

#pragma unroll
    for (int round = 0; round < 10; ++round) {
        uint32_t hi0 = __umulhi(kM0, c0);
        uint32_t lo0 = kM0 * c0;
        uint32_t hi1 = __umulhi(kM1, c2);
        uint32_t lo1 = kM1 * c2;

        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;

        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;

        k0 += kW0;
        k1 += kW1;
    }
    return Philox4{{c0, c1, c2, c3}};
}

__device__ __forceinline__ uint64_t philox_u64(uint64_t seed_bits, uint32_t seq_len) {
    uint32_t k0 = static_cast<uint32_t>(seed_bits);
    uint32_t k1 = static_cast<uint32_t>(seed_bits >> 32);
    Philox4 r = philox4x32_10(seq_len, 0u, 0u, 0u, k0, k1);
    return (static_cast<uint64_t>(r.v[1]) << 32) | static_cast<uint64_t>(r.v[0]);
}

__device__ __forceinline__ void online_lse_update(
    float v, bool& has_finite, float& local_max, double& local_sum, uint32_t& local_inf_count) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x7F800000u) {
        local_inf_count += 1u;
        return;
    }
    if (u == 0xFF800000u) return;
    if (!has_finite) {
        has_finite = true;
        local_max = v;
        local_sum = 1.0;
    } else if (v > local_max) {
        local_sum = local_sum * ::exp(static_cast<double>(local_max) - static_cast<double>(v)) + 1.0;
        local_max = v;
    } else {
        local_sum += ::exp(static_cast<double>(v) - static_cast<double>(local_max));
    }
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t other = static_cast<uint64_t>(
            __shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(v), offset));
        if (other > v) v = other;
    }
    return v;
}

__device__ __forceinline__ uint64_t block_max_u64(uint64_t v, uint64_t* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    v = warp_max_u64(v);
    if (lane == 0) smem_warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint64_t wv = (lane < kWarps) ? smem_warps[lane] : 0ULL;
        wv = warp_max_u64(wv);
        if (lane == 0) smem_warps[0] = wv;
    }
    __syncthreads();
    uint64_t res = smem_warps[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t block_sum_u32(uint32_t v, uint32_t* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    v = warp_sum_u32(v);
    if (lane == 0) smem_warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t wv = (lane < kWarps) ? smem_warps[lane] : 0u;
        wv = warp_sum_u32(wv);
        if (lane == 0) smem_warps[0] = wv;
    }
    __syncthreads();
    uint32_t res = smem_warps[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint64_t warp_sum_u64(uint64_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += static_cast<uint64_t>(
            __shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(v), offset));
    }
    return v;
}

__device__ __forceinline__ uint64_t block_sum_u64(uint64_t v, uint64_t* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    v = warp_sum_u64(v);
    if (lane == 0) smem_warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint64_t wv = (lane < kWarps) ? smem_warps[lane] : 0ULL;
        wv = warp_sum_u64(wv);
        if (lane == 0) smem_warps[0] = wv;
    }
    __syncthreads();
    uint64_t res = smem_warps[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double block_sum_f64(double v, double* smem_warps) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    v = warp_sum_f64(v);
    if (lane == 0) smem_warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double wv = (lane < kWarps) ? smem_warps[lane] : 0.0;
        wv = warp_sum_f64(wv);
        if (lane == 0) smem_warps[0] = wv;
    }
    __syncthreads();
    double res = smem_warps[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint64_t warp_inclusive_scan_u64(uint64_t v) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        unsigned long long up =
            __shfl_up_sync(0xffffffffu, static_cast<unsigned long long>(v), offset);
        if (lane >= offset) v += static_cast<uint64_t>(up);
    }
    return v;
}

__device__ __forceinline__ uint64_t block_inclusive_scan_u64(
    uint64_t v, uint64_t* smem_warps, uint64_t* out_total) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    v = warp_inclusive_scan_u64(v);
    if (lane == 31) smem_warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint64_t wv = (lane < kWarps) ? smem_warps[lane] : 0ULL;
        wv = warp_inclusive_scan_u64(wv);
        if (lane < kWarps) smem_warps[lane] = wv;
    }
    __syncthreads();
    uint64_t total = smem_warps[kWarps - 1];
    uint64_t prefix = (warp > 0) ? (v + smem_warps[warp - 1]) : v;
    __syncthreads();
    if (out_total) *out_total = total;
    return prefix;
}

__device__ __forceinline__ void compute_tile_layout(
    int32_t V, int32_t& tile_size, int32_t& num_tiles) {
    int64_t ts = 4096;
    int64_t nt = (static_cast<int64_t>(V) + ts - 1) / ts;
    if (nt > kSmemCap) {
        ts = (static_cast<int64_t>(V) + kSmemCap - 1) / kSmemCap;
        ts = (ts + 3) & ~3LL;
        nt = (static_cast<int64_t>(V) + ts - 1) / ts;
    }
    tile_size = static_cast<int32_t>(ts);
    num_tiles = static_cast<int32_t>(nt);
}

__device__ __forceinline__ bool is_below_upper(
    uint32_t key, int32_t id, bool has_upper, uint32_t upper_key, int32_t upper_id_thresh) {
    return !has_upper || (key < upper_key) || (key == upper_key && id > upper_id_thresh);
}

__device__ __forceinline__ bool is_above_or_eq_cut(
    uint32_t key, int32_t id, uint32_t cut_key, int32_t cut_id_thresh) {
    return (key > cut_key) || (key == cut_key && id <= cut_id_thresh);
}

__device__ __forceinline__ uint32_t match_target_key(
    float raw_val, int32_t id, uint32_t target_key,
    bool has_upper, uint32_t upper_key, int32_t upper_id_thresh) {
    uint32_t key = float_to_key(sanitize_logit(raw_val));
    if (key == target_key && is_below_upper(key, id, has_upper, upper_key, upper_id_thresh)) {
        return 1u;
    }
    return 0u;
}

__device__ __forceinline__ uint64_t eval_survivor_q(
    float raw_val, int32_t id, float max_val, uint32_t max_key, double temp,
    uint32_t cut_key, int32_t cut_id_thresh, bool use_min_p, double eff_min_p) {
    float val = sanitize_logit(raw_val);
    uint32_t key = float_to_key(val);
    if (!is_above_or_eq_cut(key, id, cut_key, cut_id_thresh)) return 0ULL;
    double w = compute_weight(val, max_val, max_key, temp);
    if (use_min_p && w < eff_min_p) return 0ULL;
    return w_to_q40(w);
}

__device__ __forceinline__ void fill_top_padding(
    int32_t* t_ids, float* t_vals, int32_t start, int32_t top_n) {
    for (int32_t j = start + static_cast<int32_t>(threadIdx.x); j < top_n; j += kThreads) {
        t_ids[j] = -1;
        t_vals[j] = 0.0f;
    }
}

// Block-wide bitonic sort in shared memory for n <= 2048 elements (padded to next power of 2).
template <bool Descending>
__device__ void bitonic_sort_u64(uint64_t* arr, int32_t n) {
    if (n <= 1) return;
    int32_t p = 1;
    while (p < n) p <<= 1;
    const uint64_t pad = Descending ? 0ULL : 0xFFFFFFFFFFFFFFFFULL;
    for (int32_t i = n + static_cast<int32_t>(threadIdx.x); i < p; i += kThreads) {
        arr[i] = pad;
    }
    __syncthreads();

    const int32_t half_p = p >> 1;
    for (int32_t k = 2; k <= p; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t pair = static_cast<int32_t>(threadIdx.x); pair < half_p; pair += kThreads) {
                int32_t idx = ((pair & ~(j - 1)) << 1) | (pair & (j - 1));
                int32_t partner = idx | j;
                uint64_t a = arr[idx];
                uint64_t b = arr[partner];
                bool dir_asc = ((idx & k) == 0);
                bool want_asc = Descending ? !dir_asc : dir_asc;
                if ((a > b) == want_asc) {
                    arr[idx] = b;
                    arr[partner] = a;
                }
            }
            __syncthreads();
        }
    }
}

// Finds the `take`-th smallest token id (1-based) among tokens matching `target_key`
// (and optional exclusive upper bound) by scanning tiles in ascending order with early exit.
__noinline__ __device__ int32_t find_id_threshold(
    const float* __restrict__ row, int32_t V, bool aligned16,
    uint32_t target_key, uint32_t take,
    bool has_upper, uint32_t upper_key, int32_t upper_id_thresh,
    SharedMem& smem) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t tile_size = 0;
    int32_t num_tiles = 0;
    compute_tile_layout(V, tile_size, num_tiles);

    uint32_t running_tiles = 0u;
    int32_t win_tile = num_tiles - 1;
    uint32_t rem = take;

    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t t_start = static_cast<int32_t>(static_cast<int64_t>(t) * tile_size);
        int32_t t_end = (static_cast<int64_t>(t_start) + tile_size < V) ? (t_start + tile_size) : V;
        uint32_t thread_cnt = 0u;
        for (int64_t base = static_cast<int64_t>(t_start) + static_cast<int64_t>(tid) * 4;
             base < t_end;
             base += static_cast<int64_t>(kThreads) * 4) {
            int32_t id = static_cast<int32_t>(base);
            if (aligned16 && base + 3 < t_end) {
                float4 f4 = *reinterpret_cast<const float4*>(row + id);
                thread_cnt += match_target_key(f4.x, id,     target_key, has_upper, upper_key, upper_id_thresh);
                thread_cnt += match_target_key(f4.y, id + 1, target_key, has_upper, upper_key, upper_id_thresh);
                thread_cnt += match_target_key(f4.z, id + 2, target_key, has_upper, upper_key, upper_id_thresh);
                thread_cnt += match_target_key(f4.w, id + 3, target_key, has_upper, upper_key, upper_id_thresh);
            } else {
                for (int32_t k = 0; k < 4; ++k) {
                    if (base + k < t_end) {
                        thread_cnt += match_target_key(
                            row[id + k], id + k, target_key, has_upper, upper_key, upper_id_thresh);
                    }
                }
            }
        }
        uint32_t tile_cnt = block_sum_u32(thread_cnt, smem.red_u32);
        if (running_tiles + tile_cnt >= take) {
            win_tile = t;
            rem = take - running_tiles;
            break;
        }
        running_tiles += tile_cnt;
    }

    const int32_t t_start = static_cast<int32_t>(static_cast<int64_t>(win_tile) * tile_size);
    const int32_t t_end = (static_cast<int64_t>(t_start) + tile_size < V) ? (t_start + tile_size) : V;

    uint32_t running = 0u;
    int32_t found_id = V - 1;
    for (int32_t base = t_start; base < t_end; base += kThreads) {
        int32_t id = base + tid;
        uint64_t match = 0ULL;
        if (id < t_end) {
            match = static_cast<uint64_t>(
                match_target_key(row[id], id, target_key, has_upper, upper_key, upper_id_thresh));
        }
        uint64_t chunk_total = 0ULL;
        uint64_t pref = block_inclusive_scan_u64(match, smem.red_u64, &chunk_total);
        if (running + chunk_total >= rem) {
            if (match == 1ULL && running + pref == rem) {
                smem.shared_i32 = id;
            }
            __syncthreads();
            found_id = smem.shared_i32;
            __syncthreads();
            break;
        }
        running += static_cast<uint32_t>(chunk_total);
    }
    return found_id;
}

// Exact 3-pass (11+11+10 bit) count radix select returning the cutoff (key, id_thresh)
// that keeps exactly K largest tokens (descending key, ascending id) below the optional upper bound.
__noinline__ __device__ void count_radix_select(
    const float* __restrict__ row, int32_t V, bool aligned16,
    uint32_t K,
    bool skip_pass1, uint32_t p1_bin, uint32_t p1_above, uint32_t p1_count,
    bool has_upper, uint32_t upper_key, int32_t upper_id_thresh,
    SharedMem& smem,
    uint32_t* out_key, int32_t* out_id_thresh) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    uint32_t bin1 = p1_bin;
    uint32_t rem1 = skip_pass1 ? (K - p1_above) : K;
    uint32_t count1 = p1_count;

    if (!skip_pass1) {
        for (int32_t i = tid; i < kSmemCap; i += kThreads) smem.buf.radix.hist[i] = 0u;
        __syncthreads();
        for (int64_t base = static_cast<int64_t>(tid) * 4;
             base < V;
             base += static_cast<int64_t>(kThreads) * 4) {
            int32_t id = static_cast<int32_t>(base);
            if (aligned16 && base + 3 < V) {
                float4 f4 = *reinterpret_cast<const float4*>(row + id);
                float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    uint32_t key = float_to_key(sanitize_logit(vals[k]));
                    if (is_below_upper(key, id + k, has_upper, upper_key, upper_id_thresh)) {
                        atomicAdd(&smem.buf.radix.hist[key >> 21], 1u);
                    }
                }
            } else {
                for (int32_t k = 0; k < 4; ++k) {
                    if (base + k < V) {
                        uint32_t key = float_to_key(sanitize_logit(row[id + k]));
                        if (is_below_upper(key, id + k, has_upper, upper_key, upper_id_thresh)) {
                            atomicAdd(&smem.buf.radix.hist[key >> 21], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t above = 0u;
            uint32_t fb = 0u, fr = 1u, fc = 1u;
            for (int32_t b = 2047; b >= 0; --b) {
                uint32_t c = smem.buf.radix.hist[b];
                if (above + c >= K) {
                    fb = static_cast<uint32_t>(b);
                    fr = K - above;
                    fc = c;
                    break;
                }
                above += c;
            }
            smem.shared_u32_a = fb;
            smem.shared_u32_b = fr;
            smem.shared_u32_c = fc;
        }
        __syncthreads();
        bin1 = smem.shared_u32_a;
        rem1 = smem.shared_u32_b;
        count1 = smem.shared_u32_c;
        __syncthreads();
    }

    const uint32_t prefix1 = bin1 << 21;
    if (rem1 == count1) {
        *out_key = prefix1;
        *out_id_thresh = V - 1;
        return;
    }

    for (int32_t i = tid; i < kSmemCap; i += kThreads) smem.buf.radix.hist[i] = 0u;
    __syncthreads();
    for (int64_t base = static_cast<int64_t>(tid) * 4;
         base < V;
         base += static_cast<int64_t>(kThreads) * 4) {
        int32_t id = static_cast<int32_t>(base);
        if (aligned16 && base + 3 < V) {
            float4 f4 = *reinterpret_cast<const float4*>(row + id);
            float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                uint32_t key = float_to_key(sanitize_logit(vals[k]));
                if ((key & 0xFFE00000u) == prefix1 &&
                    is_below_upper(key, id + k, has_upper, upper_key, upper_id_thresh)) {
                    atomicAdd(&smem.buf.radix.hist[(key >> 10) & 0x7FFu], 1u);
                }
            }
        } else {
            for (int32_t k = 0; k < 4; ++k) {
                if (base + k < V) {
                    uint32_t key = float_to_key(sanitize_logit(row[id + k]));
                    if ((key & 0xFFE00000u) == prefix1 &&
                        is_below_upper(key, id + k, has_upper, upper_key, upper_id_thresh)) {
                        atomicAdd(&smem.buf.radix.hist[(key >> 10) & 0x7FFu], 1u);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t above = 0u;
        uint32_t fb = 0u, fr = 1u, fc = 1u;
        for (int32_t b = 2047; b >= 0; --b) {
            uint32_t c = smem.buf.radix.hist[b];
            if (above + c >= rem1) {
                fb = static_cast<uint32_t>(b);
                fr = rem1 - above;
                fc = c;
                break;
            }
            above += c;
        }
        smem.shared_u32_a = fb;
        smem.shared_u32_b = fr;
        smem.shared_u32_c = fc;
    }
    __syncthreads();
    const uint32_t bin2 = smem.shared_u32_a;
    const uint32_t rem2 = smem.shared_u32_b;
    const uint32_t count2 = smem.shared_u32_c;
    __syncthreads();

    const uint32_t prefix2 = prefix1 | (bin2 << 10);
    if (rem2 == count2) {
        *out_key = prefix2;
        *out_id_thresh = V - 1;
        return;
    }

    for (int32_t i = tid; i < 1024; i += kThreads) smem.buf.radix.hist[i] = 0u;
    __syncthreads();
    for (int64_t base = static_cast<int64_t>(tid) * 4;
         base < V;
         base += static_cast<int64_t>(kThreads) * 4) {
        int32_t id = static_cast<int32_t>(base);
        if (aligned16 && base + 3 < V) {
            float4 f4 = *reinterpret_cast<const float4*>(row + id);
            float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                uint32_t key = float_to_key(sanitize_logit(vals[k]));
                if ((key & 0xFFFFFC00u) == prefix2 &&
                    is_below_upper(key, id + k, has_upper, upper_key, upper_id_thresh)) {
                    atomicAdd(&smem.buf.radix.hist[key & 0x3FFu], 1u);
                }
            }
        } else {
            for (int32_t k = 0; k < 4; ++k) {
                if (base + k < V) {
                    uint32_t key = float_to_key(sanitize_logit(row[id + k]));
                    if ((key & 0xFFFFFC00u) == prefix2 &&
                        is_below_upper(key, id + k, has_upper, upper_key, upper_id_thresh)) {
                        atomicAdd(&smem.buf.radix.hist[key & 0x3FFu], 1u);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t above = 0u;
        uint32_t fb = 0u, fr = 1u, fc = 1u;
        for (int32_t b = 1023; b >= 0; --b) {
            uint32_t c = smem.buf.radix.hist[b];
            if (above + c >= rem2) {
                fb = static_cast<uint32_t>(b);
                fr = rem2 - above;
                fc = c;
                break;
            }
            above += c;
        }
        smem.shared_u32_a = fb;
        smem.shared_u32_b = fr;
        smem.shared_u32_c = fc;
    }
    __syncthreads();
    const uint32_t bin3 = smem.shared_u32_a;
    const uint32_t rem3 = smem.shared_u32_b;
    const uint32_t count3 = smem.shared_u32_c;
    __syncthreads();

    const uint32_t cutoff_key = prefix2 | bin3;
    *out_key = cutoff_key;
    if (rem3 == count3) {
        *out_id_thresh = V - 1;
    } else {
        *out_id_thresh = find_id_threshold(
            row, V, aligned16, cutoff_key, rem3, has_upper, upper_key, upper_id_thresh, smem);
    }
}

// Exact 3-pass (11+11+10 bit) Q.40 mass radix select over tokens passing (k_key, k_id_thresh)
// to locate the exact top-p cutoff (key, id_thresh) using order-independent integer sums.
__noinline__ __device__ void mass_radix_select(
    const float* __restrict__ row, int32_t V, bool aligned16,
    float max_val, uint32_t max_key, int32_t argmax_id,
    double temp, float top_p_f,
    uint32_t k_key, int32_t k_id_thresh,
    SharedMem& smem,
    uint32_t* out_key, int32_t* out_id_thresh) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    for (int32_t i = tid; i < kSmemCap; i += kThreads) smem.buf.radix.mass[i] = 0ULL;
    __syncthreads();
    for (int64_t base = static_cast<int64_t>(tid) * 4;
         base < V;
         base += static_cast<int64_t>(kThreads) * 4) {
        int32_t id = static_cast<int32_t>(base);
        if (aligned16 && base + 3 < V) {
            float4 f4 = *reinterpret_cast<const float4*>(row + id);
            float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                float val = sanitize_logit(vals[k]);
                uint32_t key = float_to_key(val);
                if (is_above_or_eq_cut(key, id + k, k_key, k_id_thresh)) {
                    uint64_t q = w_to_q40(compute_weight(val, max_val, max_key, temp));
                    if (q > 0ULL) {
                        atomicAdd(&smem.buf.radix.mass[key >> 21],
                                  static_cast<unsigned long long>(q));
                    }
                }
            }
        } else {
            for (int32_t k = 0; k < 4; ++k) {
                if (base + k < V) {
                    float val = sanitize_logit(row[id + k]);
                    uint32_t key = float_to_key(val);
                    if (is_above_or_eq_cut(key, id + k, k_key, k_id_thresh)) {
                        uint64_t q = w_to_q40(compute_weight(val, max_val, max_key, temp));
                        if (q > 0ULL) {
                            atomicAdd(&smem.buf.radix.mass[key >> 21],
                                      static_cast<unsigned long long>(q));
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t total_q = 0ULL;
        for (int32_t b = 0; b < kSmemCap; ++b) total_q += static_cast<uint64_t>(smem.buf.radix.mass[b]);
        if (total_q == 0ULL) {
            smem.shared_i32 = -1;
        } else {
            double prod = static_cast<double>(top_p_f) * static_cast<double>(total_q);
            uint64_t thresh_q;
            if (prod >= static_cast<double>(total_q)) {
                thresh_q = total_q;
            } else {
                thresh_q = static_cast<uint64_t>(::ceil(prod));
                if (thresh_q == 0ULL) thresh_q = 1ULL;
                if (thresh_q > total_q) thresh_q = total_q;
            }
            uint64_t above_q = 0ULL;
            uint32_t fb = 0u;
            uint64_t rem_q = 1ULL;
            for (int32_t b = 2047; b >= 0; --b) {
                uint64_t m = static_cast<uint64_t>(smem.buf.radix.mass[b]);
                if (above_q + m >= thresh_q) {
                    fb = static_cast<uint32_t>(b);
                    rem_q = thresh_q - above_q;
                    break;
                }
                above_q += m;
            }
            smem.shared_i32 = 0;
            smem.shared_u32_a = fb;
            smem.shared_u64 = rem_q;
        }
    }
    __syncthreads();
    if (smem.shared_i32 < 0) {
        __syncthreads();
        *out_key = max_key;
        *out_id_thresh = argmax_id;
        return;
    }
    const uint32_t prefix1 = smem.shared_u32_a << 21;
    const uint64_t rem_q1 = smem.shared_u64;
    __syncthreads();

    for (int32_t i = tid; i < kSmemCap; i += kThreads) smem.buf.radix.mass[i] = 0ULL;
    __syncthreads();
    for (int64_t base = static_cast<int64_t>(tid) * 4;
         base < V;
         base += static_cast<int64_t>(kThreads) * 4) {
        int32_t id = static_cast<int32_t>(base);
        if (aligned16 && base + 3 < V) {
            float4 f4 = *reinterpret_cast<const float4*>(row + id);
            float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                float val = sanitize_logit(vals[k]);
                uint32_t key = float_to_key(val);
                if ((key & 0xFFE00000u) == prefix1 &&
                    is_above_or_eq_cut(key, id + k, k_key, k_id_thresh)) {
                    uint64_t q = w_to_q40(compute_weight(val, max_val, max_key, temp));
                    if (q > 0ULL) {
                        atomicAdd(&smem.buf.radix.mass[(key >> 10) & 0x7FFu],
                                  static_cast<unsigned long long>(q));
                    }
                }
            }
        } else {
            for (int32_t k = 0; k < 4; ++k) {
                if (base + k < V) {
                    float val = sanitize_logit(row[id + k]);
                    uint32_t key = float_to_key(val);
                    if ((key & 0xFFE00000u) == prefix1 &&
                        is_above_or_eq_cut(key, id + k, k_key, k_id_thresh)) {
                        uint64_t q = w_to_q40(compute_weight(val, max_val, max_key, temp));
                        if (q > 0ULL) {
                            atomicAdd(&smem.buf.radix.mass[(key >> 10) & 0x7FFu],
                                      static_cast<unsigned long long>(q));
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint64_t above_q = 0ULL;
        uint32_t fb = 0u;
        uint64_t rem_q = 1ULL;
        for (int32_t b = 2047; b >= 0; --b) {
            uint64_t m = static_cast<uint64_t>(smem.buf.radix.mass[b]);
            if (above_q + m >= rem_q1) {
                fb = static_cast<uint32_t>(b);
                rem_q = rem_q1 - above_q;
                break;
            }
            above_q += m;
        }
        smem.shared_u32_a = fb;
        smem.shared_u64 = rem_q;
    }
    __syncthreads();
    const uint32_t prefix2 = prefix1 | (smem.shared_u32_a << 10);
    const uint64_t rem_q2 = smem.shared_u64;
    __syncthreads();

    for (int32_t i = tid; i < 1024; i += kThreads) {
        smem.buf.radix.mass[i] = 0ULL;
        smem.buf.radix.hist[i] = 0u;
    }
    __syncthreads();
    for (int64_t base = static_cast<int64_t>(tid) * 4;
         base < V;
         base += static_cast<int64_t>(kThreads) * 4) {
        int32_t id = static_cast<int32_t>(base);
        if (aligned16 && base + 3 < V) {
            float4 f4 = *reinterpret_cast<const float4*>(row + id);
            float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                float val = sanitize_logit(vals[k]);
                uint32_t key = float_to_key(val);
                if ((key & 0xFFFFFC00u) == prefix2 &&
                    is_above_or_eq_cut(key, id + k, k_key, k_id_thresh)) {
                    uint32_t bin = key & 0x3FFu;
                    uint64_t q = w_to_q40(compute_weight(val, max_val, max_key, temp));
                    if (q > 0ULL) {
                        atomicAdd(&smem.buf.radix.mass[bin],
                                  static_cast<unsigned long long>(q));
                    }
                    atomicAdd(&smem.buf.radix.hist[bin], 1u);
                }
            }
        } else {
            for (int32_t k = 0; k < 4; ++k) {
                if (base + k < V) {
                    float val = sanitize_logit(row[id + k]);
                    uint32_t key = float_to_key(val);
                    if ((key & 0xFFFFFC00u) == prefix2 &&
                        is_above_or_eq_cut(key, id + k, k_key, k_id_thresh)) {
                        uint32_t bin = key & 0x3FFu;
                        uint64_t q = w_to_q40(compute_weight(val, max_val, max_key, temp));
                        if (q > 0ULL) {
                            atomicAdd(&smem.buf.radix.mass[bin],
                                      static_cast<unsigned long long>(q));
                        }
                        atomicAdd(&smem.buf.radix.hist[bin], 1u);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint64_t above_q = 0ULL;
        uint32_t fb = 0u;
        uint64_t rem_q3 = 1ULL;
        uint32_t cnt = 1u;
        for (int32_t b = 1023; b >= 0; --b) {
            uint64_t m = static_cast<uint64_t>(smem.buf.radix.mass[b]);
            if (above_q + m >= rem_q2) {
                fb = static_cast<uint32_t>(b);
                rem_q3 = rem_q2 - above_q;
                cnt = smem.buf.radix.hist[b];
                break;
            }
            above_q += m;
        }
        uint32_t cut_key = prefix2 | fb;
        uint64_t q_cut = w_to_q40(compute_weight(key_to_float(cut_key), max_val, max_key, temp));
        uint32_t take = cnt;
        if (q_cut > 0ULL) {
            uint64_t take64 = (rem_q3 + q_cut - 1ULL) / q_cut;
            if (take64 == 0ULL) take64 = 1ULL;
            if (take64 > static_cast<uint64_t>(cnt)) take64 = static_cast<uint64_t>(cnt);
            take = static_cast<uint32_t>(take64);
        }
        smem.shared_u32_a = cut_key;
        smem.shared_u32_b = take;
        smem.shared_u32_c = cnt;
    }
    __syncthreads();
    const uint32_t cutoff_key = smem.shared_u32_a;
    const uint32_t take = smem.shared_u32_b;
    const uint32_t count_at_cut = smem.shared_u32_c;
    __syncthreads();

    *out_key = cutoff_key;
    if (take >= count_at_cut) {
        *out_id_thresh = (cutoff_key == k_key) ? k_id_thresh : (V - 1);
    } else {
        *out_id_thresh = find_id_threshold(
            row, V, aligned16, cutoff_key, take, false, 0u, -1, smem);
    }
}

// Per-tile Q.40 survivor mass accumulation followed by ascending-tile selection and ascending-id
// block prefix scan within the winning tile.
__noinline__ __device__ int32_t tile_sum_draw(
    const float* __restrict__ row, int32_t V, bool aligned16,
    float max_val, uint32_t max_key, int32_t argmax_id, double temp,
    uint32_t cut_key, int32_t cut_id_thresh,
    bool use_min_p, double eff_min_p,
    uint64_t seed_bits, uint32_t seq_len,
    SharedMem& smem) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t tile_size = 0;
    int32_t num_tiles = 0;
    compute_tile_layout(V, tile_size, num_tiles);

    for (int32_t t = 0; t < num_tiles; ++t) {
        int32_t t_start = static_cast<int32_t>(static_cast<int64_t>(t) * tile_size);
        int32_t t_end = (static_cast<int64_t>(t_start) + tile_size < V) ? (t_start + tile_size) : V;
        uint64_t thread_q = 0ULL;
        for (int64_t base = static_cast<int64_t>(t_start) + static_cast<int64_t>(tid) * 4;
             base < t_end;
             base += static_cast<int64_t>(kThreads) * 4) {
            int32_t id = static_cast<int32_t>(base);
            if (aligned16 && base + 3 < t_end) {
                float4 f4 = *reinterpret_cast<const float4*>(row + id);
                thread_q += eval_survivor_q(f4.x, id,     max_val, max_key, temp, cut_key, cut_id_thresh, use_min_p, eff_min_p);
                thread_q += eval_survivor_q(f4.y, id + 1, max_val, max_key, temp, cut_key, cut_id_thresh, use_min_p, eff_min_p);
                thread_q += eval_survivor_q(f4.z, id + 2, max_val, max_key, temp, cut_key, cut_id_thresh, use_min_p, eff_min_p);
                thread_q += eval_survivor_q(f4.w, id + 3, max_val, max_key, temp, cut_key, cut_id_thresh, use_min_p, eff_min_p);
            } else {
                for (int32_t k = 0; k < 4; ++k) {
                    if (base + k < t_end) {
                        thread_q += eval_survivor_q(
                            row[id + k], id + k, max_val, max_key, temp, cut_key, cut_id_thresh, use_min_p, eff_min_p);
                    }
                }
            }
        }
        uint64_t tile_q = block_sum_u64(thread_q, smem.red_u64);
        if (tid == 0) smem.buf.radix.mass[t] = static_cast<unsigned long long>(tile_q);
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t W = 0ULL;
        for (int32_t t = 0; t < num_tiles; ++t) W += static_cast<uint64_t>(smem.buf.radix.mass[t]);
        if (W == 0ULL) {
            smem.shared_i32 = -1;
            smem.shared_u64 = 0ULL;
        } else {
            uint64_t r64 = philox_u64(seed_bits, seq_len);
            uint64_t target = static_cast<uint64_t>(__umul64hi(
                static_cast<unsigned long long>(r64),
                static_cast<unsigned long long>(W)));
            uint64_t cum = 0ULL;
            int32_t win_tile = num_tiles - 1;
            uint64_t rem_target = 0ULL;
            for (int32_t t = 0; t < num_tiles; ++t) {
                uint64_t m = static_cast<uint64_t>(smem.buf.radix.mass[t]);
                if (cum + m > target) {
                    win_tile = t;
                    rem_target = target - cum;
                    break;
                }
                cum += m;
            }
            smem.shared_i32 = win_tile;
            smem.shared_u64 = rem_target;
        }
    }
    __syncthreads();
    const int32_t win_tile = smem.shared_i32;
    const uint64_t rem_target = smem.shared_u64;
    __syncthreads();

    if (win_tile < 0) return argmax_id;

    const int32_t t_start = static_cast<int32_t>(static_cast<int64_t>(win_tile) * tile_size);
    const int32_t t_end = (static_cast<int64_t>(t_start) + tile_size < V) ? (t_start + tile_size) : V;

    uint64_t running = 0ULL;
    int32_t chosen_id = argmax_id;
    for (int32_t base = t_start; base < t_end; base += kThreads) {
        int32_t id = base + tid;
        uint64_t q = 0ULL;
        if (id < t_end) {
            q = eval_survivor_q(
                row[id], id, max_val, max_key, temp, cut_key, cut_id_thresh, use_min_p, eff_min_p);
        }
        uint64_t chunk_total = 0ULL;
        uint64_t pref = block_inclusive_scan_u64(q, smem.red_u64, &chunk_total);
        if (running + chunk_total > rem_target) {
            if (q > 0ULL && (running + (pref - q) <= rem_target) && (running + pref > rem_target)) {
                smem.shared_i32 = id;
            }
            __syncthreads();
            chosen_id = smem.shared_i32;
            __syncthreads();
            break;
        }
        running += chunk_total;
    }
    return chosen_id;
}

// Extracts top k_lp raw logprobs when the unified fast path did not run (supports arbitrary k_lp <= V).
__noinline__ __device__ void extract_top_logprobs_slow(
    const float* __restrict__ row, int32_t V, bool aligned16,
    int32_t k_lp, const HistScanResult& hs,
    float max_val, double log_denom, uint32_t total_inf_count,
    int32_t* __restrict__ t_ids, float* __restrict__ t_vals,
    SharedMem& smem) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (k_lp <= kSmemCap && hs.total_ge_lp <= static_cast<uint32_t>(kSmemCap)) {
        if (tid == 0) smem.gather_count = 0u;
        __syncthreads();
        const uint32_t min_bin = hs.bin_lp;
        for (int64_t base = static_cast<int64_t>(tid) * 4;
             base < V;
             base += static_cast<int64_t>(kThreads) * 4) {
            int32_t id = static_cast<int32_t>(base);
            if (aligned16 && base + 3 < V) {
                float4 f4 = *reinterpret_cast<const float4*>(row + id);
                float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    uint32_t key = float_to_key(sanitize_logit(vals[k]));
                    if ((key >> 21) >= min_bin) {
                        uint32_t pos = atomicAdd(&smem.gather_count, 1u);
                        if (pos < static_cast<uint32_t>(kSmemCap)) smem.buf.fast.packed[pos] = pack_desc(key, id + k);
                    }
                }
            } else {
                for (int32_t k = 0; k < 4; ++k) {
                    if (base + k < V) {
                        uint32_t key = float_to_key(sanitize_logit(row[id + k]));
                        if ((key >> 21) >= min_bin) {
                            uint32_t pos = atomicAdd(&smem.gather_count, 1u);
                            if (pos < static_cast<uint32_t>(kSmemCap)) smem.buf.fast.packed[pos] = pack_desc(key, id + k);
                        }
                    }
                }
            }
        }
        __syncthreads();
        int32_t n_cand = static_cast<int32_t>(smem.gather_count);
        if (n_cand > kSmemCap) n_cand = kSmemCap;
        bitonic_sort_u64<true>(smem.buf.fast.packed, n_cand);
        for (int32_t j = tid; j < k_lp; j += kThreads) {
            uint64_t entry = smem.buf.fast.packed[j];
            t_ids[j] = unpack_id(entry);
            t_vals[j] = compute_raw_lp(
                key_to_float(unpack_key(entry)), max_val, log_denom, total_inf_count);
        }
        __syncthreads();
        return;
    }

    bool has_upper = false;
    uint32_t upper_key = 0u;
    int32_t upper_id_thresh = -1;
    for (int32_t written = 0; written < k_lp; written += kSmemCap) {
        const int32_t chunk = (k_lp - written < kSmemCap) ? (k_lp - written) : kSmemCap;
        uint32_t cut_key = 0u;
        int32_t cut_id_thresh = V - 1;
        const bool reuse_p1 = (written == 0 && k_lp <= kSmemCap);
        count_radix_select(
            row, V, aligned16, static_cast<uint32_t>(chunk),
            reuse_p1, hs.bin_lp, hs.above_lp, hs.count_lp,
            has_upper, upper_key, upper_id_thresh,
            smem, &cut_key, &cut_id_thresh);

        if (tid == 0) smem.gather_count = 0u;
        __syncthreads();
        for (int64_t base = static_cast<int64_t>(tid) * 4;
             base < V;
             base += static_cast<int64_t>(kThreads) * 4) {
            int32_t id = static_cast<int32_t>(base);
            if (aligned16 && base + 3 < V) {
                float4 f4 = *reinterpret_cast<const float4*>(row + id);
                float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    uint32_t key = float_to_key(sanitize_logit(vals[k]));
                    if (is_below_upper(key, id + k, has_upper, upper_key, upper_id_thresh) &&
                        is_above_or_eq_cut(key, id + k, cut_key, cut_id_thresh)) {
                        uint32_t pos = atomicAdd(&smem.gather_count, 1u);
                        if (pos < static_cast<uint32_t>(kSmemCap)) smem.buf.fast.packed[pos] = pack_desc(key, id + k);
                    }
                }
            } else {
                for (int32_t k = 0; k < 4; ++k) {
                    if (base + k < V) {
                        uint32_t key = float_to_key(sanitize_logit(row[id + k]));
                        if (is_below_upper(key, id + k, has_upper, upper_key, upper_id_thresh) &&
                            is_above_or_eq_cut(key, id + k, cut_key, cut_id_thresh)) {
                            uint32_t pos = atomicAdd(&smem.gather_count, 1u);
                            if (pos < static_cast<uint32_t>(kSmemCap)) smem.buf.fast.packed[pos] = pack_desc(key, id + k);
                        }
                    }
                }
            }
        }
        __syncthreads();
        int32_t n_cand = static_cast<int32_t>(smem.gather_count);
        if (n_cand > kSmemCap) n_cand = kSmemCap;
        bitonic_sort_u64<true>(smem.buf.fast.packed, n_cand);
        for (int32_t j = tid; j < chunk; j += kThreads) {
            uint64_t entry = smem.buf.fast.packed[j];
            t_ids[written + j] = unpack_id(entry);
            t_vals[written + j] = compute_raw_lp(
                key_to_float(unpack_key(entry)), max_val, log_denom, total_inf_count);
        }
        __syncthreads();
        has_upper = true;
        upper_key = cut_key;
        upper_id_thresh = cut_id_thresh;
    }
}

// Fast shared-memory path for cand_count <= 2048 candidates already in smem.buf.fast.packed:
// sorts descending, writes top_logprobs, applies top-k / top-p / min-p, and draws in ascending id.
__noinline__ __device__ int32_t fast_smem_path(
    int32_t cand_count,
    bool is_greedy, int32_t eff_top_k, bool use_top_p, float top_p_f,
    bool use_min_p, double eff_min_p, double temp,
    float max_val, uint32_t max_key, int32_t argmax_id,
    int32_t k_lp, int32_t top_n, double log_denom, uint32_t total_inf_count,
    uint64_t seed_bits, uint32_t seq_len,
    int32_t* __restrict__ t_ids, float* __restrict__ t_vals,
    SharedMem& smem) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    bitonic_sort_u64<true>(smem.buf.fast.packed, cand_count);

    if (k_lp > 0) {
        for (int32_t j = tid; j < k_lp; j += kThreads) {
            uint64_t entry = smem.buf.fast.packed[j];
            t_ids[j] = unpack_id(entry);
            t_vals[j] = compute_raw_lp(
                key_to_float(unpack_key(entry)), max_val, log_denom, total_inf_count);
        }
    }
    if (top_n > k_lp) {
        fill_top_padding(t_ids, t_vals, k_lp, top_n);
    }
    if (is_greedy) {
        return argmax_id;
    }

    int32_t count = (eff_top_k > 0) ? eff_top_k : cand_count;
    for (int32_t i = tid; i < count; i += kThreads) {
        float val = key_to_float(unpack_key(smem.buf.fast.packed[i]));
        smem.buf.fast.w[i] = compute_weight(val, max_val, max_key, temp);
    }
    __syncthreads();

    if (use_top_p) {
        if (tid == 0) {
            if (top_p_f <= 0.0f) {
                smem.shared_i32 = 1;
            } else {
                double total_w = 0.0;
                for (int32_t i = 0; i < count; ++i) total_w += smem.buf.fast.w[i];
                double thresh = static_cast<double>(top_p_f) * total_w;
                double cum = 0.0;
                int32_t keep = 1;
                for (int32_t i = 0; i < count; ++i) {
                    cum += smem.buf.fast.w[i];
                    keep = i + 1;
                    if (cum >= thresh) break;
                }
                smem.shared_i32 = keep;
            }
        }
        __syncthreads();
        count = smem.shared_i32;
        __syncthreads();
    }

    for (int32_t i = tid; i < count; i += kThreads) {
        uint64_t entry = smem.buf.fast.packed[i];
        int32_t id = unpack_id(entry);
        double w = smem.buf.fast.w[i];
        uint64_t q = (!use_min_p || w >= eff_min_p) ? w_to_q40(w) : 0ULL;
        smem.buf.fast.q[i] = q;
        smem.buf.fast.packed[i] =
            (static_cast<uint64_t>(static_cast<uint32_t>(id)) << 32) |
            static_cast<uint64_t>(static_cast<uint32_t>(i));
    }
    __syncthreads();

    bitonic_sort_u64<false>(smem.buf.fast.packed, count);

    if (tid == 0) {
        uint64_t W = 0ULL;
        for (int32_t i = 0; i < count; ++i) {
            uint32_t orig_idx = static_cast<uint32_t>(smem.buf.fast.packed[i]);
            W += smem.buf.fast.q[orig_idx];
        }
        int32_t res = argmax_id;
        if (W > 0ULL) {
            uint64_t r64 = philox_u64(seed_bits, seq_len);
            uint64_t target = static_cast<uint64_t>(__umul64hi(
                static_cast<unsigned long long>(r64),
                static_cast<unsigned long long>(W)));
            uint64_t cum = 0ULL;
            for (int32_t i = 0; i < count; ++i) {
                uint64_t entry = smem.buf.fast.packed[i];
                uint32_t orig_idx = static_cast<uint32_t>(entry);
                cum += smem.buf.fast.q[orig_idx];
                if (cum > target) {
                    res = static_cast<int32_t>(entry >> 32);
                    break;
                }
            }
        }
        smem.shared_i32 = res;
    }
    __syncthreads();
    int32_t chosen_id = smem.shared_i32;
    __syncthreads();
    return chosen_id;
}

// Single-block-per-row sampling kernel; keeps greedy and fast paths register-light by delegating
// multi-pass radix and tile-scan routines to __noinline__ helpers.
__global__ __launch_bounds__(kThreads) void sample_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ temperature,
    const float* __restrict__ top_p,
    const int32_t* __restrict__ top_k,
    const float* __restrict__ min_p,
    const int64_t* __restrict__ seed,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ sample_indices,
    const int32_t* __restrict__ top_logprobs,
    int32_t* __restrict__ next_ids,
    float* __restrict__ logprobs,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_values,
    int32_t V,
    int32_t top_n) {
    __shared__ SharedMem smem;

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    int32_t* t_ids = (top_n > 0) ? (top_ids + static_cast<int64_t>(b) * top_n) : nullptr;
    float* t_vals = (top_n > 0) ? (top_values + static_cast<int64_t>(b) * top_n) : nullptr;

    if (sample_indices[b] < 0) {
        if (tid == 0) {
            next_ids[b] = 0;
            logprobs[b] = 0.0f;
        }
        if (top_n > 0) fill_top_padding(t_ids, t_vals, 0, top_n);
        return;
    }

    const float* row = logits + static_cast<int64_t>(b) * V;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

    const float temp_f = temperature[b];
    const float top_p_f = top_p[b];
    const int32_t raw_top_k = top_k[b];
    const float min_p_f = min_p[b];
    const uint64_t seed_bits = static_cast<uint64_t>(seed[b]);
    const uint32_t seq_len = static_cast<uint32_t>(seq_lens[b]);
    const int32_t raw_top_lp = top_logprobs[b];

    const bool want_logprobs = (raw_top_lp >= 0);
    int32_t k_lp = (raw_top_lp > 0) ? raw_top_lp : 0;
    if (k_lp > top_n) k_lp = top_n;
    if (k_lp > V) k_lp = V;

    const bool is_greedy = !(temp_f > 0.0f) || (raw_top_k == 1);
    const int32_t eff_top_k = (!is_greedy && raw_top_k > 0 && raw_top_k < V) ? raw_top_k : 0;
    const bool use_top_p = (!is_greedy && top_p_f < 1.0f);
    const bool use_min_p = (!is_greedy && min_p_f > 0.0f);
    const double eff_min_p = (min_p_f > 1.0f) ? 1.0 : static_cast<double>(min_p_f);
    const double T = static_cast<double>(temp_f);

    if (is_greedy && !want_logprobs) {
        uint64_t best = 0ULL;
        for (int64_t base = static_cast<int64_t>(tid) * 4;
             base < V;
             base += static_cast<int64_t>(kThreads) * 4) {
            int32_t id = static_cast<int32_t>(base);
            if (aligned16 && base + 3 < V) {
                float4 f4 = *reinterpret_cast<const float4*>(row + id);
                uint64_t p0 = pack_desc(float_to_key(sanitize_logit(f4.x)), id);
                uint64_t p1 = pack_desc(float_to_key(sanitize_logit(f4.y)), id + 1);
                uint64_t p2 = pack_desc(float_to_key(sanitize_logit(f4.z)), id + 2);
                uint64_t p3 = pack_desc(float_to_key(sanitize_logit(f4.w)), id + 3);
                if (p0 > best) best = p0;
                if (p1 > best) best = p1;
                if (p2 > best) best = p2;
                if (p3 > best) best = p3;
            } else {
                for (int32_t k = 0; k < 4; ++k) {
                    if (base + k < V) {
                        uint64_t p = pack_desc(float_to_key(sanitize_logit(row[id + k])), id + k);
                        if (p > best) best = p;
                    }
                }
            }
        }
        best = block_max_u64(best, smem.red_u64);
        const uint32_t max_key = unpack_key(best);
        if (tid == 0) {
            next_ids[b] = (max_key == kKeyNegInf) ? -1 : unpack_id(best);
            logprobs[b] = 0.0f;
        }
        if (top_n > 0) fill_top_padding(t_ids, t_vals, 0, top_n);
        return;
    }

    const bool direct_tile_draw = (!is_greedy && eff_top_k == 0 && !use_top_p && k_lp == 0);
    const bool direct_smem = (!direct_tile_draw && !(is_greedy && k_lp == 0) && V <= kSmemCap);
    const bool need_hist = (V > kSmemCap) && (eff_top_k > 0 || k_lp > 0);

    if (need_hist) {
        for (int32_t i = tid; i < kSmemCap; i += kThreads) smem.buf.radix.hist[i] = 0u;
        __syncthreads();
    }

    uint64_t best = 0ULL;
    bool has_finite = false;
    float local_max = neg_inf_f();
    double local_sum = 0.0;
    uint32_t local_inf_count = 0u;

    for (int64_t base = static_cast<int64_t>(tid) * 4;
         base < V;
         base += static_cast<int64_t>(kThreads) * 4) {
        int32_t id = static_cast<int32_t>(base);
        if (aligned16 && base + 3 < V) {
            float4 f4 = *reinterpret_cast<const float4*>(row + id);
            float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
            for (int32_t k = 0; k < 4; ++k) {
                float v = sanitize_logit(vals[k]);
                uint32_t key = float_to_key(v);
                uint64_t p = pack_desc(key, id + k);
                if (p > best) best = p;
                if (want_logprobs) online_lse_update(v, has_finite, local_max, local_sum, local_inf_count);
                if (need_hist) atomicAdd(&smem.buf.radix.hist[key >> 21], 1u);
                if (direct_smem) smem.buf.fast.packed[id + k] = p;
            }
        } else {
            for (int32_t k = 0; k < 4; ++k) {
                if (base + k < V) {
                    float v = sanitize_logit(row[id + k]);
                    uint32_t key = float_to_key(v);
                    uint64_t p = pack_desc(key, id + k);
                    if (p > best) best = p;
                    if (want_logprobs) online_lse_update(v, has_finite, local_max, local_sum, local_inf_count);
                    if (need_hist) atomicAdd(&smem.buf.radix.hist[key >> 21], 1u);
                    if (direct_smem) smem.buf.fast.packed[id + k] = p;
                }
            }
        }
    }

    best = block_max_u64(best, smem.red_u64);
    const uint32_t max_key = unpack_key(best);
    const int32_t argmax_id = unpack_id(best);
    const float max_val = key_to_float(max_key);

    if (max_key == kKeyNegInf) {
        if (tid == 0) {
            next_ids[b] = -1;
            logprobs[b] = 0.0f;
        }
        if (top_n > 0) fill_top_padding(t_ids, t_vals, 0, top_n);
        return;
    }

    uint32_t total_inf_count = 0u;
    double log_denom = 0.0;
    if (want_logprobs) {
        total_inf_count = block_sum_u32(local_inf_count, smem.red_u32);
        if (total_inf_count == 0u) {
            double contrib = has_finite
                                 ? (local_sum * ::exp(static_cast<double>(local_max) -
                                                      static_cast<double>(max_val)))
                                 : 0.0;
            double total_exp_sum = block_sum_f64(contrib, smem.red_f64);
            log_denom = ::log(total_exp_sum);
        }
    }

    if (is_greedy && k_lp == 0) {
        if (tid == 0) {
            next_ids[b] = argmax_id;
            logprobs[b] = compute_raw_lp(max_val, max_val, log_denom, total_inf_count);
        }
        if (top_n > 0) fill_top_padding(t_ids, t_vals, 0, top_n);
        return;
    }

    if (direct_tile_draw) {
        int32_t chosen_id = tile_sum_draw(
            row, V, aligned16, max_val, max_key, argmax_id, T,
            0u, V - 1, use_min_p, eff_min_p, seed_bits, seq_len, smem);
        if (tid == 0) {
            next_ids[b] = chosen_id;
            logprobs[b] = want_logprobs
                              ? compute_raw_lp(sanitize_logit(row[chosen_id]), max_val, log_denom, total_inf_count)
                              : 0.0f;
        }
        if (top_n > 0) fill_top_padding(t_ids, t_vals, 0, top_n);
        return;
    }

    if (direct_smem) {
        __syncthreads();
        int32_t chosen_id = fast_smem_path(
            V, is_greedy, eff_top_k, use_top_p, top_p_f, use_min_p, eff_min_p, T,
            max_val, max_key, argmax_id, k_lp, top_n, log_denom, total_inf_count,
            seed_bits, seq_len, t_ids, t_vals, smem);
        if (tid == 0) {
            next_ids[b] = chosen_id;
            logprobs[b] = want_logprobs
                              ? compute_raw_lp(sanitize_logit(row[chosen_id]), max_val, log_denom, total_inf_count)
                              : 0.0f;
        }
        return;
    }

    HistScanResult hs{};
    const int32_t need = (eff_top_k > k_lp) ? eff_top_k : k_lp;
    if (need_hist) {
        __syncthreads();
        if (tid == 0) {
            HistScanResult r{};
            uint32_t cum = 0u;
            bool found_k = (eff_top_k == 0);
            bool found_lp = (k_lp == 0);
            bool found_need = (need == 0);
            for (int32_t bin = 2047; bin >= 0; --bin) {
                uint32_t c = smem.buf.radix.hist[bin];
                uint32_t next_cum = cum + c;
                if (!found_k && next_cum >= static_cast<uint32_t>(eff_top_k)) {
                    r.bin_k = static_cast<uint32_t>(bin);
                    r.above_k = cum;
                    r.count_k = c;
                    found_k = true;
                }
                if (!found_lp && next_cum >= static_cast<uint32_t>(k_lp)) {
                    r.bin_lp = static_cast<uint32_t>(bin);
                    r.above_lp = cum;
                    r.count_lp = c;
                    r.total_ge_lp = next_cum;
                    found_lp = true;
                }
                if (!found_need && next_cum >= static_cast<uint32_t>(need)) {
                    r.bin_need = static_cast<uint32_t>(bin);
                    r.total_ge_need = next_cum;
                    found_need = true;
                }
                cum = next_cum;
                if (found_k && found_lp && found_need) break;
            }
            smem.hscan = r;
        }
        __syncthreads();
        hs = smem.hscan;
        __syncthreads();
    }

    const bool can_unified_fast =
        need_hist &&
        (is_greedy || (eff_top_k > 0 && eff_top_k <= kSmemCap)) &&
        (k_lp <= kSmemCap) &&
        (need > 0) &&
        (hs.total_ge_need <= static_cast<uint32_t>(kSmemCap));

    if (can_unified_fast) {
        if (tid == 0) smem.gather_count = 0u;
        __syncthreads();
        const uint32_t min_bin = hs.bin_need;
        for (int64_t base = static_cast<int64_t>(tid) * 4;
             base < V;
             base += static_cast<int64_t>(kThreads) * 4) {
            int32_t id = static_cast<int32_t>(base);
            if (aligned16 && base + 3 < V) {
                float4 f4 = *reinterpret_cast<const float4*>(row + id);
                float vals[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
                for (int32_t k = 0; k < 4; ++k) {
                    uint32_t key = float_to_key(sanitize_logit(vals[k]));
                    if ((key >> 21) >= min_bin) {
                        uint32_t pos = atomicAdd(&smem.gather_count, 1u);
                        if (pos < static_cast<uint32_t>(kSmemCap)) smem.buf.fast.packed[pos] = pack_desc(key, id + k);
                    }
                }
            } else {
                for (int32_t k = 0; k < 4; ++k) {
                    if (base + k < V) {
                        uint32_t key = float_to_key(sanitize_logit(row[id + k]));
                        if ((key >> 21) >= min_bin) {
                            uint32_t pos = atomicAdd(&smem.gather_count, 1u);
                            if (pos < static_cast<uint32_t>(kSmemCap)) smem.buf.fast.packed[pos] = pack_desc(key, id + k);
                        }
                    }
                }
            }
        }
        __syncthreads();
        int32_t cand_count = static_cast<int32_t>(smem.gather_count);
        if (cand_count > kSmemCap) cand_count = kSmemCap;
        int32_t chosen_id = fast_smem_path(
            cand_count, is_greedy, eff_top_k, use_top_p, top_p_f, use_min_p, eff_min_p, T,
            max_val, max_key, argmax_id, k_lp, top_n, log_denom, total_inf_count,
            seed_bits, seq_len, t_ids, t_vals, smem);
        if (tid == 0) {
            next_ids[b] = chosen_id;
            logprobs[b] = want_logprobs
                              ? compute_raw_lp(sanitize_logit(row[chosen_id]), max_val, log_denom, total_inf_count)
                              : 0.0f;
        }
        return;
    }

    if (k_lp > 0) {
        extract_top_logprobs_slow(
            row, V, aligned16, k_lp, hs, max_val, log_denom, total_inf_count, t_ids, t_vals, smem);
    }
    if (top_n > k_lp) {
        fill_top_padding(t_ids, t_vals, k_lp, top_n);
    }

    int32_t chosen_id = argmax_id;
    if (!is_greedy) {
        uint32_t cut_key = 0u;
        int32_t cut_id_thresh = V - 1;
        if (eff_top_k > 0) {
            count_radix_select(
                row, V, aligned16, static_cast<uint32_t>(eff_top_k),
                true, hs.bin_k, hs.above_k, hs.count_k,
                false, 0u, -1, smem, &cut_key, &cut_id_thresh);
        }
        if (use_top_p) {
            if (top_p_f <= 0.0f) {
                cut_key = max_key;
                cut_id_thresh = argmax_id;
            } else {
                mass_radix_select(
                    row, V, aligned16, max_val, max_key, argmax_id, T, top_p_f,
                    cut_key, cut_id_thresh, smem, &cut_key, &cut_id_thresh);
            }
        }
        chosen_id = tile_sum_draw(
            row, V, aligned16, max_val, max_key, argmax_id, T,
            cut_key, cut_id_thresh, use_min_p, eff_min_p, seed_bits, seq_len, smem);
    }

    if (tid == 0) {
        next_ids[b] = chosen_id;
        logprobs[b] = want_logprobs
                          ? compute_raw_lp(sanitize_logit(row[chosen_id]), max_val, log_denom, total_inf_count)
                          : 0.0f;
    }
}

// Host entry validation and single-block-per-row kernel launch (CUDA Graph capture safe).
int32_t run_sample(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                   int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t,
                   void* stream) {
    if (n_in != IN_COUNT || n_out != OUT_COUNT) return OI_ERR_INVALID_ARG;
    if (attrs == nullptr || attrs_len != sizeof(SampleAttrs)) return OI_ERR_INVALID_ARG;

    SampleAttrs a{};
    std::memcpy(&a, attrs, sizeof(a));
    if (a.top_n < 0) return OI_ERR_INVALID_ARG;

    if (in[IN_LOGITS].dtype != OI_DTYPE_F32 ||
        in[IN_TEMPERATURE].dtype != OI_DTYPE_F32 ||
        in[IN_TOP_P].dtype != OI_DTYPE_F32 ||
        in[IN_TOP_K].dtype != OI_DTYPE_I32 ||
        in[IN_MIN_P].dtype != OI_DTYPE_F32 ||
        in[IN_SEED].dtype != OI_DTYPE_I64 ||
        in[IN_SEQ_LENS].dtype != OI_DTYPE_I32 ||
        in[IN_SAMPLE_INDICES].dtype != OI_DTYPE_I32 ||
        in[IN_TOP_LOGPROBS].dtype != OI_DTYPE_I32) {
        return OI_ERR_INVALID_ARG;
    }

    if (out[OUT_NEXT_IDS].dtype != OI_DTYPE_I32 ||
        out[OUT_LOGPROBS].dtype != OI_DTYPE_F32 ||
        out[OUT_TOP_IDS].dtype != OI_DTYPE_I32 ||
        out[OUT_TOP_VALUES].dtype != OI_DTYPE_F32) {
        return OI_ERR_INVALID_ARG;
    }

    const oi_tensor_t& logits = in[IN_LOGITS];
    if (logits.ndim != 2 || !is_contiguous(logits)) return OI_ERR_INVALID_ARG;
    const int64_t B = logits.shape[0];
    const int64_t V = logits.shape[1];
    if (B < 0 || B > INT32_MAX) return OI_ERR_INVALID_ARG;

    for (int32_t i = 1; i < IN_COUNT; ++i) {
        if (in[i].ndim != 1 || in[i].shape[0] != B || !is_contiguous(in[i])) {
            return OI_ERR_INVALID_ARG;
        }
    }
    for (int32_t i = 0; i < 2; ++i) {
        if (out[i].ndim != 1 || out[i].shape[0] != B || !is_contiguous(out[i])) {
            return OI_ERR_INVALID_ARG;
        }
    }
    for (int32_t i = 2; i < OUT_COUNT; ++i) {
        if (out[i].ndim != 2 || out[i].shape[0] != B || out[i].shape[1] != a.top_n ||
            !is_contiguous(out[i])) {
            return OI_ERR_INVALID_ARG;
        }
    }

    if (B == 0) return OI_OK;
    if (V <= 0 || V > INT32_MAX) return OI_ERR_INVALID_ARG;

    sample_kernel<<<static_cast<unsigned>(B), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(in[IN_LOGITS].data),
        static_cast<const float*>(in[IN_TEMPERATURE].data),
        static_cast<const float*>(in[IN_TOP_P].data),
        static_cast<const int32_t*>(in[IN_TOP_K].data),
        static_cast<const float*>(in[IN_MIN_P].data),
        static_cast<const int64_t*>(in[IN_SEED].data),
        static_cast<const int32_t*>(in[IN_SEQ_LENS].data),
        static_cast<const int32_t*>(in[IN_SAMPLE_INDICES].data),
        static_cast<const int32_t*>(in[IN_TOP_LOGPROBS].data),
        static_cast<int32_t*>(out[OUT_NEXT_IDS].data),
        static_cast<float*>(out[OUT_LOGPROBS].data),
        static_cast<int32_t*>(out[OUT_TOP_IDS].data),
        static_cast<float*>(out[OUT_TOP_VALUES].data),
        static_cast<int32_t>(V),
        a.top_n);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out, const void* attrs, size_t attrs_len,
                         void* ws, size_t ws_bytes, void* stream) {
    return oi::run_sample(ctx, in, n_in, out, n_out, attrs, attrs_len, ws, ws_bytes, stream);
}
