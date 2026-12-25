// gated_delta_rule (f32, f16, bf16): recurrent gated delta rule with per-sequence state
//   inputs: q [T, Hk, Dk], k [T, Hk, Dk], v [T, Hv, Dv] (same float dtype; row-strided),
//           g [T, Hv] (f32), beta [T, Hv] (f32),
//           cu_seqlens [B + 1], seq_lens [B], in_slots [B], out_slots [B], ckpt_slots [T] (i32)
//   outputs: o [T, Hv, Dv] (same float dtype), state [U, Hv, Dk, Dv] (f32; padded leading stride)
//   attrs: GatedDeltaRuleAttrs
//
// The rule, for one v-head: S' = a_t S, u_t = beta_t (v_t - k_t^T S'), S = S' + k_t u_t,
// o_t = q_t^T S, with a_t = exp(g_t). Two kernels compute it:
// - one token at a time, for steps of one token per sequence (decode), and for sizes and types the
//   other does not take;
// - kChunk tokens at a time. With A_t = a_1 ... a_t within the chunk and S_0 the state before it,
//       S_t = A_t S_0 + sum_{i <= t} (A_t / A_i) k_i u_i,
//   so the u of a chunk solve a unit lower triangular system,
//       u_t + beta_t sum_{i < t} (A_t / A_i) (k_t . k_i) u_i = beta_t (v_t - A_t k_t^T S_0),
//   and everything else is matrix products. Same work, but it runs in parallel. Rounding differs
//   from the first kernel's, by a few units in the last place of f32.
// Chunks begin at multiples of kChunk of the sequence, wherever a step begins: splitting a prompt
// at such a position, or resuming there, changes nothing in the result.
#include "common.cuh"

namespace oi {
namespace {

constexpr int kTileV = 32;
constexpr float kL2Eps = 1e-6f;
// Shared memory holds q [Dk], k [Dk], and S_tile [Dk, kTileV] within the 48 KiB default limit.
constexpr int64_t kMaxDk = (48 * 1024 / static_cast<int64_t>(sizeof(float))) / (kTileV + 2);

// Python declaration: oi.Attrs(scale=oi.f32, l2norm_qk=oi.i32)
struct GatedDeltaRuleAttrs {
    float scale;
    int32_t l2norm_qk;
};

// One 32-thread block per (sequence, v-head, 32-column Dv tile); each thread owns one S column.
template <class T>
__global__ void gated_delta_rule_kernel(const T* q, const T* k, const T* v, const float* g,
                                        const float* beta, const int32_t* cu_seqlens,
                                        const int32_t* in_slots, const int32_t* out_slots,
                                        const int32_t* ckpt_slots, T* o, float* state, int64_t Hk,
                                        int64_t Hv, int64_t Dk, int64_t Dv, int64_t q_stride,
                                        int64_t k_stride, int64_t v_stride, int64_t units,
                                        int64_t state_stride, float scale, bool l2norm_qk) {
    extern __shared__ float smem[];
    float* q_s = smem;
    float* k_s = q_s + Dk;
    float* S_s = k_s + Dk;

    const int tid = threadIdx.x;
    const int64_t head_ratio = Hv / Hk;
    // grid: (Dv tiles, Hv, B)
    const int64_t b = blockIdx.z, h = blockIdx.y;
    const int64_t iv = int64_t(blockIdx.x) * kTileV + tid;
    const bool active_v = iv < Dv;
    const int64_t hk = h / head_ratio;

    const int64_t start = cu_seqlens[b];
    const int64_t end = cu_seqlens[b + 1];
    const int32_t in_slot = in_slots[b];
    const int32_t out_slot = out_slots[b];
    // Negative slots mean zero state / no write; slots >= units are never accessed.
    const bool read_in = in_slot >= 0 && in_slot < units;
    const bool write_out = out_slot >= 0 && out_slot < units;
    const float* state_in =
        read_in ? state + static_cast<int64_t>(in_slot) * state_stride + h * Dk * Dv : nullptr;
    float* state_out =
        write_out ? state + static_cast<int64_t>(out_slot) * state_stride + h * Dk * Dv
                  : nullptr;

    if (active_v) {
        for (int64_t ik = 0; ik < Dk; ++ik) {
            S_s[ik * kTileV + tid] = read_in ? state_in[ik * Dv + iv] : 0.f;
        }
    }

    for (int64_t t = start; t < end; ++t) {
        // issued first so its latency overlaps this token's work: the loop is serial and, with
        // few sequences, latency bound
        const int32_t ckpt = ckpt_slots[t];
        const int64_t q_base = t * q_stride + hk * Dk;
        const int64_t k_base = t * k_stride + hk * Dk;
        float q_ss = 0.f, k_ss = 0.f;
        for (int64_t ik = tid; ik < Dk; ik += kTileV) {
            const float qv = to_f32(q[q_base + ik]);
            const float kv = to_f32(k[k_base + ik]);
            q_s[ik] = qv;
            k_s[ik] = kv;
            q_ss += qv * qv;
            k_ss += kv * kv;
        }
        const float q_scale = l2norm_qk ? rsqrtf(warp_sum(q_ss) + kL2Eps) * scale : scale;
        const float k_scale = l2norm_qk ? rsqrtf(warp_sum(k_ss) + kL2Eps) : 1.f;
        for (int64_t ik = tid; ik < Dk; ik += kTileV) {
            q_s[ik] *= q_scale;
            k_s[ik] *= k_scale;
        }
        __syncthreads();

        if (active_v) {
            const float decay = expf(g[t * Hv + h]);
            const float beta_t = beta[t * Hv + h];
            const int64_t v_idx = t * v_stride + h * Dv + iv;
            const int64_t o_idx = (t * Hv + h) * Dv + iv;
            const float vt = to_f32(v[v_idx]);

            float kv_mem = 0.f;
            for (int64_t ik = 0; ik < Dk; ++ik) {
                const float s = S_s[ik * kTileV + tid] * decay;
                S_s[ik * kTileV + tid] = s;
                kv_mem += s * k_s[ik];
            }
            const float u = (vt - kv_mem) * beta_t;

            float out_val = 0.f;
            for (int64_t ik = 0; ik < Dk; ++ik) {
                const float s = S_s[ik * kTileV + tid] + k_s[ik] * u;
                S_s[ik * kTileV + tid] = s;
                out_val += s * q_s[ik];
            }
            o[o_idx] = from_f32<T>(out_val);

            if (ckpt >= 0 && ckpt < units) {
                float* state_ckpt =
                    state + static_cast<int64_t>(ckpt) * state_stride + h * Dk * Dv;
                for (int64_t ik = 0; ik < Dk; ++ik) {
                    state_ckpt[ik * Dv + iv] = S_s[ik * kTileV + tid];
                }
            }
        }
        __syncthreads();
    }

    if (write_out && active_v) {
        for (int64_t ik = 0; ik < Dk; ++ik) {
            state_out[ik * Dv + iv] = S_s[ik * kTileV + tid];
        }
    }
}

constexpr int kChunk = 32;
constexpr int kChunkDk = 128;
constexpr int kGroup = 4;                          // tokens a warp works on at a time
constexpr int kChunkWarps = kChunk / kGroup;
constexpr int kChunkThreads = 32 * kChunkWarps;

// Shared memory of a chunked block: within the 48 KiB every device allows. Its bandwidth is what
// limits the kernel, so what several products need is loaded once and kept in registers.
// Matrices over tokens are [d][token]: the values of a warp's kGroup tokens are one load, and
// lanes that take one token each read different banks.
template <class T>
struct ChunkMem {
    float S[kChunkDk][kTileV];
    __align__(8) T K[kChunkDk][kChunk], Q[kChunkDk][kChunk];  // as given
    float U[kChunk][kTileV];
    __align__(16) float M[kChunk][kChunk];     // [column][row] of the system, below the diagonal
    __align__(16) float R[kChunk][kChunk];     // [i][t]: weight of u_i in o_t
    float k_norm[kChunk], q_norm[kChunk];
    float G[kChunk + 1];                       // G[i]: sum of g over the chunk's first i tokens
    int32_t n;                                 // tokens of this chunk
};

// kGroup values of a two-byte type, as f32
template <class T>
__device__ __forceinline__ void load_group(const T* p, float x[kGroup]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const T* v = reinterpret_cast<const T*>(&raw);
#pragma unroll
    for (int i = 0; i < kGroup; ++i) x[i] = to_f32(v[i]);
}

// The chunk's n tokens into columns of `to`, and their norms' inverses; the other columns, which
// products run over too, are zero. One token per warp at a time.
template <class T>
__device__ __forceinline__ void load_tokens(const T* rows, int64_t stride, int n, T (*to)[kChunk], float* norm,
                                            bool l2norm) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = warp; i < kChunk; i += kChunkWarps) {
        float sq = 0.f;
        for (int d = lane; d < kChunkDk; d += 32) {
            const T x = i < n ? rows[i * stride + d] : from_f32<T>(0.f);
            to[d][i] = x;
            sq += to_f32(x) * to_f32(x);
        }
        const float r = l2norm ? rsqrtf(warp_sum(sq) + kL2Eps) : 1.f;
        if (lane == 0) norm[i] = r;
    }
}

// One block per (sequence, v-head, 32-column Dv tile). For what is computed per token, warp w has
// tokens kGroup w ... kGroup w + kGroup - 1, and a lane one column of the tile, or one earlier token.
template <class T>
__global__ void gated_delta_rule_chunked_kernel(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ in_slots, const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ ckpt_slots, T* __restrict__ o, float* state, int64_t Hk, int64_t Hv, int64_t Dv,
    int64_t q_stride, int64_t k_stride, int64_t v_stride, int64_t units, int64_t state_stride, float scale,
    bool l2norm_qk) {
    constexpr int Dk = kChunkDk;
    __shared__ ChunkMem<T> m;
    static_assert(sizeof(ChunkMem<T>) <= 48 * 1024);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, first = warp * kGroup;
    const int64_t b = blockIdx.z, h = blockIdx.y, hk = h / (Hv / Hk);
    const int64_t iv = int64_t(blockIdx.x) * kTileV + lane;
    const bool active = iv < Dv;
    const int64_t begin = cu_seqlens[b], end = cu_seqlens[b + 1];
    // position in the sequence of token t: t + shift
    const int64_t shift = int64_t(seq_lens[b]) - end;

    const auto unit = [&](int32_t slot) { return state + int64_t(slot) * state_stride + h * Dk * Dv; };
    const int32_t in_slot = in_slots[b];
    const float* from = in_slot >= 0 && in_slot < units ? unit(in_slot) : nullptr;
    for (int d = warp; d < Dk; d += kChunkWarps) m.S[d][lane] = from && active ? from[d * Dv + iv] : 0.f;
    const auto save = [&](int32_t slot) {
        if (slot < 0 || slot >= units || !active) return;
        float* to = unit(slot);
        for (int d = warp; d < Dk; d += kChunkWarps) to[d * Dv + iv] = m.S[d][lane];
    };

    for (int64_t t0 = begin; t0 < end;) {
        // the chunk: up to a multiple of kChunk, or a token after which the state is wanted
        const int64_t left = kChunk - (t0 + shift) % kChunk;
        const int most = static_cast<int>(end - t0 < left ? end - t0 : left);
        __syncthreads();
        if (warp == 0) {
            const bool stop = lane < most && ckpt_slots[t0 + lane] >= 0;
            const uint32_t stops = __ballot_sync(0xffffffffu, stop);
            if (lane == 0) {
                m.n = stops ? __ffs(stops) : most;
                m.G[0] = 0.f;
                for (int i = 0; i < m.n; ++i) m.G[i + 1] = m.G[i] + g[(t0 + i) * Hv + h];
            }
        }
        load_tokens(k + t0 * k_stride + hk * Dk, k_stride, most, m.K, m.k_norm, l2norm_qk);
        load_tokens(q + t0 * q_stride + hk * Dk, q_stride, most, m.Q, m.q_norm, l2norm_qk);
        __syncthreads();
        const int n = m.n;
        const bool token = lane < n;  // the lane as a token of the chunk
        const float gl = token ? m.G[lane + 1] : 0.f, kl = token ? m.k_norm[lane] : 0.f;

        // products of this warp's keys and queries with the state and with the keys
        float ks[kGroup] = {}, kk[kGroup] = {}, qs[kGroup] = {}, qk[kGroup] = {};
        if (first < n) {
            for (int d = 0; d < Dk; ++d) {
                const float s = m.S[d][lane], kd = to_f32(m.K[d][lane]);
                float ki[kGroup], qi[kGroup];
                load_group(&m.K[d][first], ki);
                load_group(&m.Q[d][first], qi);
#pragma unroll
                for (int i = 0; i < kGroup; ++i) {
                    ks[i] += ki[i] * s;
                    kk[i] += ki[i] * kd;
                    qs[i] += qi[i] * s;
                    qk[i] += qi[i] * kd;
                }
            }
        }
        // the system: right-hand side in U, matrix in M; and what the outputs take of each u
        float mc[kGroup] = {}, rc[kGroup] = {};
#pragma unroll
        for (int i = 0; i < kGroup; ++i) {
            const int t = first + i;
            if (t >= n) continue;
            const float bt = beta[(t0 + t) * Hv + h], a = __expf(m.G[t + 1]), kt = m.k_norm[t];
            const float vt = active ? to_f32(v[(t0 + t) * v_stride + h * Dv + iv]) : 0.f;
            const float decay = __expf(m.G[t + 1] - gl) * kl;
            m.U[t][lane] = bt * (vt - a * kt * ks[i]);
            if (lane < t) mc[i] = bt * kt * decay * kk[i];
            if (lane <= t && token) rc[i] = scale * m.q_norm[t] * decay * qk[i];
            qs[i] *= a * scale * m.q_norm[t];
        }
        *reinterpret_cast<float4*>(&m.M[lane][first]) = make_float4(mc[0], mc[1], mc[2], mc[3]);
        *reinterpret_cast<float4*>(&m.R[lane][first]) = make_float4(rc[0], rc[1], rc[2], rc[3]);
        __syncthreads();

        // solve, a group of tokens at a time: the group's warp among themselves, then the later
        // warps take the group's part out of theirs
        float u[kGroup];
#pragma unroll
        for (int i = 0; i < kGroup; ++i) u[i] = first + i < n ? m.U[first + i][lane] : 0.f;
        for (int w = 0; w < kChunkWarps && w * kGroup < n; ++w) {
            const int j0 = w * kGroup;
            if (warp == w) {
#pragma unroll
                for (int j = 0; j < kGroup; ++j) {
                    const float4 c = *reinterpret_cast<const float4*>(&m.M[j0 + j][first]);
                    const float col[kGroup] = {c.x, c.y, c.z, c.w};
#pragma unroll
                    for (int i = j + 1; i < kGroup; ++i) u[i] -= col[i] * u[j];
                    m.U[j0 + j][lane] = u[j];
                }
            }
            __syncthreads();
            if (warp > w && first < n) {
#pragma unroll
                for (int j = 0; j < kGroup; ++j) {
                    const float uj = m.U[j0 + j][lane];
                    const float4 c = *reinterpret_cast<const float4*>(&m.M[j0 + j][first]);
                    u[0] -= c.x * uj;
                    u[1] -= c.y * uj;
                    u[2] -= c.z * uj;
                    u[3] -= c.w * uj;
                }
            }
        }

        // every warp needs all of U from here on
        float uc[kChunk];
#pragma unroll
        for (int i = 0; i < kChunk; ++i) uc[i] = i < n ? m.U[i][lane] : 0.f;
        if (first < n) {
#pragma unroll
            for (int i = 0; i < kChunk; ++i) {
                const float4 c = *reinterpret_cast<const float4*>(&m.R[i][first]);
                qs[0] += c.x * uc[i];
                qs[1] += c.y * uc[i];
                qs[2] += c.z * uc[i];
                qs[3] += c.w * uc[i];
            }
#pragma unroll
            for (int i = 0; i < kGroup; ++i)
                if (first + i < n && active) o[((t0 + first + i) * Hv + h) * Dv + iv] = from_f32<T>(qs[i]);
        }

        // the state after the chunk
        const float gn = m.G[n];
#pragma unroll
        for (int i = 0; i < kChunk; ++i) uc[i] *= i < n ? __expf(gn - m.G[i + 1]) * m.k_norm[i] : 0.f;
        const float all = __expf(gn);
        __syncthreads();
        for (int d = warp; d < Dk; d += kChunkWarps) {
            float x = all * m.S[d][lane];
#pragma unroll
            for (int i = 0; i < kChunk; i += kGroup) {
                float ki[kGroup];
                load_group(&m.K[d][i], ki);
#pragma unroll
                for (int c = 0; c < kGroup; ++c) x += ki[c] * uc[i + c];
            }
            m.S[d][lane] = x;
        }
        save(ckpt_slots[t0 + n - 1]);
        t0 += n;
    }
    __syncthreads();
    save(out_slots[b]);
}

inline bool is_row_strided_3d(const oi_tensor_t& t) {
    return t.stride[2] == 1 && t.stride[1] == t.shape[2] && t.stride[0] >= t.shape[1] * t.shape[2];
}

template <class T>
int32_t run_gated_delta_rule(const oi_tensor_t* in, oi_tensor_t* out, float scale, bool l2norm_qk,
                             cudaStream_t stream) {
    const oi_tensor_t &q = in[0], &k = in[1], &v = in[2], &g = in[3], &beta = in[4];
    const oi_tensor_t &cu = in[5], &lens = in[6], &in_slots = in[7], &out_slots = in[8], &ckpt_slots = in[9];
    const oi_tensor_t &o = out[0], &state = out[1];
    if (!dtypes_are(in, 3, DTypeOf<T>::value) || !dtypes_are(in + 3, 2, OI_DTYPE_F32) ||
        !dtypes_are(in + 5, 5, OI_DTYPE_I32) || o.dtype != DTypeOf<T>::value ||
        state.dtype != OI_DTYPE_F32)
        return OI_ERR_INVALID_ARG;
    if (q.ndim != 3 || k.ndim != 3 || v.ndim != 3 || g.ndim != 2 || beta.ndim != 2 ||
        cu.ndim != 1 || lens.ndim != 1 || in_slots.ndim != 1 || out_slots.ndim != 1 || ckpt_slots.ndim != 1 ||
        o.ndim != 3 || state.ndim != 4)
        return OI_ERR_INVALID_ARG;
    const int64_t rows = q.shape[0], Hk = q.shape[1], Dk = q.shape[2];
    const int64_t Hv = v.shape[1], Dv = v.shape[2], B = cu.shape[0] - 1;
    if (Hk == 0 || Hv % Hk != 0 || Dk > kMaxDk ||
        k.shape[0] != rows || k.shape[1] != Hk || k.shape[2] != Dk || v.shape[0] != rows ||
        g.shape[0] != rows || g.shape[1] != Hv || beta.shape[0] != rows || beta.shape[1] != Hv ||
        lens.shape[0] != B || in_slots.shape[0] != B || out_slots.shape[0] != B || ckpt_slots.shape[0] != rows ||
        o.shape[0] != rows || o.shape[1] != Hv || o.shape[2] != Dv || state.shape[1] != Hv ||
        state.shape[2] != Dk || state.shape[3] != Dv || !is_cache_part(state) ||
        !is_row_strided_3d(q) || !is_row_strided_3d(k) || !is_row_strided_3d(v) ||
        !is_contiguous(g) || !is_contiguous(beta) || !is_contiguous(cu) || !is_contiguous(lens) ||
        !is_contiguous(in_slots) || !is_contiguous(out_slots) || !is_contiguous(ckpt_slots) ||
        !is_contiguous(o))
        return OI_ERR_INVALID_ARG;

    if (B == 0 || Hv == 0 || Dv == 0) return OI_OK;
    const dim3 grid(static_cast<unsigned>((Dv + kTileV - 1) / kTileV), static_cast<unsigned>(Hv),
                    static_cast<unsigned>(B));
    // every sequence has at least one token: as many tokens as sequences is one each
    if constexpr (sizeof(T) == 2) {
        if (Dk == kChunkDk && rows > B) {
            gated_delta_rule_chunked_kernel<T><<<grid, kChunkThreads, 0, stream>>>(
                static_cast<const T*>(q.data), static_cast<const T*>(k.data), static_cast<const T*>(v.data),
                static_cast<const float*>(g.data), static_cast<const float*>(beta.data),
                static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(lens.data),
                static_cast<const int32_t*>(in_slots.data), static_cast<const int32_t*>(out_slots.data),
                static_cast<const int32_t*>(ckpt_slots.data), static_cast<T*>(o.data), static_cast<float*>(state.data),
                Hk, Hv, Dv, q.stride[0], k.stride[0], v.stride[0], state.shape[0], state.stride[0], scale, l2norm_qk);
            return launch_status();
        }
    }
    const size_t smem_bytes = static_cast<size_t>(Dk * (kTileV + 2)) * sizeof(float);
    gated_delta_rule_kernel<T><<<grid, kTileV, smem_bytes, stream>>>(
        static_cast<const T*>(q.data), static_cast<const T*>(k.data), static_cast<const T*>(v.data),
        static_cast<const float*>(g.data), static_cast<const float*>(beta.data),
        static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(in_slots.data),
        static_cast<const int32_t*>(out_slots.data), static_cast<const int32_t*>(ckpt_slots.data),
        static_cast<T*>(o.data), static_cast<float*>(state.data), Hk, Hv, Dk, Dv, q.stride[0],
        k.stride[0], v.stride[0], state.shape[0], state.stride[0], scale, l2norm_qk);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t,
                         void* stream) {
    if (n_in != 10 || n_out != 2 || attrs == nullptr || attrs_len != sizeof(oi::GatedDeltaRuleAttrs))
        return OI_ERR_INVALID_ARG;
    const auto& a = *static_cast<const oi::GatedDeltaRuleAttrs*>(attrs);
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_gated_delta_rule<decltype(t)>(in, out, a.scale, a.l2norm_qk != 0,
                                                     static_cast<cudaStream_t>(stream));
    });
}
