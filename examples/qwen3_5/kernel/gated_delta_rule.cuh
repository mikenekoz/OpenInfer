// Recurrent gated delta rule with per-sequence state
//
// The rule, for one v-head: S' = a_t S, u_t = beta_t (v_t - k_t^T S'), S = S' + k_t u_t,
// o_t = q_t^T S, with a_t = exp(g_t). Two kernels compute it:
// - one token at a time, for steps of one token per sequence (decode);
// - kChunk tokens at a time. With A_t = a_1 ... a_t within the chunk and S_0 the state before it,
//       S_t = A_t S_0 + sum_{i <= t} (A_t / A_i) k_i u_i,
//   so the u of a chunk solve a unit lower triangular system,
//       u_t + beta_t sum_{i < t} (A_t / A_i) (k_t . k_i) u_i = beta_t (v_t - A_t k_t^T S_0),
//   and everything else is matrix products. Same work, but it runs in parallel. Rounding differs
//   from the first kernel's, by a few units in the last place of f32.
// Chunks begin at multiples of kChunk of the sequence, wherever a step begins: splitting a prompt
// at such a position, or resuming there, changes nothing in the result.
#pragma once

#include "common.cuh"

namespace oi {
namespace {

constexpr int Dk = 128, Dv = 128;
constexpr int kTileV = 32;
constexpr float kL2Eps = 1e-6f;

struct DeltaStep {
    const int32_t *offsets, *seq_lens, *in_slots, *out_slots, *ckpt_slots;
    int units;

    __device__ bool valid(int slot) const { return slot >= 0 && slot < units; }
};

// q, k, v and a are column slices of the projection, P elements between rows.
// Each group of Hv / Hk value heads shares a query and a key.
struct DeltaRule {
    int Hk, Hv, P;
    int64_t state_stride;
    const bf16 *q, *k, *v, *a;
    const float *a_log, *dt_bias;
    bf16* o;
    float* state;

    __device__ float* unit(int slot, int h) const {
        return state + int64_t(slot) * state_stride + int64_t(h) * Dk * Dv;
    }

    // Log decay and write strength of value head h. The b columns immediately follow a.
    __device__ void gates(int t, int h, float& g, float& beta) const {
        const bf16* row = a + t * P + h;
        float x = to_f32(row[0]) + dt_bias[h];
        float softplus = x > 0.f ? x + log1pf(expf(-x)) : log1pf(expf(x));
        g = -expf(a_log[h]) * softplus;
        beta = 1.f / (1.f + expf(-to_f32(row[Hv])));
    }
};

// Decay the state, correct its prediction of v, then read the updated state with q.
// One warp per (sequence, v-head, 32-column Dv tile). Each lane owns one column of S.
__global__ void gated_delta_rule_kernel(DeltaRule p, DeltaStep step) {
    const int b = blockIdx.z, h = blockIdx.y, hk = h / (p.Hv / p.Hk);
    const int lane = threadIdx.x, iv = blockIdx.x * kTileV + lane;
    const int begin = step.offsets[b], end = step.offsets[b + 1];
    if (begin == end) return;

    extern __shared__ float shared[];
    float* q = shared;
    float* k = q + Dk;
    float* S = k + Dk;
    const int in = step.in_slots[b];
    const float* from = step.valid(in) ? p.unit(in, h) : nullptr;
#pragma unroll
    for (int d = 0; d < Dk; ++d) S[d * kTileV + lane] = from ? from[d * Dv + iv] : 0.f;
    const auto save = [&](int slot) {
        if (!step.valid(slot)) return;
        float* to = p.unit(slot, h);
#pragma unroll
        for (int d = 0; d < Dk; ++d) to[d * Dv + iv] = S[d * kTileV + lane];
    };

    for (int t = begin; t < end; ++t) {
        // Read the checkpoint slot before the token work so its load can overlap.
        const int ckpt = step.ckpt_slots[t];
        float g = 0.f, beta = 0.f;
        if (lane == 0) p.gates(t, h, g, beta);
        g = __shfl_sync(0xffffffffu, g, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        const float decay = expf(g);
        const float vt = to_f32(p.v[t * p.P + h * Dv + iv]);

        float q_ss = 0.f, k_ss = 0.f;
        for (int d = lane; d < Dk; d += 32) {
            const int i = t * p.P + hk * Dk + d;
            const float qv = to_f32(p.q[i]), kv = to_f32(p.k[i]);
            q[d] = qv;
            k[d] = kv;
            q_ss += qv * qv;
            k_ss += kv * kv;
        }
        const float q_scale = rsqrtf(warp_sum(q_ss) + kL2Eps) * (1.f / sqrtf(float(Dk)));
        const float k_scale = rsqrtf(warp_sum(k_ss) + kL2Eps);
        for (int d = lane; d < Dk; d += 32) {
            q[d] *= q_scale;
            k[d] *= k_scale;
        }
        __syncwarp();

        float kv_mem = 0.f;
#pragma unroll
        for (int d = 0; d < Dk; ++d) {
            S[d * kTileV + lane] *= decay;
            kv_mem += S[d * kTileV + lane] * k[d];
        }
        const float u = (vt - kv_mem) * beta;

        float out_val = 0.f;
#pragma unroll
        for (int d = 0; d < Dk; ++d) {
            S[d * kTileV + lane] += k[d] * u;
            out_val += S[d * kTileV + lane] * q[d];
        }
        p.o[(t * p.Hv + h) * Dv + iv] = from_f32<bf16>(out_val);
        save(ckpt);
        __syncwarp();
    }
    save(step.out_slots[b]);
}

constexpr int kChunk = 32;
constexpr int kGroup = 4;                          // tokens a warp works on at a time
constexpr int kChunkWarps = kChunk / kGroup;
constexpr int kChunkThreads = 32 * kChunkWarps;

// Shared memory of a chunked block: within the 48 KiB every device allows. Its bandwidth is what
// limits the kernel, so what several products need is loaded once and kept in registers.
// Matrices over tokens are [d][token]: the values of a warp's kGroup tokens are one load, and
// lanes that take one token each read different banks.
struct ChunkMem {
    float S[Dk][kTileV];
    __align__(8) bf16 K[Dk][kChunk], Q[Dk][kChunk];  // as given
    float U[kChunk][kTileV];
    __align__(16) float M[kChunk][kChunk];     // [column][row] of the system, below the diagonal
    __align__(16) float R[kChunk][kChunk];     // [i][t]: weight of u_i in o_t
    float k_norm[kChunk], q_norm[kChunk], beta[kChunk];
    float G[kChunk + 1];                       // G[i]: sum of g over the chunk's first i tokens
    int32_t n;                                 // tokens of this chunk
};

// kGroup bf16 values, as f32
__device__ __forceinline__ void load_group(const bf16* p, float x[kGroup]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const bf16* v = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
    for (int i = 0; i < kGroup; ++i) x[i] = to_f32(v[i]);
}

// The chunk's n tokens into columns of `to`, and their norms' inverses; the other columns, which
// products run over too, are zero. One token per warp at a time.
__device__ __forceinline__ void load_tokens(const bf16* rows, int stride, int n, bf16 (*to)[kChunk], float* norm) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = warp; i < kChunk; i += kChunkWarps) {
        float sq = 0.f;
        for (int d = lane; d < Dk; d += 32) {
            const bf16 x = i < n ? rows[i * stride + d] : from_f32<bf16>(0.f);
            to[d][i] = x;
            sq += to_f32(x) * to_f32(x);
        }
        const float r = rsqrtf(warp_sum(sq) + kL2Eps);
        if (lane == 0) norm[i] = r;
    }
}

// Solve for all the updates u of a chunk, then form its outputs and advance S.
// One block per (sequence, v-head, 32-column Dv tile). For what is computed per token, warp w has
// tokens kGroup w ... kGroup w + kGroup - 1, and a lane one column of the tile, or one earlier token.
__global__ void gated_delta_rule_chunked_kernel(DeltaRule p, DeltaStep step) {
    __shared__ ChunkMem m;
    static_assert(sizeof(ChunkMem) <= 48 * 1024);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, first = warp * kGroup;
    const int b = blockIdx.z, h = blockIdx.y, hk = h / (p.Hv / p.Hk);
    const int iv = blockIdx.x * kTileV + lane;
    const int begin = step.offsets[b], end = step.offsets[b + 1];
    if (begin == end) return;
    // Position in the sequence of token t is t + shift. seq_lens includes this step.
    const int shift = step.seq_lens[b] - end;
    const float scale = 1.f / sqrtf(float(Dk));

    const int in = step.in_slots[b];
    const float* from = step.valid(in) ? p.unit(in, h) : nullptr;
    for (int d = warp; d < Dk; d += kChunkWarps) m.S[d][lane] = from ? from[d * Dv + iv] : 0.f;
    const auto save = [&](int slot) {
        if (!step.valid(slot)) return;
        float* to = p.unit(slot, h);
        for (int d = warp; d < Dk; d += kChunkWarps) to[d * Dv + iv] = m.S[d][lane];
    };

    for (int t0 = begin; t0 < end;) {
        // The chunk ends at a multiple of kChunk, or a token after which the state is wanted.
        const int left = kChunk - (t0 + shift) % kChunk;
        const int most = min(end - t0, left);
        __syncthreads();
        if (warp == 0) {
            const bool stop = lane < most && step.ckpt_slots[t0 + lane] >= 0;
            const uint32_t stops = __ballot_sync(0xffffffffu, stop);
            const int n = stops ? __ffs(stops) : most;
            // Evaluate gates in parallel but add log decays in token order.
            if (lane < n) p.gates(t0 + lane, h, m.G[lane + 1], m.beta[lane]);
            __syncwarp();
            if (lane == 0) {
                m.n = n;
                m.G[0] = 0.f;
                for (int i = 0; i < n; ++i) m.G[i + 1] += m.G[i];
            }
        }
        load_tokens(p.k + t0 * p.P + hk * Dk, p.P, most, m.K, m.k_norm);
        load_tokens(p.q + t0 * p.P + hk * Dk, p.P, most, m.Q, m.q_norm);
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
            const float bt = m.beta[t], a = __expf(m.G[t + 1]), kt = m.k_norm[t];
            const float vt = to_f32(p.v[(t0 + t) * p.P + h * Dv + iv]);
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
                if (first + i < n) p.o[((t0 + first + i) * p.Hv + h) * Dv + iv] = from_f32<bf16>(qs[i]);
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
        save(step.ckpt_slots[t0 + n - 1]);
        t0 += n;
    }
    __syncthreads();
    save(step.out_slots[b]);
}

}  // namespace
}  // namespace oi
