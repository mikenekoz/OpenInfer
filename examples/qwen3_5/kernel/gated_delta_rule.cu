// gated_delta_rule (f32, f16, bf16): recurrent gated delta rule with per-sequence state
//   inputs: q [T, Hk, Dk], k [T, Hk, Dk], v [T, Hv, Dv] (same float dtype; row-strided),
//           g [T, Hv] (f32), beta [T, Hv] (f32),
//           cu_seqlens [B + 1], in_slots [B], out_slots [B], ckpt_slots [T] (i32)
//   outputs: o [T, Hv, Dv] (same float dtype), state [U, Hv, Dk, Dv] (f32; padded leading stride)
//   attrs: GatedDeltaRuleAttrs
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

inline bool is_row_strided_3d(const oi_tensor_t& t) {
    return t.stride[2] == 1 && t.stride[1] == t.shape[2] && t.stride[0] >= t.shape[1] * t.shape[2];
}

template <class T>
int32_t run_gated_delta_rule(const oi_tensor_t* in, oi_tensor_t* out, float scale, bool l2norm_qk,
                             cudaStream_t stream) {
    const oi_tensor_t &q = in[0], &k = in[1], &v = in[2], &g = in[3], &beta = in[4];
    const oi_tensor_t &cu = in[5], &in_slots = in[6], &out_slots = in[7], &ckpt_slots = in[8];
    const oi_tensor_t &o = out[0], &state = out[1];
    if (!dtypes_are(in, 3, DTypeOf<T>::value) || !dtypes_are(in + 3, 2, OI_DTYPE_F32) ||
        !dtypes_are(in + 5, 4, OI_DTYPE_I32) || o.dtype != DTypeOf<T>::value ||
        state.dtype != OI_DTYPE_F32)
        return OI_ERR_INVALID_ARG;
    if (q.ndim != 3 || k.ndim != 3 || v.ndim != 3 || g.ndim != 2 || beta.ndim != 2 ||
        cu.ndim != 1 || in_slots.ndim != 1 || out_slots.ndim != 1 || ckpt_slots.ndim != 1 ||
        o.ndim != 3 || state.ndim != 4)
        return OI_ERR_INVALID_ARG;
    const int64_t rows = q.shape[0], Hk = q.shape[1], Dk = q.shape[2];
    const int64_t Hv = v.shape[1], Dv = v.shape[2], B = cu.shape[0] - 1;
    if (Hk == 0 || Hv % Hk != 0 || Dk > kMaxDk ||
        k.shape[0] != rows || k.shape[1] != Hk || k.shape[2] != Dk || v.shape[0] != rows ||
        g.shape[0] != rows || g.shape[1] != Hv || beta.shape[0] != rows || beta.shape[1] != Hv ||
        in_slots.shape[0] != B || out_slots.shape[0] != B || ckpt_slots.shape[0] != rows ||
        o.shape[0] != rows || o.shape[1] != Hv || o.shape[2] != Dv || state.shape[1] != Hv ||
        state.shape[2] != Dk || state.shape[3] != Dv || !is_cache_part(state) ||
        !is_row_strided_3d(q) || !is_row_strided_3d(k) || !is_row_strided_3d(v) ||
        !is_contiguous(g) || !is_contiguous(beta) || !is_contiguous(cu) ||
        !is_contiguous(in_slots) || !is_contiguous(out_slots) || !is_contiguous(ckpt_slots) ||
        !is_contiguous(o))
        return OI_ERR_INVALID_ARG;

    if (B == 0 || Hv == 0 || Dv == 0) return OI_OK;
    const dim3 grid(static_cast<unsigned>((Dv + kTileV - 1) / kTileV), static_cast<unsigned>(Hv),
                    static_cast<unsigned>(B));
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
    if (n_in != 9 || n_out != 2 || attrs == nullptr || attrs_len != sizeof(oi::GatedDeltaRuleAttrs))
        return OI_ERR_INVALID_ARG;
    const auto& a = *static_cast<const oi::GatedDeltaRuleAttrs*>(attrs);
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_gated_delta_rule<decltype(t)>(in, out, a.scale, a.l2norm_qk != 0,
                                                     static_cast<cudaStream_t>(stream));
    });
}
