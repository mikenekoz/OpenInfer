// rope (f32, f16, bf16): partial NeoX rotary embedding with optional 3-axis mRoPE
//   inputs: q [T, Hq, D], k [T, Hk, D] (same float dtype, contiguous),
//           positions [T] or [3, T] (i32, contiguous)
//   outputs: q_out [T, Hq, D], k_out [T, Hk, D] (contiguous; may alias q / k in place)
//   attrs: RopeAttrs
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 128;

// Python declaration: oi.Attrs(theta=oi.f32, rotary_dim=oi.i32,
//                              mrope_section=oi.array(oi.i32, 3), mrope_interleaved=oi.i32)
struct RopeAttrs {
    float theta;
    int32_t rotary_dim;
    int32_t mrope_section[3];
    int32_t mrope_interleaved;
};

__device__ __forceinline__ int mrope_axis(int64_t j, int32_t s0, int32_t s1, int32_t s2,
                                          bool interleaved) {
    if (interleaved) {
        if (j % 3 == 1 && j < 3 * int64_t(s1)) return 1;
        if (j % 3 == 2 && j < 3 * int64_t(s2)) return 2;
        return 0;
    }
    if (j < s0) return 0;
    if (j < int64_t(s0) + s1) return 1;
    return 2;
}

// One block per (token, head) across q and k combined.
template <class T>
__global__ void rope_kernel(const T* q, const T* k, const int32_t* __restrict__ pos, T* q_out,
                            T* k_out, int64_t Hq, int64_t Hk, int64_t D, int64_t rotary_dim,
                            float theta, int32_t s0, int32_t s1, int32_t s2, bool interleaved,
                            int64_t pos_axis_stride) {
    const int64_t total_h = Hq + Hk;
    const int64_t idx = blockIdx.x;
    const int64_t t = idx / total_h;
    const int64_t head = idx % total_h;

    const T* in_row = (head < Hq) ? (q + (t * Hq + head) * D)
                                  : (k + (t * Hk + (head - Hq)) * D);
    T* out_row = (head < Hq) ? (q_out + (t * Hq + head) * D)
                             : (k_out + (t * Hk + (head - Hq)) * D);

    const int64_t half = rotary_dim / 2;
    for (int64_t j = threadIdx.x; j < half; j += blockDim.x) {
        const int axis = pos_axis_stride ? mrope_axis(j, s0, s1, s2, interleaved) : 0;
        const int32_t p = pos[axis * pos_axis_stride + t];
        const float inv_freq = static_cast<float>(
            pow(static_cast<double>(theta),
                -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim)));
        float s, c;
        sincosf(static_cast<float>(p) * inv_freq, &s, &c);
        const float x0 = to_f32(in_row[j]);
        const float x1 = to_f32(in_row[j + half]);
        out_row[j] = from_f32<T>(x0 * c - x1 * s);
        out_row[j + half] = from_f32<T>(x1 * c + x0 * s);
    }

    if (out_row != in_row) {
        for (int64_t d = rotary_dim + threadIdx.x; d < D; d += blockDim.x) {
            out_row[d] = in_row[d];
        }
    }
}

template <class T>
int32_t run_rope(const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out, int32_t n_out,
                 const void* attrs, size_t attrs_len, cudaStream_t stream) {
    if (n_in != 3 || n_out != 2 || attrs == nullptr || attrs_len != sizeof(RopeAttrs))
        return OI_ERR_INVALID_ARG;
    const auto& a = *static_cast<const RopeAttrs*>(attrs);
    const oi_tensor_t &q = in[0], &k = in[1], &pos = in[2];
    const oi_tensor_t &q_out = out[0], &k_out = out[1];
    if (!dtypes_are(in, 2, DTypeOf<T>::value) || pos.dtype != OI_DTYPE_I32 ||
        !dtypes_are(out, 2, DTypeOf<T>::value))
        return OI_ERR_INVALID_ARG;
    if (q.ndim != 3 || k.ndim != 3 || !same_shape(q, q_out) || !same_shape(k, k_out))
        return OI_ERR_INVALID_ARG;
    const int64_t T_len = q.shape[0], Hq = q.shape[1], D = q.shape[2], Hk = k.shape[1];
    if (T_len < 0 || Hq < 0 || Hk < 0 || D < 0 || k.shape[0] != T_len || k.shape[2] != D)
        return OI_ERR_INVALID_ARG;
    const bool pos_1d = pos.ndim == 1 && pos.shape[0] == T_len;
    const bool pos_3d = pos.ndim == 2 && pos.shape[0] == 3 && pos.shape[1] == T_len;
    if (!pos_1d && !pos_3d) return OI_ERR_INVALID_ARG;
    if (!is_contiguous(q) || !is_contiguous(k) || !is_contiguous(pos) || !is_contiguous(q_out) ||
        !is_contiguous(k_out))
        return OI_ERR_INVALID_ARG;
    if (a.theta <= 0.f || a.rotary_dim < 0 || (a.rotary_dim & 1) != 0 || a.rotary_dim > D)
        return OI_ERR_INVALID_ARG;
    const int64_t half = a.rotary_dim / 2;
    if (pos_3d && (a.mrope_section[0] < 0 || a.mrope_section[1] < 0 || a.mrope_section[2] < 0 ||
                   int64_t(a.mrope_section[0]) + a.mrope_section[1] + a.mrope_section[2] != half))
        return OI_ERR_INVALID_ARG;

    if (T_len == 0 || D == 0 || Hq + Hk == 0) return OI_OK;
    const unsigned blocks = static_cast<unsigned>(T_len * (Hq + Hk));
    rope_kernel<T><<<blocks, kThreads, 0, stream>>>(
        static_cast<const T*>(q.data), static_cast<const T*>(k.data),
        static_cast<const int32_t*>(pos.data), static_cast<T*>(q_out.data),
        static_cast<T*>(k_out.data), Hq, Hk, D, a.rotary_dim, a.theta, a.mrope_section[0],
        a.mrope_section[1], a.mrope_section[2], a.mrope_interleaved != 0, pos_3d ? T_len : 0);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t,
                         void* stream) {
    if (n_in < 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_rope<decltype(t)>(in, n_in, out, n_out, attrs, attrs_len,
                                         static_cast<cudaStream_t>(stream));
    });
}
