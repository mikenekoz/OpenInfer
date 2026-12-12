// gdn_conv (f32, f16, bf16): depthwise causal conv1d with per-sequence conv state
//   inputs: x [T, C], w [C, K] (same float dtype),
//           cu_seqlens [B + 1], in_slots [B], out_slots [B], ckpt_slots [T] (i32)
//   outputs: y [T, C], conv_state [U, K - 1, C] (same float dtype; padded leading stride)
//   attrs: GdnConvAttrs
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

// Python declaration: oi.Attrs(silu=oi.i32)
struct GdnConvAttrs {
    int32_t silu;
};

// One thread per (sequence, channel); reads all state before updating so in_slot == out_slot is safe.
template <class T>
__global__ void gdn_conv_kernel(const T* x, const T* w, const int32_t* cu_seqlens,
                                const int32_t* in_slots, const int32_t* out_slots,
                                const int32_t* ckpt_slots, T* y, T* conv_state, int64_t C,
                                int64_t K, int64_t units, int64_t state_stride, bool silu) {
    const int64_t state_len = K - 1;
    const int64_t b = blockIdx.y;
    const int64_t c = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (c >= C) return;

    const int64_t start = cu_seqlens[b];
    const int64_t end = cu_seqlens[b + 1];
    const int64_t seq_len = end - start;
    const int32_t in_slot = in_slots[b];
    const int32_t out_slot = out_slots[b];
    // Negative slots mean zero state / no write; slots >= units are never accessed.
    const bool read_in = in_slot >= 0 && in_slot < units;
    const bool write_out = out_slot >= 0 && out_slot < units;
    const T* state_in =
        read_in ? conv_state + static_cast<int64_t>(in_slot) * state_stride : nullptr;
    T* state_out =
        write_out ? conv_state + static_cast<int64_t>(out_slot) * state_stride : nullptr;
    const T* wc = w + c * K;

    for (int64_t i = 0; i < seq_len; ++i) {
        float acc = 0.f;
        for (int64_t k = 0; k < K; ++k) {
            const int64_t idx = i + k;
            const float sample = idx < state_len
                ? (read_in ? to_f32(state_in[idx * C + c]) : 0.f)
                : to_f32(x[(start + idx - state_len) * C + c]);
            acc += to_f32(wc[k]) * sample;
        }
        if (silu) acc = acc / (1.f + expf(-acc));
        y[(start + i) * C + c] = from_f32<T>(acc);

        const int32_t ckpt = ckpt_slots[start + i];
        if (ckpt >= 0 && ckpt < units) {
            T* state_ckpt = conv_state + static_cast<int64_t>(ckpt) * state_stride;
            const int64_t processed = i + 1;
            for (int64_t j = 0; j < state_len; ++j) {
                const int64_t src = processed + j;
                state_ckpt[j * C + c] = src < state_len
                    ? (read_in ? state_in[src * C + c] : from_f32<T>(0.f))
                    : x[(start + src - state_len) * C + c];
            }
        }
    }

    if (write_out) {
        // Forward j keeps src = seq_len + j >= j, preserving unread entries when in_slot == out_slot.
        for (int64_t j = 0; j < state_len; ++j) {
            const int64_t src = seq_len + j;
            state_out[j * C + c] = src < state_len
                ? (read_in ? state_in[src * C + c] : from_f32<T>(0.f))
                : x[(start + src - state_len) * C + c];
        }
    }
}

template <class T>
int32_t run_gdn_conv(const oi_tensor_t* in, oi_tensor_t* out, bool silu, cudaStream_t stream) {
    const oi_tensor_t &x = in[0], &w = in[1], &cu = in[2], &in_slots = in[3], &out_slots = in[4];
    const oi_tensor_t &ckpt_slots = in[5];
    const oi_tensor_t &y = out[0], &cs = out[1];
    if (!dtypes_are(in, 2, DTypeOf<T>::value) || !dtypes_are(in + 2, 4, OI_DTYPE_I32) ||
        !dtypes_are(out, 2, DTypeOf<T>::value))
        return OI_ERR_INVALID_ARG;
    if (x.ndim != 2 || w.ndim != 2 || cu.ndim != 1 || in_slots.ndim != 1 || out_slots.ndim != 1 ||
        ckpt_slots.ndim != 1 || y.ndim != 2 || cs.ndim != 3)
        return OI_ERR_INVALID_ARG;
    const int64_t rows = x.shape[0], C = x.shape[1], K = w.shape[1], B = cu.shape[0] - 1;
    if (K < 2 || w.shape[0] != C || y.shape[0] != rows || y.shape[1] != C || in_slots.shape[0] != B ||
        out_slots.shape[0] != B || ckpt_slots.shape[0] != rows || cs.shape[1] != K - 1 ||
        cs.shape[2] != C || !is_cache_part(cs) || !is_contiguous(x) || !is_contiguous(w) ||
        !is_contiguous(cu) || !is_contiguous(in_slots) || !is_contiguous(out_slots) ||
        !is_contiguous(ckpt_slots) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;

    if (B == 0 || C == 0) return OI_OK;
    const dim3 grid(static_cast<unsigned>((C + kThreads - 1) / kThreads), static_cast<unsigned>(B));
    gdn_conv_kernel<T><<<grid, kThreads, 0, stream>>>(
        static_cast<const T*>(x.data), static_cast<const T*>(w.data),
        static_cast<const int32_t*>(cu.data), static_cast<const int32_t*>(in_slots.data),
        static_cast<const int32_t*>(out_slots.data), static_cast<const int32_t*>(ckpt_slots.data),
        static_cast<T*>(y.data), static_cast<T*>(cs.data), C, K, cs.shape[0], cs.stride[0], silu);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void*, size_t,
                         void* stream) {
    if (n_in != 6 || n_out != 2 || attrs == nullptr || attrs_len != sizeof(oi::GdnConvAttrs))
        return OI_ERR_INVALID_ARG;
    const bool silu = static_cast<const oi::GdnConvAttrs*>(attrs)->silu != 0;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_gdn_conv<decltype(t)>(in, out, silu, static_cast<cudaStream_t>(stream));
    });
}
