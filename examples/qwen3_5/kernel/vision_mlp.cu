// The second half of a vision block: x = layernorm(h); y = gelu(x fc1^T + fc1_bias) fc2^T + fc2_bias + h, with
// the tanh approximation of gelu
#include "common.cuh"
#include "gemm.cuh"
#include "vision.cuh"

OI_OP("bf16 h[N, H], bf16 norm[H], bf16 norm_bias[H], bf16 fc1[I, H], bf16 fc1_bias[I],"
      "bf16 fc2[H, I], bf16 fc2_bias[H]"
      " -> bf16 y[N, H] over h")
OI_ATTRS {
    float eps;
};

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void*, size_t) {
    return (oi::numel(in[0]) + in[0].shape[0] * in[4].shape[0]) * sizeof(oi::bf16);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    int N = in[0].shape[0], H = in[0].shape[1], I = in[4].shape[0];
    if (H % 64 || I % 64) return OI_ERR_INVALID_ARG;
    if (!N) return OI_OK;

    auto s = static_cast<cudaStream_t>(stream);
    const bf16* h = data<bf16>(in[0]);
    bf16* x = static_cast<bf16*>(workspace);
    bf16* act = x + N * H;

    layer_norm<<<N, 256, 0, s>>>(h, data<bf16>(in[1]), data<bf16>(in[2]), x, H, a.eps);
    gemm(x, data<bf16>(in[3]), act, N, I, H, s, nullptr, data<bf16>(in[4]));
    gelu<<<(N * I + 255) / 256, 256, 0, s>>>(act, N * I, false);
    gemm(act, data<bf16>(in[5]), data<bf16>(out[0]), N, H, I, s, h, data<bf16>(in[6]));
    return launch_status();
}
