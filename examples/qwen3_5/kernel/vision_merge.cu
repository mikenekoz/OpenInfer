// The `per_item` patches of an item become one vector of the text model's size: x = layernorm(h), per patch;
// then with an item's patches side by side, y = gelu(x fc1^T + fc1_bias) fc2^T + fc2_bias, with the exact gelu (erf)
#include "common.cuh"
#include "gemm.cuh"
#include "vision.cuh"

OI_OP("bf16 h[N, H], bf16 norm[H], bf16 norm_bias[H], bf16 fc1[M, H * per_item], bf16 fc1_bias[M], bf16 fc2[O, M],"
      "bf16 fc2_bias[O] -> bf16 y[N / per_item, O]")
OI_ATTRS {
    int32_t per_item;
    float eps;
};

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void* attrs, size_t) {
    int per_item = static_cast<const oi_attrs*>(attrs)->per_item;
    if (per_item < 1) return 0;
    return (oi::numel(in[0]) + in[0].shape[0] / per_item * in[4].shape[0]) * sizeof(oi::bf16);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    int N = in[0].shape[0], H = in[0].shape[1], M = in[4].shape[0], O = in[6].shape[0];
    int K = H * a.per_item;
    if (a.per_item < 1 || K % 64 || M % 64 || O % 16) return OI_ERR_INVALID_ARG;
    if (!N) return OI_OK;

    auto s = static_cast<cudaStream_t>(stream);
    bf16* x = static_cast<bf16*>(workspace);
    bf16* act = x + N * H;
    int items = N / a.per_item;

    // Patches of an item are consecutive, so the normalized [N, H] is already [items, K].
    layer_norm<<<N, 256, 0, s>>>(data<bf16>(in[0]), data<bf16>(in[1]), data<bf16>(in[2]), x, H, a.eps);
    gemm(x, data<bf16>(in[3]), act, items, M, K, s, nullptr, data<bf16>(in[4]));
    gelu<<<(items * M + 255) / 256, 256, 0, s>>>(act, items * M, true);
    gemm(act, data<bf16>(in[5]), data<bf16>(out[0]), items, O, M, s, nullptr, data<bf16>(in[6]));
    return launch_status();
}
