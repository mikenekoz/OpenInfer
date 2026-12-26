// What a layer makes of what its queries have seen: y = (r * sigmoid(gate)) o^T + h. `states` are one or more, one
// after another in a row, that saw different keys (see attend.cu); r is what they come to together, zero for a
// query that has seen no key.
#include "../../qwen3_5/kernel/common.cuh"
#include "../../qwen3_5/kernel/gemm.cuh"
#include "../../qwen3_5/kernel/attention_inputs.cuh"
#include <math_constants.h>

OI_OP("bf16 h[N, H], f32 states[N, heads, W], bf16 gate[N, heads, D], bf16 o[H, heads * D] -> bf16 y[N, H] over h")

namespace oi {
namespace {

// Merge each rank's softmax state into one attended value for every query and head.
__global__ void combine_states_kernel(const float* states, bf16* attended, int64_t parts, int64_t heads, int64_t dim) {
    const int64_t query = blockIdx.x;  // a row's head
    const int64_t width = dim + 2;
    const float* s = states + query * parts * width;
    // each state's sums are relative to its own largest score: bring them to the largest of all
    float best = -CUDART_INF_F;
    for (int64_t p = 0; p < parts; ++p) best = fmaxf(best, s[p * width + dim + 1]);
    const auto weight = [&](int64_t p) {
        const float largest = s[p * width + dim + 1];
        return largest == -CUDART_INF_F ? 0.f : expf(largest - best);
    };
    float total = 0.f;
    for (int64_t p = 0; p < parts; ++p) total += weight(p) * s[p * width + dim];
    for (int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float value = 0.f;
        for (int64_t p = 0; p < parts; ++p) value += weight(p) * s[p * width + d];
        attended[query * dim + d] = from_f32<bf16>(total > 0.f ? value / total : 0.f);
    }
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void*, size_t) {
    const int64_t elements = in[0].shape[0] * in[2].shape[1] * in[2].shape[2];
    return size_t(elements) * 2 * sizeof(oi::bf16);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const int64_t rows = in[0].shape[0], hidden = in[0].shape[1];
    const int64_t heads = in[1].shape[1], dim = in[2].shape[2];
    const int64_t elements = rows * heads * dim;
    const int64_t parts = in[1].shape[2] / (dim + 2);
    if (in[1].shape[2] % (dim + 2) || hidden % 64 || heads * dim % 64) return OI_ERR_INVALID_ARG;
    if (!rows) return OI_OK;
    bf16* attended = static_cast<bf16*>(workspace);
    bf16* gated = attended + elements;
    auto s = static_cast<cudaStream_t>(stream);
    combine_states_kernel<<<static_cast<unsigned>(rows * heads), 128, 0, s>>>(
        data<float>(in[1]), attended, parts, heads, dim);
    const int32_t gate_status = launch_attention_gate(attended, data<bf16>(in[2]), gated, elements, s);
    if (gate_status != OI_OK) return gate_status;
    gemm(gated, data<bf16>(in[3]), data<bf16>(out[0]), rows, hidden, heads * dim, s, data<bf16>(in[0]));
    return launch_status();
}
