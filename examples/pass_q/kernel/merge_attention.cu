// Merge R partial BF16 attention outputs using FP32 log-sum-exp weights:
//   w_r = exp(lse_r - logsumexp(lse)),  merged = bf16(sum_r w_r * float(outputs_r)).
#include "common.cuh"

OI_OP("bf16 outputs[R, M, H, D], f32 lses[R, M, H] -> bf16 merged[M, H, D]")

namespace {

__global__ void merge_kernel(const pass_q::bf16* outputs, const float* lses, pass_q::bf16* merged, int32_t ranks,
                             int32_t slots, int32_t heads, int32_t dim) {
    using namespace pass_q;
    const int32_t idx = blockIdx.x;
    const int64_t mh_stride = static_cast<int64_t>(slots) * heads;

    float max_l = -INFINITY;
    for (int32_t r = 0; r < ranks; ++r) {
        const float l = lses[r * mh_stride + idx];
        if (l > max_l) max_l = l;
    }
    if (max_l == -INFINITY) {  // padding
        for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
            merged[idx * dim + d] = from_f32(0.f);
        }
        return;
    }

    float denom = 0.f;
    for (int32_t r = 0; r < ranks; ++r) {
        const float l = lses[r * mh_stride + idx];
        denom += expf(l - max_l);
    }

    for (int32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.f;
        for (int32_t r = 0; r < ranks; ++r) {
            const float l = lses[r * mh_stride + idx];
            const float w = expf(l - max_l);
            acc += w * to_f32(outputs[(r * mh_stride + idx) * dim + d]);
        }
        merged[idx * dim + d] = from_f32(acc / denom);
    }
}

}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void*, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const int32_t ranks = static_cast<int32_t>(in[0].shape[0]);
    const int32_t slots = static_cast<int32_t>(in[0].shape[1]);
    const int32_t heads = static_cast<int32_t>(in[0].shape[2]);
    const int32_t dim = static_cast<int32_t>(in[0].shape[3]);
    if (slots * heads == 0) return OI_OK;
    merge_kernel<<<static_cast<unsigned>(slots * heads), 32, 0, static_cast<cudaStream_t>(stream)>>>(
        data<bf16>(in[0]), data<float>(in[1]), data<bf16>(out[0]), ranks, slots, heads, dim);
    return launch_status();
}
