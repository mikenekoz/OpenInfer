#pragma once

#include "common.cuh"

namespace oi {
namespace {

// Qwen stores the scale minus one. For the head, gather just the rows that need logits.
__global__ void rmsnorm_kernel(const bf16* h, const bf16* weight, bf16* x, int H, float eps, const int32_t* rows) {
    int row = rows ? rows[blockIdx.x] : blockIdx.x;
    x += blockIdx.x * H;
    if (row < 0) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) x[i] = from_f32<bf16>(0.f);
        return;
    }
    h += row * H;
    float sum = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = to_f32(h[i]);
        sum += v * v;
    }
    float inv = rsqrtf(block_sum(sum) / H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        x[i] = from_f32<bf16>(to_f32(h[i]) * inv * (to_f32(weight[i]) + 1.f));
    }
}

void rmsnorm(const bf16* h, const bf16* weight, bf16* x, int M, int H, float eps, cudaStream_t stream,
             const int32_t* rows = nullptr) {
    rmsnorm_kernel<<<M, 256, 0, stream>>>(h, weight, x, H, eps, rows);
}

}  // namespace
}  // namespace oi
