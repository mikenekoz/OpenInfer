#pragma once

#include "common.cuh"

namespace oi {
namespace {

// Offsets count items. The patch belongs to the last image that starts at or before its item.
__device__ int image_of(int item, const int32_t* offsets, int images) {
    int lo = 0, hi = images;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (offsets[mid] <= item) lo = mid; else hi = mid;
    }
    return lo;
}

// Normalize one patch per block, even in the merger. Take the variance around the mean in a second pass.
__global__ void layer_norm(const bf16* h, const bf16* weight, const bf16* bias, bf16* x, int H, float eps) {
    h += blockIdx.x * H;
    x += blockIdx.x * H;
    float sum = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) sum += to_f32(h[i]);
    float mean = block_sum(sum) / H;
    float sq = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float d = to_f32(h[i]) - mean;
        sq += d * d;
    }
    float inv = rsqrtf(block_sum(sq) / H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        x[i] = from_f32<bf16>((to_f32(h[i]) - mean) * inv * to_f32(weight[i]) + to_f32(bias[i]));
    }
}

// Activate the first projection in place, after the product and bias have rounded together to bf16.
// The merger uses the exact GELU, the blocks its tanh approximation.
__global__ void gelu(bf16* act, int n, bool exact) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = to_f32(act[i]);
    float f = exact ? erff(v * 0.7071067812f) : tanhf(0.7978845608f * (v + 0.044715f * v * v * v));
    act[i] = from_f32<bf16>(0.5f * v * (1.f + f));
}

}  // namespace
}  // namespace oi
