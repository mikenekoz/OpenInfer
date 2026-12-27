// Self-contained device, RoPE, KV sharding and NCCL helpers for the Pass-Q example.
// Every rank owns historical positions p where ((batch_id + p) % size + size) % size == rank,
// so every `size` consecutive positions give one KV entry to each rank and historical KV never moves.
#pragma once

#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "openinfer/kernel_abi.h"

namespace pass_q {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float to_f32(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 from_f32(float x) { return __float2bfloat16_rn(x); }

template <class T>
inline T* data(const oi_tensor_t& t) {
    return static_cast<T*>(t.data);
}

inline int32_t launch_status() {
    return cudaGetLastError() == cudaSuccess ? OI_OK : OI_ERR_CUDA;
}

__host__ __device__ inline int32_t mod_pos(int64_t a, int32_t m) {
    const int64_t r = a % m;
    return static_cast<int32_t>(r < 0 ? r + m : r);
}

// Owner rank for a request with stable `batch_id` at sequence position `pos`.
// When prompt length is a multiple of `size`, `pos = prompt_len + decode_step` yields
// `(batch_id + decode_step) % size == (batch_id + pos) % size`.
__host__ __device__ inline int32_t owner_of(int32_t batch_id, int32_t pos, int32_t size) {
    return mod_pos(static_cast<int64_t>(batch_id) + static_cast<int64_t>(pos), size);
}

// Sequence position of the `k`-th local KV entry stored on `rank` for request `batch_id`.
__host__ __device__ inline int64_t local_kv_pos(int64_t k, int32_t rank, int32_t batch_id, int32_t size) {
    return k * size + mod_pos(static_cast<int64_t>(rank) - static_cast<int64_t>(batch_id), size);
}

// Convert Engine logical paged write slot (page_size = size * block) to this rank's local slot (page_size = block).
__host__ __device__ inline int32_t local_write_slot(int32_t slot, int32_t size, int32_t block) {
    if (slot < 0) return -1;
    const int32_t period = size * block;
    const int32_t unit = slot / period;
    const int32_t in_group = (slot % period) / size;
    return unit * block + in_group;
}

// Half-split RoPE: rotates (x[i], x[i + dim/2]) at sequence position `pos`.
__device__ __forceinline__ void apply_rope_pair(float& x0, float& x1, int32_t pos, int32_t i, int32_t dim, float theta) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
    const float freq = static_cast<float>(pos) / powf(theta, exponent);
    const float c = cosf(freq), s = sinf(freq);
    const float r0 = x0 * c - x1 * s;
    const float r1 = x1 * c + x0 * s;
    x0 = r0;
    x1 = r1;
}

}  // namespace pass_q
