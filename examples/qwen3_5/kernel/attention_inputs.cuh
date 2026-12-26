#pragma once

#include "common.cuh"
#include "gemm.cuh"
#include "rmsnorm.cuh"
#include <math_constants.h>

namespace oi {
namespace {

struct AttentionSizes {
    int64_t rows, hidden, heads, kv_heads, dim;
    int64_t query_width, kv_width, projection_width;  // of a row: all queries; all keys; q, gate, k and v

    AttentionSizes(int64_t rows, int64_t hidden, int64_t heads, int64_t kv_heads, int64_t dim)
        : rows(rows), hidden(hidden), heads(heads), kv_heads(kv_heads), dim(dim), query_width(heads * dim),
          kv_width(kv_heads * dim), projection_width(2 * (heads + kv_heads) * dim) {}
};

struct RotaryEmbedding {
    int32_t dim, section[3];
    float theta;
    bool interleaved;
};

struct KvCache {
    bf16* keys;
    bf16* values;
    int64_t units, block, key_stride, value_stride;
};

// The frequency index selects an axis only for three-axis mRoPE.
__device__ __forceinline__ int mrope_axis(int64_t frequency, const RotaryEmbedding& rope, bool axes) {
    if (!axes) return 0;
    const int32_t s0 = rope.section[0], s1 = rope.section[1], s2 = rope.section[2];
    if (rope.interleaved) {
        if (frequency % 3 == 1 && frequency < 3 * int64_t(s1)) return 1;
        if (frequency % 3 == 2 && frequency < 3 * int64_t(s2)) return 2;
        return 0;
    }
    if (frequency < s0) return 0;
    return frequency < int64_t(s0) + s1 ? 1 : 2;
}

// Normalize one projected head and round it to bf16 before RoPE.
__device__ __forceinline__ float normalized_head_value(const bf16* x, const bf16* norm,
                                                        float inv_rms, int64_t d) {
    return to_f32(from_f32<bf16>(to_f32(x[d]) * inv_rms * (to_f32(norm[d]) + 1.f)));
}

// Rotate one pair with the same double-precision frequency calculation as the reference RoPE kernel.
__device__ __forceinline__ void rotate_pair(float x0, float x1, int64_t frequency, int32_t position,
                                             const RotaryEmbedding& rope, float& y0, float& y1) {
    const float inv_frequency = static_cast<float>(pow(static_cast<double>(rope.theta),
        -2.0 * static_cast<double>(frequency) / static_cast<double>(rope.dim)));
    float sn, cs;
    sincosf(static_cast<float>(position) * inv_frequency, &sn, &cs);
    y0 = x0 * cs - x1 * sn;
    y1 = x1 * cs + x0 * sn;
}

// A block handles one (row, head). Query-head blocks write q and gate and, for ring attention,
// initialize that query's empty softmax state. Key-head blocks normalize and rotate k, then write k/v
// to the cache slot. Padding slots never touch either cache.
__global__ void attention_inputs_kernel(const bf16* projected, const int32_t* positions,
                                        const int32_t* slots, bf16* q, bf16* gate, float* state,
                                        AttentionSizes sizes, RotaryEmbedding rope, KvCache cache,
                                        const bf16* q_norm, const bf16* k_norm, float eps,
                                        bool axes) {
    const int64_t row = blockIdx.x;
    const int64_t head = blockIdx.y;
    const bool query_head = head < sizes.heads;
    const int64_t head_index = query_head ? head : head - sizes.heads;
    const int64_t projection_base = query_head
        ? row * sizes.projection_width + head * 2 * sizes.dim
        : row * sizes.projection_width + 2 * sizes.query_width + head_index * sizes.dim;
    const bf16* x = projected + projection_base;
    const bf16* norm = query_head ? q_norm : k_norm;

    float sum = 0.f;
    for (int64_t d = threadIdx.x; d < sizes.dim; d += blockDim.x) {
        const float value = to_f32(x[d]);
        sum += value * value;
    }
    const float inv_rms = rsqrtf(block_sum(sum) / static_cast<float>(sizes.dim) + eps);

    const int32_t slot = slots[row];
    const bool valid_slot = !query_head && slot >= 0 && slot / cache.block < cache.units;
    const int64_t cache_base = valid_slot
        ? (slot / cache.block) * cache.key_stride + (slot % cache.block) * sizes.kv_width + head_index * sizes.dim
        : 0;
    const int64_t value_base =
        row * sizes.projection_width + 2 * sizes.query_width + sizes.kv_width + head_index * sizes.dim;
    const int64_t half = rope.dim / 2;

    if (query_head) {
        const int64_t gate_base = (row * sizes.heads + head_index) * sizes.dim;
        for (int64_t d = threadIdx.x; d < sizes.dim; d += blockDim.x) gate[gate_base + d] = x[sizes.dim + d];
    }

    for (int64_t d = threadIdx.x; d < sizes.dim; d += blockDim.x) {
        if (d < half) {
            const float x0 = normalized_head_value(x, norm, inv_rms, d);
            const float x1 = normalized_head_value(x, norm, inv_rms, half + d);
            const int axis = mrope_axis(d, rope, axes);
            const int32_t position = positions[axis * (axes ? sizes.rows : 0) + row];
            float y0, y1;
            rotate_pair(x0, x1, d, position, rope, y0, y1);
            if (query_head) {
                const int64_t base = (row * sizes.heads + head_index) * sizes.dim;
                q[base + d] = from_f32<bf16>(y0);
                q[base + half + d] = from_f32<bf16>(y1);
            } else if (valid_slot) {
                cache.keys[cache_base + d] = from_f32<bf16>(y0);
                cache.keys[cache_base + half + d] = from_f32<bf16>(y1);
            }
        } else if (d >= rope.dim) {
            const bf16 value = from_f32<bf16>(normalized_head_value(x, norm, inv_rms, d));
            if (query_head) q[(row * sizes.heads + head_index) * sizes.dim + d] = value;
            else if (valid_slot) cache.keys[cache_base + d] = value;
        }
        if (valid_slot) cache.values[(slot / cache.block) * cache.value_stride +
                                      (slot % cache.block) * sizes.kv_width + head_index * sizes.dim + d] =
                            projected[value_base + d];
    }

    if (state && query_head) {
        const int64_t width = sizes.dim + 2;
        float* row_state = state + (row * sizes.heads + head_index) * width;
        for (int64_t d = threadIdx.x; d < width; d += blockDim.x)
            row_state[d] = d == sizes.dim + 1 ? -CUDART_INF_F : 0.f;
    }
}

inline bool valid_attention_inputs(const oi_tensor_t& positions, const AttentionSizes& sizes,
                                   const RotaryEmbedding& rope) {
    if (sizes.heads % sizes.kv_heads || sizes.hidden % 64 || sizes.dim > 1024 || rope.theta <= 0.f ||
        rope.dim < 0 || rope.dim % 2 || rope.dim > sizes.dim) return false;
    const bool axes = positions.ndim == 2 && positions.shape[0] == 3;
    if (positions.ndim != 1 && !axes) return false;
    if (axes && (rope.section[0] < 0 || rope.section[1] < 0 || rope.section[2] < 0 ||
        int64_t(rope.section[0]) + rope.section[1] + rope.section[2] != rope.dim / 2)) return false;
    return true;
}

inline int32_t run_attention_inputs(const oi_tensor_t& h, const oi_tensor_t& positions,
                                    const oi_tensor_t& slots, const oi_tensor_t& norm_tensor,
                                    const oi_tensor_t& proj_tensor, const oi_tensor_t& q_norm_tensor,
                                    const oi_tensor_t& k_norm_tensor,
                                    bf16* q, bf16* gate, float* state, KvCache cache,
                                    AttentionSizes sizes, RotaryEmbedding rope, float eps,
                                    bf16* normalized, bf16* projected, cudaStream_t stream) {
    if (!valid_attention_inputs(positions, sizes, rope)) return OI_ERR_INVALID_ARG;
    if (!sizes.rows) return OI_OK;
    rmsnorm(data<bf16>(h), data<bf16>(norm_tensor), normalized, sizes.rows, sizes.hidden, eps, stream);
    gemm(normalized, data<bf16>(proj_tensor), projected, sizes.rows, sizes.projection_width, sizes.hidden, stream);
    const bool axes = positions.ndim == 2;
    attention_inputs_kernel<<<dim3(static_cast<unsigned>(sizes.rows),
        static_cast<unsigned>(sizes.heads + sizes.kv_heads)), 256, 0, stream>>>(
        projected, data<int32_t>(positions), data<int32_t>(slots), q, gate, state, sizes, rope, cache,
        data<bf16>(q_norm_tensor), data<bf16>(k_norm_tensor), eps, axes);
    return launch_status();
}

// Apply a layer's sigmoid gate to the attended values before its output projection.
__global__ void attention_gate_kernel(const bf16* values, const bf16* gate, bf16* output, int64_t elements) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) {
        const float g = to_f32(gate[i]);
        output[i] = from_f32<bf16>(to_f32(values[i]) / (1.f + __expf(-g)));
    }
}

inline int32_t launch_attention_gate(const bf16* values, const bf16* gate, bf16* output,
                                     int64_t elements, cudaStream_t stream) {
    if (!elements) return OI_OK;
    const unsigned blocks = static_cast<unsigned>((elements + 255) / 256);
    attention_gate_kernel<<<blocks, 256, 0, stream>>>(values, gate, output, elements);
    return launch_status();
}

inline oi_tensor_t tensor_view(const oi_tensor_t& prototype, void* ptr, int64_t d0, int64_t d1, int64_t d2) {
    oi_tensor_t view = prototype;
    view.data = ptr;
    view.ndim = 3;
    view.shape[0] = d0; view.shape[1] = d1; view.shape[2] = d2;
    view.stride[2] = 1; view.stride[1] = d2; view.stride[0] = d1 * d2;
    return view;
}

struct AttentionWorkspace {
    bf16 *projected, *normalized, *q, *gate, *attended, *gated;
    void* paged;
    size_t bytes, paged_bytes;

    AttentionWorkspace(void* memory, const AttentionSizes& sizes, bool full, size_t paged_bytes) {
        size_t at = 0;
        auto take = [&](size_t elements) -> bf16* {
            bf16* result = memory ? reinterpret_cast<bf16*>(static_cast<char*>(memory) + at) : nullptr;
            at += elements * sizeof(bf16);
            return result;
        };
        projected = take(size_t(sizes.rows) * sizes.projection_width);
        normalized = take(size_t(sizes.rows) * sizes.hidden);
        q = full ? take(size_t(sizes.rows) * sizes.query_width) : nullptr;
        gate = full ? take(size_t(sizes.rows) * sizes.query_width) : nullptr;
        attended = full ? take(size_t(sizes.rows) * sizes.query_width) : nullptr;
        gated = full ? take(size_t(sizes.rows) * sizes.query_width) : nullptr;
        at = (at + 255) & ~size_t{255};
        paged = memory ? static_cast<char*>(memory) + at : nullptr;
        this->paged_bytes = full ? paged_bytes : 0;
        bytes = at + this->paged_bytes;
    }
};

}  // namespace
}  // namespace oi
