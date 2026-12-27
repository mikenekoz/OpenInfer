// On the owner rank only: RMSNorm(h), QKV projection, RoPE on Q and K, and one local KV cache append.
// Also records `kv_writes[0]` (number of KV slots written on this rank during this step) for verification.
#include "common.cuh"

OI_OP("bf16 h[M, H], bf16 norm[H], bf16 qkv_proj[(heads + 2 * kv_heads) * head_dim, H], i32 positions[N],"
      "i32 write_slots[N], i32 owned_t[M]"
      " -> bf16 q[M, heads, head_dim], i32 kv_writes[1], cache bf16 k[block, kv_heads, head_dim],"
      "cache bf16 v[block, kv_heads, head_dim]")
OI_ATTRS {
    int32_t heads, kv_heads, head_dim, block, size;
    float eps, theta;
};

namespace {

constexpr int kMaxHidden = 512;
constexpr int kMaxQkv = 1024;

__global__ void zero_i32(int32_t* x) { *x = 0; }

__global__ void qkv_rope_append_kernel(const pass_q::bf16* h, const pass_q::bf16* norm, const pass_q::bf16* qkv_proj,
                                       const int32_t* positions, const int32_t* write_slots, const int32_t* owned_t,
                                       pass_q::bf16* q_out, int32_t* kv_writes, pass_q::bf16* k_cache,
                                       pass_q::bf16* v_cache, int32_t hidden, int32_t heads, int32_t kv_heads,
                                       int32_t dim, int32_t block, int32_t size, int64_t k_unit_stride,
                                       int64_t v_unit_stride, float eps, float theta) {
    using namespace pass_q;
    __shared__ float normed[kMaxHidden];
    __shared__ float proj[kMaxQkv];
    __shared__ float sq_sum;

    const int32_t m = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t q_width = heads * dim;
    const int32_t kv_width = kv_heads * dim;
    const int32_t total_qkv = q_width + 2 * kv_width;
    const int32_t t = owned_t[m];

    if (t < 0) {
        for (int32_t i = tid; i < q_width; i += blockDim.x) {
            q_out[m * q_width + i] = from_f32(0.f);
        }
        return;
    }

    if (tid == 0) {
        float ss = 0.f;
        for (int32_t d = 0; d < hidden; ++d) {
            const float v = to_f32(h[m * hidden + d]);
            ss += v * v;
        }
        sq_sum = rsqrtf(ss / static_cast<float>(hidden) + eps);
    }
    __syncthreads();

    for (int32_t d = tid; d < hidden; d += blockDim.x) {
        normed[d] = to_f32(h[m * hidden + d]) * sq_sum * to_f32(norm[d]);
    }
    __syncthreads();

    for (int32_t row = tid; row < total_qkv; row += blockDim.x) {
        float acc = 0.f;
        const bf16* w = qkv_proj + row * hidden;
        for (int32_t d = 0; d < hidden; ++d) {
            acc += normed[d] * to_f32(w[d]);
        }
        proj[row] = acc;
    }
    __syncthreads();

    const int32_t pos = positions[t];
    const int32_t half = dim / 2;

    // Apply RoPE to Q and K in shared memory.
    for (int32_t idx = tid; idx < heads * half; idx += blockDim.x) {
        const int32_t head = idx / half, i = idx % half;
        float& x0 = proj[head * dim + i];
        float& x1 = proj[head * dim + half + i];
        apply_rope_pair(x0, x1, pos, i, dim, theta);
    }
    for (int32_t idx = tid; idx < kv_heads * half; idx += blockDim.x) {
        const int32_t head = idx / half, i = idx % half;
        float& x0 = proj[q_width + head * dim + i];
        float& x1 = proj[q_width + head * dim + half + i];
        apply_rope_pair(x0, x1, pos, i, dim, theta);
    }
    __syncthreads();

    for (int32_t i = tid; i < q_width; i += blockDim.x) {
        q_out[m * q_width + i] = from_f32(proj[i]);
    }

    const int32_t local_slot = local_write_slot(write_slots[t], size, block);
    if (local_slot >= 0) {
        const int64_t unit = local_slot / block;
        const int64_t in_unit = local_slot % block;
        bf16* k_dst = k_cache + unit * k_unit_stride + in_unit * kv_width;
        bf16* v_dst = v_cache + unit * v_unit_stride + in_unit * kv_width;
        for (int32_t i = tid; i < kv_width; i += blockDim.x) {
            k_dst[i] = from_f32(proj[q_width + i]);
            v_dst[i] = from_f32(proj[q_width + kv_width + i]);
        }
        if (tid == 0) {
            atomicAdd(kv_writes, 1);
        }
    }
}

}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace pass_q;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const int32_t slots = static_cast<int32_t>(in[0].shape[0]);
    const int32_t hidden = static_cast<int32_t>(in[0].shape[1]);
    const int32_t total_qkv = (a.heads + 2 * a.kv_heads) * a.head_dim;
    if (hidden > kMaxHidden || total_qkv > kMaxQkv || a.head_dim % 2 != 0 || a.block <= 0 || a.size <= 0)
        return OI_ERR_INVALID_ARG;
    const auto s = static_cast<cudaStream_t>(stream);
    zero_i32<<<1, 1, 0, s>>>(data<int32_t>(out[1]));
    if (slots == 0) return launch_status();
    qkv_rope_append_kernel<<<static_cast<unsigned>(slots), 128, 0, s>>>(
        data<bf16>(in[0]), data<bf16>(in[1]), data<bf16>(in[2]), data<int32_t>(in[3]), data<int32_t>(in[4]),
        data<int32_t>(in[5]), data<bf16>(out[0]), data<int32_t>(out[1]), data<bf16>(out[2]), data<bf16>(out[3]),
        hidden, a.heads, a.kv_heads, a.head_dim, a.block, a.size, out[2].stride[0], out[3].stride[0], a.eps, a.theta);
    return launch_status();
}
