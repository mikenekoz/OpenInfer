// mlp (bf16): whole SwiGLU MLP layer for Qwen3
//   inputs:  x [T, H] (bf16; stride[1] == 1, stride[0] >= H and % 8 == 0 when T > 1),
//            w_gate_up [2*I, H] (bf16; contiguous; gate rows 0..I, then up rows I..2*I),
//            w_down [H, I] (bf16; contiguous)
//   outputs: y [T, H] (bf16; contiguous)
//   attrs:   none (H and I multiples of 8; tensor pointers and workspace 16-byte aligned)
//   semantics: y = (silu(x * gate^T) * (x * up^T)) * w_down^T
//   workspace: [0 .. off_mid)        gu [T, 2*I] bf16
//              [off_mid .. off_scr)  mid [T, I] bf16
//              [off_scr .. end)      cuBLASLt scratch (up to 32 MiB)
#include <cstdint>

#include "../../qwen3_5/kernel/common.cuh"
#include "gemm.cuh"

namespace oi {
namespace {

constexpr int kSiluThreads = 128;

// Validated dimensions and strides extracted from MLP input/output tensors.
struct MlpArgs {
    int64_t T;
    int64_t H;
    int64_t I;
    int64_t ld_x;
};

int32_t check_mlp(const oi_tensor_t* in, int32_t n_in, const oi_tensor_t* out, int32_t n_out,
                  size_t attrs_len, MlpArgs* a) {
    if (n_in != 3 || n_out != 1 || attrs_len != 0) return OI_ERR_INVALID_ARG;
    if (!dtypes_are(in, 3, OI_DTYPE_BF16) || out[0].dtype != OI_DTYPE_BF16)
        return OI_ERR_INVALID_ARG;
    const oi_tensor_t &x = in[0], &w_gu = in[1], &w_down = in[2], &y = out[0];
    if (x.ndim != 2 || w_gu.ndim != 2 || w_down.ndim != 2 || y.ndim != 2)
        return OI_ERR_INVALID_ARG;

    const int64_t T = x.shape[0];
    const int64_t H = x.shape[1];
    const int64_t I = w_down.shape[1];
    if (T < 0 || H <= 0 || I <= 0 || (H % 8) != 0 || (I % 8) != 0) return OI_ERR_INVALID_ARG;
    if (w_gu.shape[0] != 2 * I || w_gu.shape[1] != H || w_down.shape[0] != H || y.shape[0] != T ||
        y.shape[1] != H)
        return OI_ERR_INVALID_ARG;

    const int64_t ld_x = (T > 1) ? x.stride[0] : H;
    if (T > 0 && x.stride[1] != 1) return OI_ERR_INVALID_ARG;
    if (T > 1 && (ld_x < H || (ld_x % 8) != 0)) return OI_ERR_INVALID_ARG;
    if (!is_contiguous(w_gu) || !is_contiguous(w_down) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;
    if (!is_aligned_16(x.data) || !is_aligned_16(w_gu.data) || !is_aligned_16(w_down.data) ||
        !is_aligned_16(y.data))
        return OI_ERR_INVALID_ARG;
    if (T > 0 && (x.data == nullptr || w_gu.data == nullptr || w_down.data == nullptr ||
                  y.data == nullptr))
        return OI_ERR_INVALID_ARG;

    a->T = T;
    a->H = H;
    a->I = I;
    a->ld_x = ld_x;
    return OI_OK;
}

bool mlp_layout(int64_t T, int64_t I, size_t* off_mid, size_t* off_scratch) {
    if (T <= 0 || I <= 0) {
        *off_mid = 0;
        *off_scratch = 0;
        return true;
    }
    const unsigned __int128 gu_bytes =
        static_cast<unsigned __int128>(T) * static_cast<unsigned __int128>(2 * I) *
        sizeof(__nv_bfloat16);
    const unsigned __int128 mid_bytes =
        static_cast<unsigned __int128>(T) * static_cast<unsigned __int128>(I) *
        sizeof(__nv_bfloat16);
    const unsigned __int128 gu_aligned =
        (gu_bytes + 255u) & ~static_cast<unsigned __int128>(255u);
    const unsigned __int128 mid_aligned =
        (mid_bytes + 255u) & ~static_cast<unsigned __int128>(255u);
    const unsigned __int128 total = gu_aligned + mid_aligned;
    if (total > static_cast<unsigned __int128>(SIZE_MAX)) return false;
    *off_mid = static_cast<size_t>(gu_aligned);
    *off_scratch = static_cast<size_t>(total);
    return true;
}

// Vectorized 128-bit (8 bf16) SwiGLU activation: mid[t, c] = silu(gu[t, c]) * gu[t, I + c].
__global__ void __launch_bounds__(kSiluThreads)
mlp_silu_mul_bf16_kernel(const uint4* __restrict__ gu, uint4* __restrict__ mid, int64_t inter_vec,
                         int64_t n_vec) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n_vec;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t row = idx / inter_vec;
        const int64_t col = idx % inter_vec;
        const int64_t row_base = row * (2 * inter_vec);
        const uint4 gate_raw = gu[row_base + col];
        const uint4 up_raw = gu[row_base + inter_vec + col];

        const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gate_raw);
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(&up_raw);
        uint4 out_raw;
        auto* op = reinterpret_cast<__nv_bfloat162*>(&out_raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 gf = __bfloat1622float2(gp[k]);
            const float2 uf = __bfloat1622float2(up[k]);
            const float y0 = (gf.x / (1.f + __expf(-gf.x))) * uf.x;
            const float y1 = (gf.y / (1.f + __expf(-gf.y))) * uf.y;
            op[k] = __halves2bfloat162(__float2bfloat16_rn(y0), __float2bfloat16_rn(y1));
        }
        mid[idx] = out_raw;
    }
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n_inputs, const void*,
                              size_t attrs_len) {
    if (max_inputs == nullptr || n_inputs != 3 || attrs_len != 0) return 0;
    if (max_inputs[0].ndim != 2 || max_inputs[2].ndim != 2) return 0;
    const int64_t T = max_inputs[0].shape[0];
    const int64_t I = max_inputs[2].shape[1];
    if (T <= 0 || I <= 0) return 0;
    size_t off_mid = 0, off_scratch = 0;
    if (!oi::mlp_layout(T, I, &off_mid, &off_scratch)) return 0;
    return off_scratch + oi::kGemmWorkspaceBytes;
}

OI_EXPORT int32_t oi_init(const oi_init_args_t* args, void** op_state) {
    return oi::gemm_init(args, op_state);
}

OI_EXPORT void oi_destroy(void* op_state) { oi::gemm_destroy(op_state); }

OI_EXPORT int32_t oi_prepare(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                             const oi_tensor_t* out, int32_t n_out, const void*, size_t attrs_len,
                             size_t ws_bytes) {
    if (ctx == nullptr || ctx->op_state == nullptr) return OI_ERR_INVALID_ARG;
    oi::MlpArgs a{};
    if (int32_t err = oi::check_mlp(in, n_in, out, n_out, attrs_len, &a)) return err;
    if (a.T == 0) return OI_OK;

    size_t off_mid = 0, off_scratch = 0;
    if (!oi::mlp_layout(a.T, a.I, &off_mid, &off_scratch) || ws_bytes < off_scratch)
        return OI_ERR_INVALID_ARG;
    const size_t scratch_bytes = ws_bytes - off_scratch;

    auto& state = *static_cast<oi::GemmState*>(ctx->op_state);
    if (int32_t err = oi::gemm_prepare(state, a.T, 2 * a.I, a.H, a.ld_x, 2 * a.I, OI_DTYPE_BF16,
                                       scratch_bytes))
        return err;
    return oi::gemm_prepare(state, a.T, a.H, a.I, a.I, a.H, OI_DTYPE_BF16, scratch_bytes);
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out, const void*, size_t attrs_len, void* ws,
                         size_t ws_bytes, void* stream) {
    if (ctx == nullptr || ctx->op_state == nullptr) return OI_ERR_INVALID_ARG;
    oi::MlpArgs a{};
    if (int32_t err = oi::check_mlp(in, n_in, out, n_out, attrs_len, &a)) return err;
    if (a.T == 0) return OI_OK;

    size_t off_mid = 0, off_scratch = 0;
    if (ws == nullptr || !oi::is_aligned_16(ws) ||
        !oi::mlp_layout(a.T, a.I, &off_mid, &off_scratch) || ws_bytes < off_scratch)
        return OI_ERR_INVALID_ARG;

    auto* base = static_cast<char*>(ws);
    auto* gu_ptr = reinterpret_cast<uint4*>(base);
    auto* mid_ptr = reinterpret_cast<uint4*>(base + off_mid);
    const size_t scratch_bytes = ws_bytes - off_scratch;
    void* scratch_ptr = (scratch_bytes > 0) ? static_cast<void*>(base + off_scratch) : nullptr;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    auto& state = *static_cast<oi::GemmState*>(ctx->op_state);

    if (int32_t err = oi::gemm_run(state, in[0].data, in[1].data, gu_ptr, a.T, 2 * a.I, a.H,
                                   a.ld_x, 2 * a.I, OI_DTYPE_BF16, scratch_ptr, scratch_bytes,
                                   cu_stream))
        return err;

    const int64_t inter_vec = a.I / 8;
    const int64_t n_vec = a.T * inter_vec;
    const int64_t raw_blocks = (n_vec + oi::kSiluThreads - 1) / oi::kSiluThreads;
    const unsigned blocks =
        static_cast<unsigned>(raw_blocks < (65535 * 16) ? raw_blocks : (65535 * 16));
    oi::mlp_silu_mul_bf16_kernel<<<blocks, oi::kSiluThreads, 0, cu_stream>>>(gu_ptr, mid_ptr,
                                                                             inter_vec, n_vec);
    if (int32_t err = oi::launch_status()) return err;

    return oi::gemm_run(state, mid_ptr, in[2].data, out[0].data, a.T, a.H, a.I, a.I, a.H,
                        OI_DTYPE_BF16, scratch_ptr, scratch_bytes, cu_stream);
}
