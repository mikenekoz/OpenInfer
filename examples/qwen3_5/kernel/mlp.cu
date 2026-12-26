// The second half of a layer, a SwiGLU MLP: x = rmsnorm(h); y = (silu(x gate^T) * (x up^T)) down^T + h.
// `gate_up` has the gate's rows, then up's. The norm's weight is stored less 1, as everywhere in Qwen3.5.
// `residual` 0 leaves out h: when several ranks each make a part of y, one of them adds it.
#include "common.cuh"
#include "gemm.cuh"
#include "rmsnorm.cuh"

OI_OP("bf16 h[N, H], bf16 norm[H], bf16 gate_up[2 * I, H], bf16 down[H, I] -> bf16 y[N, H] over h")
OI_ATTRS {
    float eps;
    int32_t residual;
};

namespace oi {
namespace {

struct Mlp {
    int M, H, I;
    size_t gate_up_size, bytes;

    explicit Mlp(const oi_tensor_t* in)
        : M(in[0].shape[0]), H(in[0].shape[1]), I(in[3].shape[1]),
          gate_up_size(size_t(M) * 2 * I),
          bytes((gate_up_size + size_t(M) * (I > H ? I : H)) * sizeof(bf16)) {}
};

__global__ void silu_mul(const bf16* gate_up, bf16* act, int I) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= I) return;
    int row = blockIdx.y;
    const bf16* gate = gate_up + row * 2 * I;
    float g = to_f32(gate[col]), u = to_f32(gate[I + col]);
    act[row * I + col] = from_f32<bf16>(g / (1.f + __expf(-g)) * u);
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void*, size_t) {
    return oi::Mlp(in).bytes;
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const Mlp p(in);
    int M = p.M, H = p.H, I = p.I;
    if (H % 64 || I % 64) return OI_ERR_INVALID_ARG;
    if (!M) return OI_OK;

    auto s = static_cast<cudaStream_t>(stream);
    const bf16* h = data<bf16>(in[0]);
    bf16* gate_up = static_cast<bf16*>(workspace);
    bf16* x = gate_up + p.gate_up_size;
    bf16* act = x;  // The gate/up projection is the last reader of x.

    rmsnorm(h, data<bf16>(in[1]), x, M, H, a.eps, s);
    gemm(x, data<bf16>(in[2]), gate_up, M, 2 * I, H, s);
    silu_mul<<<dim3((I + 255) / 256, M), 256, 0, s>>>(gate_up, act, I);
    gemm(act, data<bf16>(in[3]), data<bf16>(out[0]), M, H, I, s, a.residual ? h : nullptr);
    return launch_status();
}
