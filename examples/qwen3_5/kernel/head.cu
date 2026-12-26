// Logits of row rows[b] of h, for each b: rmsnorm(h) table^T. A negative row gives zeros.
#include "common.cuh"
#include "gemm.cuh"
#include "rmsnorm.cuh"

OI_OP("bf16 h[N, H], i32 rows[B], bf16 norm[H], bf16 table[V, H] -> f32 logits[B, V]")
OI_ATTRS {
    float eps;
};

namespace oi {
namespace {

struct Head {
    int B, H, V;

    explicit Head(const oi_tensor_t* in) : B(in[1].shape[0]), H(in[0].shape[1]), V(in[3].shape[0]) {}
};

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void*, size_t) {
    const oi::Head p(in);
    return size_t(p.B) * p.H * sizeof(oi::bf16);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* workspace, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const Head p(in);
    if (p.H % 64 || p.V % 16) return OI_ERR_INVALID_ARG;
    if (!p.B) return OI_OK;

    auto s = static_cast<cudaStream_t>(stream);
    bf16* x = static_cast<bf16*>(workspace);
    rmsnorm(data<bf16>(in[0]), data<bf16>(in[2]), x, p.B, p.H, a.eps, s, data<int32_t>(in[1]));
    gemm(x, data<bf16>(in[3]), data<float>(out[0]), p.B, p.V, p.H, s);
    return launch_status();
}
