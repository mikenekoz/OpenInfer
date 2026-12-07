// linear (bf16 -> bf16 / f32): cuBLASLt GEMM y[M, N] = x[M, K] * W[N, K]^T
//   inputs: x [M, K] (bf16; stride[1] == 1, stride[0] >= K, K and stride[0] multiples of 8),
//           w [N, K] (bf16; contiguous)
//   outputs: y [M, N] (bf16 or f32; contiguous)
//   attrs: none (all tensor pointers must be 16-byte aligned; fp32 compute, alpha=1, beta=0)
#include <algorithm>
#include <cstdint>
#include <vector>

#include <cublasLt.h>

#include "common.cuh"

namespace oi {
namespace {

constexpr size_t kWorkspaceBytes = size_t{32} << 20;

// One cuBLASLt handle per device, shared by every instance in this library. All calls come
// from the device thread: no locking.
struct DeviceHandle {
    int32_t device;
    cublasLtHandle_t handle;
    int32_t refs;
};
std::vector<DeviceHandle> g_handles;

// The descriptors and algorithm of one launch geometry.
struct Plan {
    int64_t M, ld_x;
    int32_t out_dtype;
    size_t workspace;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
    cublasLtMatmulAlgo_t algo{};

    void destroy() const {
        cublasLtMatrixLayoutDestroy(d);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatmulDescDestroy(op);
    }
};

struct LinearState {
    int32_t device;
    cublasLtHandle_t handle;
    std::vector<Plan> plans;  // a handful: one per bucket and eager shape

    ~LinearState() {
        for (const Plan& p : plans) p.destroy();
    }
};

int32_t check(const oi_tensor_t* in, int32_t n_in, const oi_tensor_t* out, int32_t n_out,
              size_t attrs_len) {
    if (n_in != 2 || n_out != 1 || attrs_len != 0) return OI_ERR_INVALID_ARG;
    const oi_tensor_t &x = in[0], &w = in[1], &y = out[0];
    if (x.dtype != OI_DTYPE_BF16 || w.dtype != OI_DTYPE_BF16 ||
        (y.dtype != OI_DTYPE_BF16 && y.dtype != OI_DTYPE_F32) || x.ndim != 2 || w.ndim != 2 ||
        y.ndim != 2)
        return OI_ERR_INVALID_ARG;
    const int64_t M = x.shape[0], K = x.shape[1], N = w.shape[0];
    if (w.shape[1] != K || y.shape[0] != M || y.shape[1] != N || x.stride[1] != 1 ||
        x.stride[0] < K || !is_contiguous(w) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;
    // 16-byte aligned rows and pointers
    auto aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    if (K % 8 != 0 || x.stride[0] % 8 != 0 || !aligned(x.data) || !aligned(w.data) ||
        !aligned(y.data))
        return OI_ERR_INVALID_ARG;
    return OI_OK;
}

const Plan* find(const LinearState& s, int64_t M, int64_t ld_x, int32_t out_dtype, size_t ws) {
    for (const Plan& p : s.plans)
        if (p.M == M && p.ld_x == ld_x && p.out_dtype == out_dtype && p.workspace <= ws) return &p;
    return nullptr;
}

// Row-major y[M,N] = x[M,K] · W[N,K]ᵀ in column-major terms: D[N,M] = Wᵀ · x with
// A = W as [K,N] (OP_T), B = x as [K,M] (OP_N, ld = x's row stride), D [N,M] (ld = N).
int32_t plan(LinearState& s, const oi_tensor_t* in, const oi_tensor_t* out, size_t ws,
             const Plan** found) {
    const int64_t M = in[0].shape[0], K = in[0].shape[1], N = in[1].shape[0];
    Plan p{M, in[0].stride[0], out[0].dtype, 0};
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const cudaDataType out_type = out[0].dtype == OI_DTYPE_F32 ? CUDA_R_32F : CUDA_R_16BF;
    cublasLtMatmulPreference_t pref = nullptr;
    const uint64_t max_ws = ws;
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;
    const bool ok =
        cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, p.ld_x) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.d, out_type, N, M, N) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof max_ws) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoGetHeuristic(s.handle, p.op, p.a, p.b, p.d, p.d, pref, 1, &res,
                                       &returned) == CUBLAS_STATUS_SUCCESS &&
        returned == 1;
    cublasLtMatmulPreferenceDestroy(pref);
    if (!ok) {
        p.destroy();
        return OI_ERR_UNSUPPORTED;
    }
    p.algo = res.algo;
    p.workspace = res.workspaceSize;
    s.plans.push_back(p);
    *found = &s.plans.back();
    return OI_OK;
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t*, int32_t, const void*, size_t) {
    return oi::kWorkspaceBytes;
}

OI_EXPORT int32_t oi_init(const oi_init_args_t* args, void** op_state) {
    if (args->attrs_len != 0) return OI_ERR_INVALID_ARG;
    auto& hs = oi::g_handles;
    auto it = std::find_if(hs.begin(), hs.end(), [&](auto& h) { return h.device == args->device; });
    if (it == hs.end()) {
        cublasLtHandle_t h = nullptr;
        if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) return OI_ERR_CUDA;
        it = hs.insert(hs.end(), {args->device, h, 0});
    }
    ++it->refs;
    *op_state = new oi::LinearState{args->device, it->handle, {}};
    return OI_OK;
}

OI_EXPORT void oi_destroy(void* op_state) {
    auto* s = static_cast<oi::LinearState*>(op_state);
    auto& hs = oi::g_handles;
    auto it = std::find_if(hs.begin(), hs.end(), [&](auto& h) { return h.device == s->device; });
    delete s;
    if (--it->refs == 0) {
        cublasLtDestroy(it->handle);
        hs.erase(it);
    }
}

OI_EXPORT int32_t oi_prepare(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                             const oi_tensor_t* out, int32_t n_out, const void*, size_t attrs_len,
                             size_t ws_bytes) {
    if (int32_t err = oi::check(in, n_in, out, n_out, attrs_len)) return err;
    auto& s = *static_cast<oi::LinearState*>(ctx->op_state);
    const oi::Plan* p = oi::find(s, in[0].shape[0], in[0].stride[0], out[0].dtype, ws_bytes);
    return p || in[0].shape[0] == 0 ? OI_OK : oi::plan(s, in, out, ws_bytes, &p);
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out, const void*, size_t attrs_len, void* ws,
                         size_t ws_bytes, void* stream) {
    if (int32_t err = oi::check(in, n_in, out, n_out, attrs_len)) return err;
    if (in[0].shape[0] == 0) return OI_OK;
    auto& s = *static_cast<oi::LinearState*>(ctx->op_state);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const oi::Plan* p = oi::find(s, in[0].shape[0], in[0].stride[0], out[0].dtype, ws_bytes);
    if (p == nullptr) {
        // captured shapes are prepared by oi_prepare: choosing an algorithm here would break
        // the capture
        cudaStreamCaptureStatus cap;
        if (cudaStreamIsCapturing(cu_stream, &cap) != cudaSuccess) return OI_ERR_CUDA;
        if (cap != cudaStreamCaptureStatusNone) return OI_ERR_UNSUPPORTED;
        if (int32_t err = oi::plan(s, in, out, ws_bytes, &p)) return err;
    }
    const float alpha = 1.f, beta = 0.f;
    const cublasStatus_t st =
        cublasLtMatmul(s.handle, p->op, &alpha, in[1].data, p->a, in[0].data, p->b, &beta,
                       out[0].data, p->d, out[0].data, p->d, &p->algo, ws, ws_bytes, cu_stream);
    return st == CUBLAS_STATUS_SUCCESS ? OI_OK : OI_ERR_CUDA;
}
