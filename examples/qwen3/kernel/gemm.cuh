// Shared cuBLASLt BF16 GEMM helper for Qwen3 layer ops:
//   Y[M, N] = X[M, K] * W[N, K]^T  (row-major, fp32 compute, alpha=1, beta=0)
//   X: [M, K] bf16 (stride[1] == 1, ld_x >= K, K and ld_x multiples of 8, 16-byte aligned)
//   W: [N, K] bf16 (contiguous, 16-byte aligned)
//   Y: [M, N] bf16 or f32 (stride[1] == 1, ld_y >= N, 16-byte aligned)
// Maintains one cuBLASLt handle per device with a reference count and caches descriptors
// and heuristic algorithms per launch geometry so CUDA Graph capture never queries heuristics.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include <cublasLt.h>

#include "../../qwen3_5/kernel/common.cuh"

namespace oi {
namespace {

constexpr size_t kGemmWorkspaceBytes = size_t{32} << 20;

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

// Per-device shared cuBLASLt handle entry (accessed on the device thread).
struct GemmDeviceHandle {
    int32_t device;           // CUDA device ordinal
    cublasLtHandle_t handle;  // shared cuBLASLt handle for this device
    int32_t refs;             // active op instances holding this handle
};
std::vector<GemmDeviceHandle> g_gemm_handles;

// Cached cuBLASLt descriptors and selected algorithm for one GEMM launch geometry.
struct GemmPlan {
    int64_t M;                   // output rows (tokens)
    int64_t N;                   // output cols
    int64_t K;                   // reduction dim
    int64_t ld_x;                // row stride of X in elements
    int64_t ld_y;                // row stride of Y in elements
    int32_t out_dtype;           // OI_DTYPE_BF16 or OI_DTYPE_F32
    size_t workspace;            // workspace bytes required by algo
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    cublasLtMatmulAlgo_t algo{};

    void destroy() const {
        if (d) cublasLtMatrixLayoutDestroy(d);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (op) cublasLtMatmulDescDestroy(op);
    }
};

// Per-instance op_state shared by layer ops that issue one or more cuBLASLt GEMMs.
struct GemmState {
    int32_t device;              // CUDA device ordinal
    cublasLtHandle_t handle;     // borrowed from g_gemm_handles
    std::vector<GemmPlan> plans; // cached plans across all GEMMs and bucket shapes

    ~GemmState() {
        for (const GemmPlan& p : plans) p.destroy();
    }
};

inline int32_t gemm_init(const oi_init_args_t* args, void** op_state) {
    if (args == nullptr || op_state == nullptr || args->attrs_len != 0)
        return OI_ERR_INVALID_ARG;
    auto& hs = g_gemm_handles;
    auto it = std::find_if(hs.begin(), hs.end(),
                           [&](const GemmDeviceHandle& h) { return h.device == args->device; });
    if (it == hs.end()) {
        cublasLtHandle_t h = nullptr;
        if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) return OI_ERR_CUDA;
        it = hs.insert(hs.end(), GemmDeviceHandle{args->device, h, 0});
    }
    ++it->refs;
    *op_state = new GemmState{args->device, it->handle, {}};
    return OI_OK;
}

inline void gemm_destroy(void* op_state) {
    if (op_state == nullptr) return;
    auto* s = static_cast<GemmState*>(op_state);
    const int32_t dev = s->device;
    delete s;
    auto& hs = g_gemm_handles;
    auto it = std::find_if(hs.begin(), hs.end(),
                           [&](const GemmDeviceHandle& h) { return h.device == dev; });
    if (it != hs.end() && --it->refs == 0) {
        cublasLtDestroy(it->handle);
        hs.erase(it);
    }
}

inline const GemmPlan* gemm_find_plan(const GemmState& s, int64_t M, int64_t N, int64_t K,
                                      int64_t ld_x, int64_t ld_y, int32_t out_dtype,
                                      size_t ws_budget) {
    for (const GemmPlan& p : s.plans) {
        if (p.M == M && p.N == N && p.K == K && p.ld_x == ld_x && p.ld_y == ld_y &&
            p.out_dtype == out_dtype && p.workspace <= ws_budget) {
            return &p;
        }
    }
    return nullptr;
}

// Column-major view of row-major Y[M, N] = X[M, K] * W[N, K]^T:
//   D[N, M] = W[K, N]^T * X[K, M]  (A = W with OP_T ld=K, B = X with OP_N ld=ld_x, D ld=ld_y).
inline int32_t gemm_create_plan(GemmState& s, int64_t M, int64_t N, int64_t K, int64_t ld_x,
                                int64_t ld_y, int32_t out_dtype, size_t ws_budget,
                                const GemmPlan** found) {
    if (out_dtype != OI_DTYPE_BF16 && out_dtype != OI_DTYPE_F32) return OI_ERR_INVALID_ARG;
    GemmPlan p{M, N, K, ld_x, ld_y, out_dtype, 0};
    const cublasOperation_t ta = CUBLAS_OP_T;
    const cublasOperation_t tb = CUBLAS_OP_N;
    const cudaDataType out_type = (out_dtype == OI_DTYPE_F32) ? CUDA_R_32F : CUDA_R_16BF;
    cublasLtMatmulPreference_t pref = nullptr;
    const uint64_t max_ws = static_cast<uint64_t>(ws_budget);
    cublasLtMatmulHeuristicResult_t res{};
    int returned = 0;

    const bool ok =
        cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, ld_x) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.d, out_type, N, M, ld_y) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof max_ws) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoGetHeuristic(s.handle, p.op, p.a, p.b, p.d, p.d, pref, 1, &res,
                                       &returned) == CUBLAS_STATUS_SUCCESS &&
        returned == 1;
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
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

inline int32_t gemm_prepare(GemmState& s, int64_t M, int64_t N, int64_t K, int64_t ld_x,
                            int64_t ld_y, int32_t out_dtype, size_t ws_bytes) {
    if (M == 0 || N == 0 || K == 0) return OI_OK;
    const size_t ws_budget = std::min(ws_bytes, kGemmWorkspaceBytes);
    const GemmPlan* p = gemm_find_plan(s, M, N, K, ld_x, ld_y, out_dtype, ws_budget);
    return p ? OI_OK : gemm_create_plan(s, M, N, K, ld_x, ld_y, out_dtype, ws_budget, &p);
}

inline int32_t gemm_run(GemmState& s, const void* x, const void* w, void* y, int64_t M, int64_t N,
                        int64_t K, int64_t ld_x, int64_t ld_y, int32_t out_dtype, void* ws,
                        size_t ws_bytes, cudaStream_t stream) {
    if (M == 0 || N == 0 || K == 0) return OI_OK;
    const size_t ws_budget = std::min(ws_bytes, kGemmWorkspaceBytes);
    const GemmPlan* p = gemm_find_plan(s, M, N, K, ld_x, ld_y, out_dtype, ws_budget);
    if (p == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) return OI_ERR_CUDA;
        if (cap != cudaStreamCaptureStatusNone) return OI_ERR_UNSUPPORTED;
        if (int32_t err = gemm_create_plan(s, M, N, K, ld_x, ld_y, out_dtype, ws_budget, &p))
            return err;
    }
    const float alpha = 1.f;
    const float beta = 0.f;
    void* ws_ptr = (p->workspace > 0) ? ws : nullptr;
    const size_t ws_len = (p->workspace > 0) ? ws_budget : 0;
    const cublasStatus_t st =
        cublasLtMatmul(s.handle, p->op, &alpha, w, p->a, x, p->b, &beta, y, p->d, y, p->d,
                       &p->algo, ws_ptr, ws_len, stream);
    return st == CUBLAS_STATUS_SUCCESS ? OI_OK : OI_ERR_CUDA;
}

}  // namespace
}  // namespace oi
