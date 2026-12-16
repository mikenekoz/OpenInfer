// all_gather (f32, f16, bf16): concatenate ranks' x along the last dimension in rank order
//   inputs:    x [..., C] (contiguous, ndim >= 1)
//   outputs:   y [..., R * C] (same dtype as x, contiguous)
//   attrs:     struct { int32_t ranks; } (must equal ctx->comm->size)
//   workspace: R * numel(max_x) * sizeof(T) bytes when the leading dims product N > 1, else 0
//
// Python declaration:
//   oi.register_op(
//       "all_gather_bf16", source="kernel/all_gather.cu",
//       inputs=[oi.bf16], outputs=[oi.bf16],
//       attrs=oi.Attrs(ranks=oi.i32),
//       shape=lambda x, comm, ranks: [[*x[:-1], x[-1] * ranks]],
//       link=["nccl"], comm=True,
//   )
#include <cstdint>
#include <cstring>
#include <limits>

#include <nccl.h>

#include "../../qwen3_5/kernel/common.cuh"

namespace oi {
namespace {

struct Attrs {
    int32_t ranks;  // communicator size; needed because oi_workspace has no ctx->comm
};

constexpr unsigned kThreads = 256;
constexpr int64_t kMaxGrid = 65535;

bool dtype_info(int32_t code, ncclDataType_t& dt, size_t& elem_bytes) {
    switch (code) {
        case OI_DTYPE_F32:
            dt = ncclFloat32;
            elem_bytes = 4;
            return true;
        case OI_DTYPE_F16:
            dt = ncclFloat16;
            elem_bytes = 2;
            return true;
        case OI_DTYPE_BF16:
            dt = ncclBfloat16;
            elem_bytes = 2;
            return true;
        default:
            return false;
    }
}

bool leading_product(const oi_tensor_t& t, int64_t& N) {
    if (t.ndim < 1 || t.ndim > OPENINFER_MAX_DIMS) return false;
    int64_t prod = 1;
    for (int32_t i = 0; i < t.ndim - 1; ++i) {
        if (t.shape[i] < 0) return false;
        if (t.shape[i] > 0 && prod > std::numeric_limits<int64_t>::max() / t.shape[i])
            return false;
        prod *= t.shape[i];
    }
    N = prod;
    return true;
}

// Transpose [R, N, row_vecs] -> [N, R, row_vecs] without integer divisions.
// A 2D block (tx, ty) keeps threads along row_vecs coalesced while packing multiple rows per block
// when rows are narrow, and the 3D grid exposes full SM parallelism when N is small (e.g. B x 152k).
template <class Vec>
__global__ void permute_rnc_to_nrc(const Vec* __restrict__ src, Vec* __restrict__ dst,
                                   int64_t R, int64_t N, int64_t row_vecs) {
    const int64_t v0 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t v_stride = int64_t(gridDim.x) * blockDim.x;
    const int64_t n0 = int64_t(blockIdx.z) * blockDim.y + threadIdx.y;
    const int64_t n_stride = int64_t(gridDim.z) * blockDim.y;
    for (int64_t r = blockIdx.y; r < R; r += gridDim.y) {
        for (int64_t n = n0; n < N; n += n_stride) {
            const Vec* s = src + (r * N + n) * row_vecs;
            Vec* d = dst + (n * R + r) * row_vecs;
            for (int64_t v = v0; v < row_vecs; v += v_stride) {
                d[v] = s[v];
            }
        }
    }
}

template <class Vec>
void launch_permute_vec(const void* src, void* dst, int64_t R, int64_t N, int64_t row_bytes,
                        cudaStream_t stream) {
    const int64_t row_vecs = row_bytes / static_cast<int64_t>(sizeof(Vec));
    unsigned tx = 1;
    while (tx < kThreads && static_cast<int64_t>(tx) < row_vecs) tx <<= 1;
    const unsigned ty = kThreads / tx;

    auto grid_dim = [](int64_t total, int64_t step) -> unsigned {
        const int64_t blocks = (total - 1) / step + 1;
        return static_cast<unsigned>(blocks < kMaxGrid ? blocks : kMaxGrid);
    };
    const dim3 block(tx, ty);
    const dim3 grid(grid_dim(row_vecs, tx), grid_dim(R, 1), grid_dim(N, ty));
    permute_rnc_to_nrc<Vec><<<grid, block, 0, stream>>>(
        static_cast<const Vec*>(src), static_cast<Vec*>(dst), R, N, row_vecs);
}

// Pick the widest vector size dividing both base pointers and row_bytes so every row start stays
// naturally aligned.
int32_t launch_permute(const void* src, void* dst, int64_t R, int64_t N, int64_t row_bytes,
                       cudaStream_t stream) {
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(src) |
                                 reinterpret_cast<uintptr_t>(dst) |
                                 static_cast<uintptr_t>(row_bytes);
    if ((align_bits & 15u) == 0) {
        launch_permute_vec<uint4>(src, dst, R, N, row_bytes, stream);
    } else if ((align_bits & 7u) == 0) {
        launch_permute_vec<uint2>(src, dst, R, N, row_bytes, stream);
    } else if ((align_bits & 3u) == 0) {
        launch_permute_vec<uint32_t>(src, dst, R, N, row_bytes, stream);
    } else if ((align_bits & 1u) == 0) {
        launch_permute_vec<uint16_t>(src, dst, R, N, row_bytes, stream);
    } else {
        launch_permute_vec<uint8_t>(src, dst, R, N, row_bytes, stream);
    }
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n_inputs,
                              const void* attrs, size_t attrs_len) {
    if (n_inputs != 1 || max_inputs == nullptr || attrs == nullptr ||
        attrs_len != sizeof(oi::Attrs))
        return 0;
    oi::Attrs a{};
    std::memcpy(&a, attrs, sizeof(a));
    if (a.ranks < 2) return 0;

    const oi_tensor_t& x = max_inputs[0];
    ncclDataType_t dt;
    size_t elem_bytes = 0;
    int64_t N = 0;
    if (!oi::dtype_info(x.dtype, dt, elem_bytes) || !oi::leading_product(x, N)) return 0;
    const int64_t C = x.shape[x.ndim - 1];
    if (C < 0 || N <= 1 || C == 0) return 0;

    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (N > max_i64 / C) return max_sz;
    const int64_t sendcount = N * C;
    if (sendcount > max_i64 / a.ranks) return max_sz;
    const size_t total_elems = static_cast<size_t>(sendcount) * static_cast<size_t>(a.ranks);
    if (total_elems > max_sz / elem_bytes) return max_sz;
    return total_elems * elem_bytes;
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in,
                         oi_tensor_t* out, int32_t n_out, const void* attrs, size_t attrs_len,
                         void* ws, size_t ws_bytes, void* stream) {
    if (ctx == nullptr || ctx->comm == nullptr || ctx->comm->nccl == nullptr ||
        ctx->comm->size < 2)
        return OI_ERR_INVALID_ARG;
    if (n_in != 1 || n_out != 1 || attrs == nullptr || attrs_len != sizeof(oi::Attrs))
        return OI_ERR_INVALID_ARG;

    oi::Attrs a{};
    std::memcpy(&a, attrs, sizeof(a));
    if (a.ranks != ctx->comm->size) return OI_ERR_INVALID_ARG;
    const int64_t R = a.ranks;

    const oi_tensor_t& x = in[0];
    const oi_tensor_t& y = out[0];
    ncclDataType_t dt;
    size_t elem_bytes = 0;
    int64_t N = 0;
    if (!oi::dtype_info(x.dtype, dt, elem_bytes) || y.dtype != x.dtype) return OI_ERR_INVALID_ARG;
    if (!oi::leading_product(x, N) || y.ndim != x.ndim) return OI_ERR_INVALID_ARG;
    for (int32_t i = 0; i < x.ndim - 1; ++i) {
        if (y.shape[i] != x.shape[i]) return OI_ERR_INVALID_ARG;
    }

    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    const int64_t C = x.shape[x.ndim - 1];
    if (C < 0 || C > max_i64 / R || y.shape[x.ndim - 1] != R * C) return OI_ERR_INVALID_ARG;
    if (!oi::is_contiguous(x) || !oi::is_contiguous(y)) return OI_ERR_INVALID_ARG;
    if (N == 0 || C == 0) return OI_OK;

    if (N > max_i64 / C) return OI_ERR_INVALID_ARG;
    const int64_t sendcount = N * C;
    if (sendcount > max_i64 / R) return OI_ERR_INVALID_ARG;
    const int64_t total_elems = R * sendcount;

    auto comm = static_cast<ncclComm_t>(ctx->comm->nccl);
    auto cu_stream = static_cast<cudaStream_t>(stream);
    if (N == 1) {
        // [R, 1, C] and [1, R, C] have identical layout: gather directly into y.
        const ncclResult_t st =
            ncclAllGather(x.data, y.data, static_cast<size_t>(sendcount), dt, comm, cu_stream);
        return st == ncclSuccess ? OI_OK : OI_ERR_CUDA;
    }

    if (total_elems > max_i64 / static_cast<int64_t>(elem_bytes)) return OI_ERR_INVALID_ARG;
    const int64_t total_bytes = total_elems * static_cast<int64_t>(elem_bytes);
    if (ws == nullptr || ws_bytes < static_cast<size_t>(total_bytes)) return OI_ERR_INVALID_ARG;

    const ncclResult_t st =
        ncclAllGather(x.data, ws, static_cast<size_t>(sendcount), dt, comm, cu_stream);
    if (st != ncclSuccess) return OI_ERR_CUDA;

    const int64_t row_bytes = C * static_cast<int64_t>(elem_bytes);
    return oi::launch_permute(ws, y.data, R, N, row_bytes, cu_stream);
}
