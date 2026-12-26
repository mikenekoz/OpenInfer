// Every rank's x, one after another along the last dimension, in rank order. Where there is more than one row,
// the ranks' go through the workspace, to be put next to each other row by row.
#include <cstdint>
#include <cstring>
#include <limits>

#include "common.cuh"

OI_OP("T x[..., C] -> T y[..., C * ranks]", "comm")
OI_ATTRS {
    int32_t ranks;  // the group's size: oi_workspace is not told the group
};

namespace oi {
namespace {

constexpr unsigned kThreads = 256;
constexpr int64_t kMaxGrid = 65535;

struct Plan {
    int64_t R, N, C;  // ranks, rows, and a row's length on one rank
    ncclDataType_t type;
    size_t bytes;  // of an element

    size_t total() const { return static_cast<size_t>(R * N * C) * bytes; }
};

bool plan(const oi_tensor_t& x, const void* attrs, Plan& p) {
    p.R = static_cast<const oi_attrs*>(attrs)->ranks;
    int64_t n = 0;
    if (p.R < 2 || !nccl_dtype(x.dtype, p.type, p.bytes) || !count(x, x.ndim, n) || !count(x, x.ndim - 1, p.N) ||
        n > std::numeric_limits<int64_t>::max() / p.R / static_cast<int64_t>(p.bytes))
        return false;
    p.C = x.shape[x.ndim - 1];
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

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void* attrs, size_t) {
    oi::Plan p;
    return oi::plan(in[0], attrs, p) && p.N > 1 ? p.total() : 0;
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* ws, size_t ws_bytes, void* stream) {
    oi::Plan p;
    if (!oi::plan(in[0], attrs, p) || p.R != ctx->comm->size) return OI_ERR_INVALID_ARG;
    if (p.N * p.C == 0) return OI_OK;
    const bool one_row = p.N == 1;
    if (!one_row && ws_bytes < p.total()) return OI_ERR_INVALID_ARG;
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncclAllGather(in[0].data, one_row ? out[0].data : ws, static_cast<size_t>(p.N * p.C), p.type,
                      static_cast<ncclComm_t>(ctx->comm->handle), s) != ncclSuccess)
        return OI_ERR_CUDA;
    return one_row ? OI_OK : oi::launch_permute(ws, out[0].data, p.R, p.N, p.C * static_cast<int64_t>(p.bytes), s);
}
