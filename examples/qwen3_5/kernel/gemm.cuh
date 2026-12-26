// Matrix products with tensor cores: Y[M, N] = X[M, K] W[N, K]^T + bias[N] + h[M, N]. X and W are bf16; each
// element of Y is summed in f32 and rounded once.
//
// Y is cut into tiles, and a block computes one:
//
//                     N                     The block needs BM rows of X and BN rows of W, all K columns of them.
//             +-----+-----+-----+           It goes through K in slices of BK columns: a slice is copied to shared
//           M | BM x BN   |     |           memory, multiplied, and added to the tile's sums, which stay in registers.
//             +-----+-----+-----+
//
// Copies from global memory take long, so they are started ahead (cp.async): shared memory has room for `Stages`
// slices, and while the warps multiply one, the others are on their way.
//
// The tile is divided among the warps, WM x WN for each. The instruction that multiplies, mma m16n8k16, adds to a
// 16 x 8 piece of the tile the product of 16 columns of K. The 32 lanes of a warp do it together: a lane has 4 of
// the 128 sums, and of the inputs what ldmatrix hands it.
//
// Every element is summed over K from first to last, 16 columns at a time, whatever the tile. So a row of Y has
// the same bits for any M, and for any choice that gemm() makes at the end of this file.
#pragma once

#include "common.cuh"

namespace oi {
namespace {

// Where a row's 16-byte chunk (8 columns) is in a slice. The lanes of a warp read the same columns of successive
// rows at once. If rows simply lay one after another, these would be in the same banks of shared memory, and be
// read one by one; so in each line of 128 bytes the chunks are in another order.
template <int BK>
__device__ __forceinline__ int tile_offset(int row, int chunk) {
    int linear = row * (BK / 8) + chunk;
    return (linear ^ ((linear / 8) & 7)) * 16;
}

// Start copying columns k .. k + BK of `Rows` rows; those from `rows` on do not exist and become zeros. Each thread
// copies one chunk of every `stride`-th row.
template <int Rows, int BK, int Threads>
__device__ __forceinline__ void copy_tile(unsigned dst, const bf16* src, int rows, int K, int k) {
    constexpr int stride = Threads * 8 / BK;
    const int row = threadIdx.x / (BK / 8), chunk = threadIdx.x % (BK / 8);
#pragma unroll
    for (int i = 0; i < Rows; i += stride) {
        int bytes = row + i < rows ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst + tile_offset<BK>(row + i, chunk)),
                        "l"(src + int64_t(row + i) * K + k + chunk * 8), "r"(bytes) : "memory");
    }
}

// What a lane has of a 16 x 16 piece of X or W: two neighbouring columns of a row in each r, of 8 x 8 quadrants.
struct Fragment {
    unsigned r[4];
};

__device__ __forceinline__ Fragment load_fragment(unsigned addr) {
    Fragment f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.r[0]), "=r"(f.r[1]), "=r"(f.r[2]), "=r"(f.r[3]) : "r"(addr) : "memory");
    return f;
}

__device__ __forceinline__ void mma(float (&d)[4], Fragment a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b0), "r"(b1));
}

template <class Y>
__device__ __forceinline__ void store_pair(Y* y, const bf16* h, const bf16* bias, int64_t offset, int col,
                                           float a, float b) {
    if (bias) {
        a += to_f32(bias[col]);
        b += to_f32(bias[col + 1]);
    }
    if (h) {
        a += to_f32(h[offset]);
        b += to_f32(h[offset + 1]);
    }
    if constexpr (sizeof(Y) == 4) {
        *reinterpret_cast<float2*>(y + offset) = make_float2(a, b);
    } else {
        *reinterpret_cast<__nv_bfloat162*>(y + offset) = __floats2bfloat162_rn(a, b);
    }
}

// BM x BN: a block's tile. BK: columns of a slice. WM x WN: a warp's part of the tile. Stages: slices in shared memory.
template <int BM, int BN, int BK, int WM, int WN, int Stages, class Y>
__global__ void gemm_kernel(const bf16* x, const bf16* w, Y* y, int M, int N, int K,
                            const bf16* h, const bf16* bias) {
    constexpr int threads = (BM / WM) * (BN / WN) * 32;
    constexpr int stage_bytes = (BM + BN) * BK * 2;
    __shared__ uint4 smem[Stages * stage_bytes / 16];
    const unsigned base = __cvta_generic_to_shared(smem);
    const int m = blockIdx.x * BM, n = blockIdx.y * BN;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = warp / (BN / WN) * WM, wn = warp % (BN / WN) * WN;

    auto fetch = [&](int stage, int k) {
        if (k < K) {
            unsigned dst = base + stage * stage_bytes;
            copy_tile<BM, BK, threads>(dst, x + int64_t(m) * K, M - m, K, k);
            copy_tile<BN, BK, threads>(dst + BM * BK * 2, w + int64_t(n) * K, N - n, K, k);
        }
        // Empty commits at the end keep wait_group at the same distance from the reader.
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < Stages - 1; ++s) fetch(s, s * BK);

    float acc[WM / 16][WN / 8][4] = {};
    int read = 0, write = Stages - 1;
    for (int k = 0; k < K; k += BK) {
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2) : "memory");
        __syncthreads();
        fetch(write, k + (Stages - 1) * BK);
        unsigned src = base + read * stage_bytes;
#pragma unroll
        for (int t = 0; t < BK / 16; ++t) {
            // ldmatrix.x4 takes an address from every lane: 8 lanes give the rows of one 8 x 8 quadrant. The
            // quadrants are asked for in the order upper left, lower left, upper right, lower right, which is
            // how mma wants X. Of W, whose rows are Y's columns, r[0] and r[2] are the first 8, r[1] and r[3]
            // the next.
            int off = tile_offset<BK>(lane % 16, 2 * t + lane / 16);
            Fragment a[WM / 16], b[WN / 16];
#pragma unroll
            for (int i = 0; i < WM / 16; ++i) a[i] = load_fragment(src + (wm + 16 * i) * BK * 2 + off);
#pragma unroll
            for (int j = 0; j < WN / 16; ++j) b[j] = load_fragment(src + (BM + wn + 16 * j) * BK * 2 + off);
#pragma unroll
            for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
                for (int j = 0; j < WN / 16; ++j) {
                    mma(acc[i][2 * j], a[i], b[j].r[0], b[j].r[2]);
                    mma(acc[i][2 * j + 1], a[i], b[j].r[1], b[j].r[3]);
                }
            }
        }
        write = read;
        read = read + 1 == Stages ? 0 : read + 1;
    }

#pragma unroll
    for (int i = 0; i < WM / 8; ++i) {
        int row = m + wm + i * 8 + lane / 4;
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < WN / 8; ++j) {
            int col = n + wn + j * 8 + (lane % 4) * 2;
            float* d = acc[i / 2][j] + (i % 2) * 2;
            if (col < N) store_pair(y, h, bias, int64_t(row) * N + col, col, d[0], d[1]);
        }
    }
}

template <int BM, int BN, int BK, int WM, int WN, int Stages, class Y>
void launch_gemm(const bf16* x, const bf16* w, Y* y, int M, int N, int K, cudaStream_t stream,
                 const bf16* h = nullptr, const bf16* bias = nullptr) {
    dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    constexpr int threads = (BM / WM) * (BN / WN) * 32;
    gemm_kernel<BM, BN, BK, WM, WN, Stages><<<grid, threads, 0, stream>>>(x, w, y, M, N, K, h, bias);
}

// Y[M, N] = X[M, K] W[N, K]^T + bias[N] + h[M, N]; h and bias can be left out, and h can be Y. N is a multiple of
// 16, K of 64.
template <class Y>
void gemm(const bf16* x, const bf16* w, Y* y, int M, int N, int K, cudaStream_t stream,
          const bf16* h = nullptr, const bf16* bias = nullptr) {
    // Large tiles read less: X once for every BN columns, W once for every BM rows. But a block stays on its SM, and
    // when an SM has only a few, some are done early and wait for the others. So: the largest tile of which every
    // SM gets more than 8, and of which there are two or more along M.
    static const int sms = [] {
        int device = 0, count = 1;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
        return count;
    }();
    const auto enough = [&](int BM, int BN) {
        return M >= 2 * BM && int64_t((M + BM - 1) / BM) * ((N + BN - 1) / BN) > 8 * sms;
    };
    if (M <= 16) {  // decode: nearly all the time goes into reading W, so what counts is many copies on their way
        launch_gemm<16, 16, 64, 16, 16, 5>(x, w, y, M, N, K, stream, h, bias);
    } else if (enough(64, 128)) {
        launch_gemm<64, 128, 32, 32, 64, 4>(x, w, y, M, N, K, stream, h, bias);
    } else if (enough(64, 64)) {
        launch_gemm<64, 64, 64, 32, 32, 3>(x, w, y, M, N, K, stream, h, bias);
    } else {
        launch_gemm<32, 64, 64, 16, 32, 3>(x, w, y, M, N, K, stream, h, bias);
    }
}

}  // namespace
}  // namespace oi
