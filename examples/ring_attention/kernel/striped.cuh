// Which tokens belong to which rank: runs of `block` tokens in turn, by position. Rank r of `size` has the
// positions p with p / block % size == r; `mine` counts and numbers them.
#pragma once

#include "../../qwen3_5/kernel/common.cuh"

namespace oi {

struct Stripe {
    int64_t rank, size, block;

    __host__ __device__ bool has(int64_t p) const { return p / block % size == rank; }
    // how many of the positions 0 .. p (exclusive) are mine
    __host__ __device__ int64_t before(int64_t p) const {
        const int64_t period = size * block, rest = p % period - rank * block;
        return p / period * block + (rest < 0 ? 0 : rest < block ? rest : block);
    }
    // the position of my token number i
    __host__ __device__ int64_t position(int64_t i) const {
        return i / block * (size * block) + rank * block + i % block;
    }
    // Pages have size * block tokens, of which every rank stores its own run: a slot (page * tokens per
    // page + offset) of the whole page -> the slot in my part of it, -1 if it is not mine.
    __host__ __device__ int32_t slot(int32_t s) const {
        if (s < 0) return -1;
        const int64_t period = size * block, page = s / period, offset = s % period;
        return offset / block == rank ? static_cast<int32_t>(page * block + offset % block) : -1;
    }
};

// The row that packed token n is in: offsets[row] <= n < offsets[row + 1]; rows if it is padding.
__host__ __device__ inline int64_t row_of(const int32_t* offsets, int64_t rows, int64_t n) {
    if (n >= offsets[rows]) return rows;
    int64_t low = 0, high = rows;
    while (high - low > 1) {
        const int64_t mid = (low + high) / 2;
        if (offsets[mid] <= n) low = mid; else high = mid;
    }
    return low;
}

}  // namespace oi
