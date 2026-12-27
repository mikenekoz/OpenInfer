#pragma once

#include "common.cuh"

namespace pass_q {

// Unsampled rows stay at -1. The engine treats a missing token on a sampling row as an error.
__global__ void order_by_row(const int32_t* ids, const int32_t* tokens, const int32_t* batch_ids,
                             int32_t* next_ids, int32_t slots, int32_t rows) {
    for (int32_t b = threadIdx.x; b < rows; b += blockDim.x) {
        next_ids[b] = -1;
        for (int32_t k = 0; k < slots; ++k) {
            if (ids[k] == batch_ids[b]) {
                next_ids[b] = tokens[k];
                break;
            }
        }
    }
}

}  // namespace pass_q
