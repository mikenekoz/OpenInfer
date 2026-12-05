/* Shared helpers of the loader test ops. These are CPU ops on host memory, built with the
 * system C compiler, so the loader tests run without a GPU. */
#ifndef FIXTURE_COMMON_H
#define FIXTURE_COMMON_H

#include "openinfer/kernel_abi.h"

static int64_t numel(const oi_tensor_t* t) {
    int64_t n = 1;
    for (int32_t i = 0; i < t->ndim; ++i) n *= t->shape[i];
    return n;
}

#endif
