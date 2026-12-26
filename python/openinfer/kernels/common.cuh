// Shared helpers of the framework's own ops, which communicate: sizes and dtypes.
#pragma once

#include <cstdint>
#include <limits>

#include <cuda_runtime.h>
#include <nccl.h>

#include "openinfer/kernel_abi.h"

namespace oi {

// Elements of the first `dims` dimensions; false if a dimension is negative or the product too large.
inline bool count(const oi_tensor_t& t, int32_t dims, int64_t& out) {
    if (t.ndim < 0 || t.ndim > OPENINFER_MAX_DIMS || dims > t.ndim) return false;
    int64_t n = 1;
    for (int32_t i = 0; i < dims; ++i) {
        if (t.shape[i] < 0) return false;
        if (t.shape[i] > 0 && n > std::numeric_limits<int64_t>::max() / t.shape[i]) return false;
        n *= t.shape[i];
    }
    out = n;
    return true;
}

// The bytes of a contiguous tensor, of any dtype; packed elements fill whole bytes.
inline bool byte_count(const oi_tensor_t& t, int64_t& out) {
    int64_t n = 0, bits = 0;
    if (!count(t, t.ndim, n)) return false;
    switch (t.dtype) {
        case OI_DTYPE_I64: bits = 64; break;
        case OI_DTYPE_F32: case OI_DTYPE_I32: bits = 32; break;
        case OI_DTYPE_F16: case OI_DTYPE_BF16: bits = 16; break;
        case OI_DTYPE_F8E4M3: case OI_DTYPE_F8E5M2: case OI_DTYPE_F8E8M0:
        case OI_DTYPE_I8: case OI_DTYPE_U8: case OI_DTYPE_BOOL: bits = 8; break;
        case OI_DTYPE_F4E2M1: case OI_DTYPE_I4: case OI_DTYPE_U4: bits = 4; break;
        default: return false;
    }
    if (n > (std::numeric_limits<int64_t>::max() - 7) / bits) return false;
    out = (n * bits + 7) / 8;
    return true;
}

inline bool nccl_dtype(int32_t code, ncclDataType_t& out, size_t& bytes) {
    switch (code) {
        case OI_DTYPE_F32: out = ncclFloat32; bytes = 4; return true;
        case OI_DTYPE_F16: out = ncclFloat16; bytes = 2; return true;
        case OI_DTYPE_BF16: out = ncclBfloat16; bytes = 2; return true;
        case OI_DTYPE_I32: out = ncclInt32; bytes = 4; return true;
        default: return false;
    }
}

inline int32_t launch_status() {
    return cudaGetLastError() == cudaSuccess ? OI_OK : OI_ERR_CUDA;
}

}  // namespace oi
