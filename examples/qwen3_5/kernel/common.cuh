// Shared helpers of the Qwen3.5 ops: one kernel for several float types, conversions, block reductions.
// Each op is one .cu file next to this one; the framework compiles every file on its own and adds the
// include path of openinfer/kernel_abi.h.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "openinfer/kernel_abi.h"

namespace oi {

using bf16 = __nv_bfloat16;

// ---------- types ----------

// Calls f(T{}) with T the C++ type of a floating-point dtype code, so one op file serves
// every float dtype.
template <class F>
int32_t dispatch_float(int32_t code, F&& f) {
    switch (code) {
        case OI_DTYPE_F32: return f(float{});
        case OI_DTYPE_F16: return f(__half{});
        case OI_DTYPE_BF16: return f(__nv_bfloat16{});
        default: return OI_ERR_INVALID_ARG;
    }
}

// All math is done in fp32
__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <class T> __device__ __forceinline__ T from_f32(float x);
template <> __device__ __forceinline__ float from_f32<float>(float x) { return x; }
template <> __device__ __forceinline__ __half from_f32<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

// ---------- tensors, on the host side ----------

template <class T>
T* data(const oi_tensor_t& t) { return static_cast<T*>(t.data); }

inline int64_t numel(const oi_tensor_t& t) {
    int64_t n = 1;
    for (int32_t i = 0; i < t.ndim; ++i) n *= t.shape[i];
    return n;
}

inline int32_t launch_status() {
    return cudaGetLastError() == cudaSuccess ? OI_OK : OI_ERR_CUDA;
}

// ---------- block reductions ----------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// blockDim.x must be a multiple of 32 and at most 1024; the result is broadcast to all threads
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const int n_warps = blockDim.x >> 5;
    v = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    v = smem[0];
    __syncthreads();   // allows calling it again in the same kernel
    return v;
}

}  // namespace oi
