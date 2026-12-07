// Shared helpers of the Qwen3.5 ops: dtype mapping and dispatch, conversions, tensor checks,
// block reductions. Each op is one .cu file next to this one; the framework compiles every
// file on its own and adds the include path of openinfer/kernel_abi.h.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "openinfer/kernel_abi.h"

namespace oi {

// ---------- dtype: C++ type <-> OI_DTYPE_* ----------

template <class T> struct DTypeOf;
template <> struct DTypeOf<float>         { static constexpr int32_t value = OI_DTYPE_F32; };
template <> struct DTypeOf<__half>        { static constexpr int32_t value = OI_DTYPE_F16; };
template <> struct DTypeOf<__nv_bfloat16> { static constexpr int32_t value = OI_DTYPE_BF16; };
template <> struct DTypeOf<int32_t>       { static constexpr int32_t value = OI_DTYPE_I32; };

// Calls f(T{}) with T the C++ type of a floating-point dtype code, so one op file serves
// every float dtype: `return dispatch_float(x.dtype, [&](auto t) { return run<decltype(t)>(...); });`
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

// ---------- tensor checks (host side, before launch) ----------

inline int64_t numel(const oi_tensor_t& t) {
    int64_t n = 1;
    for (int32_t i = 0; i < t.ndim; ++i) n *= t.shape[i];
    return n;
}

// An empty tensor has no elements to be out of place, so it always is.
inline bool is_contiguous(const oi_tensor_t& t) {
    if (numel(t) == 0) return true;
    int64_t expect = 1;
    for (int32_t i = t.ndim - 1; i >= 0; --i) {
        if (t.shape[i] != 1 && t.stride[i] != expect) return false;
        expect *= t.shape[i];
    }
    return true;
}

// A cache part: [units, *unit shape], units stride[0] apart (pools may pad units), each unit
// contiguous.
inline bool is_cache_part(const oi_tensor_t& t) {
    int64_t inner = 1;
    for (int32_t i = t.ndim - 1; i >= 1; --i) {
        if (t.stride[i] != inner) return false;
        inner *= t.shape[i];
    }
    return t.ndim >= 1 && t.stride[0] >= inner;
}

// Paged K and V caches: two cache parts of the same [units, block_size, heads, dim] shape.
inline bool valid_kv_caches(const oi_tensor_t& k, const oi_tensor_t& v) {
    if (k.ndim != 4 || v.ndim != 4 || !is_cache_part(k) || !is_cache_part(v)) return false;
    for (int32_t i = 0; i < 4; ++i)
        if (k.shape[i] != v.shape[i]) return false;
    return true;
}

inline int64_t last_dim(const oi_tensor_t& t) { return t.ndim > 0 ? t.shape[t.ndim - 1] : 1; }

inline bool same_shape(const oi_tensor_t& a, const oi_tensor_t& b) {
    if (a.ndim != b.ndim) return false;
    for (int32_t i = 0; i < a.ndim; ++i)
        if (a.shape[i] != b.shape[i]) return false;
    return true;
}

// Every tensor's dtype matches the declaration. Cheap host-side guard against a Python
// declaration that disagrees with the kernel.
inline bool dtypes_are(const oi_tensor_t* ts, int32_t n, int32_t code) {
    for (int32_t i = 0; i < n; ++i)
        if (ts[i].dtype != code) return false;
    return true;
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
