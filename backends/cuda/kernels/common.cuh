// Shared helpers of the official kernel package: dtype mapping, conversions, tensor checks,
// registration helpers, block reductions.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <vector>

#include "openinfer/kernel_abi.h"

namespace oi {

// ---------- dtype: C++ type <-> OI_DTYPE_* ----------

template <class T> struct DTypeOf;
template <> struct DTypeOf<float>         { static constexpr int32_t value = OI_DTYPE_F32; };
template <> struct DTypeOf<__half>        { static constexpr int32_t value = OI_DTYPE_F16; };
template <> struct DTypeOf<__nv_bfloat16> { static constexpr int32_t value = OI_DTYPE_BF16; };
template <> struct DTypeOf<int32_t>       { static constexpr int32_t value = OI_DTYPE_I32; };

// Expands X(C++ type, registered-name suffix) for every floating-point type
#define OI_FOR_EACH_FLOAT(X) \
    X(float, f32)            \
    X(__half, f16)           \
    X(__nv_bfloat16, bf16)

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

inline bool is_contiguous(const oi_tensor_t& t) {
    int64_t expect = 1;
    for (int32_t i = t.ndim - 1; i >= 0; --i) {
        if (t.shape[i] != 1 && t.stride[i] != expect) return false;
        expect *= t.shape[i];
    }
    return true;
}

inline int64_t last_dim(const oi_tensor_t& t) { return t.ndim > 0 ? t.shape[t.ndim - 1] : 1; }

inline int32_t launch_status() {
    return cudaGetLastError() == cudaSuccess ? OI_OK : OI_ERR_CUDA;
}

// ---------- registration helpers ----------

// Signature: input / output dtype lists in static storage, referenced by entry pointers
template <int32_t... Ds> struct DTypes {
    static constexpr int32_t values[sizeof...(Ds)] = {Ds...};
    static constexpr int32_t count = sizeof...(Ds);
};

template <class In, class Out>
inline oi_op_entry_t make_entry(const char* name, const char* op_type, oi_op_fn run) {
    oi_op_entry_t e{};
    e.struct_size = sizeof(oi_op_entry_t);
    e.name = name;
    e.op_type = op_type;
    e.run = run;
    e.input_dtypes = In::values;
    e.n_inputs = In::count;
    e.output_dtypes = Out::values;
    e.n_outputs = Out::count;
    return e;
}

using Registry = std::vector<oi_op_entry_t>;

// Registration functions provided by each kernel file, collected by package.cpp
void register_rmsnorm(Registry& r);
void register_elementwise(Registry& r);
void register_embedding(Registry& r);
void register_argmax(Registry& r);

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
