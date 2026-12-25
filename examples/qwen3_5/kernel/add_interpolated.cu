// add_interpolated (f32, f16, bf16): add to each row a weighted sum of rows of a table, such as
// learned position embeddings interpolated to an image's grid
//   inputs: x [N, H], table [R, H] (same float dtype), index [N, K] (i32), weight [N, K] (f32)
//   outputs: y [N, H] (may alias x). Everything contiguous; indices outside the table count as 0.
#include "common.cuh"

namespace oi {
namespace {

constexpr int kThreads = 256;

template <class T>
__global__ void add_interpolated_kernel(const T* x, const T* __restrict__ table,
                                        const int32_t* __restrict__ index,
                                        const float* __restrict__ weight, T* y, int64_t h,
                                        int64_t rows, int64_t k) {
    const int64_t row = blockIdx.x;
    for (int64_t i = threadIdx.x; i < h; i += kThreads) {
        float sum = 0.f;
        for (int64_t j = 0; j < k; ++j) {
            const int32_t r = index[row * k + j];
            if (r >= 0 && r < rows) sum += weight[row * k + j] * to_f32(table[r * h + i]);
        }
        y[row * h + i] = from_f32<T>(to_f32(x[row * h + i]) + to_f32(from_f32<T>(sum)));
    }
}

template <class T>
int32_t run_add_interpolated(const oi_tensor_t* in, oi_tensor_t* out, cudaStream_t stream) {
    const oi_tensor_t &x = in[0], &table = in[1], &index = in[2], &weight = in[3], &y = out[0];
    if (table.dtype != x.dtype || y.dtype != x.dtype || index.dtype != OI_DTYPE_I32 ||
        weight.dtype != OI_DTYPE_F32 || x.ndim != 2 || table.ndim != 2 || index.ndim != 2 ||
        !same_shape(x, y) || !same_shape(index, weight) || table.shape[1] != x.shape[1] ||
        index.shape[0] != x.shape[0] || !is_contiguous(x) || !is_contiguous(table) ||
        !is_contiguous(index) || !is_contiguous(weight) || !is_contiguous(y))
        return OI_ERR_INVALID_ARG;
    if (numel(x) == 0) return OI_OK;
    add_interpolated_kernel<T><<<static_cast<unsigned>(x.shape[0]), kThreads, 0, stream>>>(
        static_cast<const T*>(x.data), static_cast<const T*>(table.data),
        static_cast<const int32_t*>(index.data), static_cast<const float*>(weight.data),
        static_cast<T*>(y.data), x.shape[1], table.shape[0], index.shape[1]);
    return launch_status();
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void*, size_t, void*, size_t, void* stream) {
    if (n_in != 4 || n_out != 1) return OI_ERR_INVALID_ARG;
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_add_interpolated<decltype(t)>(in, out, static_cast<cudaStream_t>(stream));
    });
}
