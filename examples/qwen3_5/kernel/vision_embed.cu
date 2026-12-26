// The patches of images as vectors, with where they are added: y = x weight^T + bias + position embedding.
// The table has these for a square grid; an image's are interpolated between them so that its corners are the
// grid's. `hw` is each patch's row and column. An item is `per_item` patches; image b has the items
// offsets[b] .. offsets[b + 1], and its last patch is the one in its lower right corner, which says how large
// it is.
#include "common.cuh"
#include "gemm.cuh"
#include "vision.cuh"

OI_OP("bf16 x[N, C], bf16 weight[H, C], bf16 bias[H], bf16 table[grid * grid, H], i32 hw[N, 2], i32 offsets[B + 1]"
      " -> bf16 y[N, H]")
OI_ATTRS {
    int32_t grid, per_item;
};

namespace oi {
namespace {

// Map one image coordinate to the two grid lines around it. Pin the far edge to the last line.
struct Between {
    int low, high;
    float part;
};

__device__ Between place(int i, int last, int grid) {
    float at = last && i == last ? float(grid - 1) : float(i * (double(grid - 1) / (last ? last : 1)));
    int low = int(at);
    return {low, min(low + 1, grid - 1), at - low};
}

// One block per patch. Bilinearly interpolate its learned position, then add it to the projected pixels.
// The position and the biased projection each round to bf16 before the sum.
__global__ void add_position(bf16* y, const bf16* table, const int32_t* hw, const int32_t* offsets,
                             int H, int images, int grid, int per_item) {
    int row = blockIdx.x;
    int image = image_of(row / per_item, offsets, images);
    const int32_t* corner = hw + 2 * (offsets[image + 1] * per_item - 1);
    Between v = place(hw[2 * row], corner[0], grid), u = place(hw[2 * row + 1], corner[1], grid);
    const bf16* rows[4] = {table + (v.low * grid + u.low) * H, table + (v.low * grid + u.high) * H,
                           table + (v.high * grid + u.low) * H, table + (v.high * grid + u.high) * H};
    float weight[4] = {(1 - v.part) * (1 - u.part), (1 - v.part) * u.part, v.part * (1 - u.part), v.part * u.part};
    y += row * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float sum = 0.f;
        for (int j = 0; j < 4; ++j) sum += weight[j] * to_f32(rows[j][i]);
        y[i] = from_f32<bf16>(to_f32(y[i]) + to_f32(from_f32<bf16>(sum)));
    }
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    int N = in[0].shape[0], C = in[0].shape[1], H = in[1].shape[0], images = in[5].shape[0] - 1;
    if (C % 64 || H % 16 || a.grid < 1 || a.per_item < 1 || N % a.per_item) return OI_ERR_INVALID_ARG;
    if (!N) return OI_OK;

    auto s = static_cast<cudaStream_t>(stream);
    bf16* y = data<bf16>(out[0]);
    gemm(data<bf16>(in[0]), data<bf16>(in[1]), y, N, H, C, s, nullptr, data<bf16>(in[2]));
    add_position<<<N, 256, 0, s>>>(y, data<bf16>(in[3]), data<int32_t>(in[4]), data<int32_t>(in[5]),
                                   H, images, a.grid, a.per_item);
    return launch_status();
}
