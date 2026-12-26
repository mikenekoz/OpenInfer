// Where a rank keeps tokens in its part of the pages, -1 for those that belong to others
#include "striped.cuh"

OI_OP("i32 slots[N] -> i32 own[N]")
OI_ATTRS {
    int32_t rank, size, block;
};

namespace {
__global__ void own_slots(const int32_t* slots, int32_t* own, int64_t n, oi::Stripe stripe) {
    for (int64_t t = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; t < n; t += int64_t(gridDim.x) * blockDim.x)
        own[t] = stripe.slot(slots[t]);
}
}  // namespace

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    const int64_t n = in[0].shape[0];
    own_slots<<<static_cast<unsigned>(n / 256 + 1), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        oi::data<int32_t>(in[0]), oi::data<int32_t>(out[0]), n, oi::Stripe{a.rank, a.size, a.block});
    return oi::launch_status();
}
