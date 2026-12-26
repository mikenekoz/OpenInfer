// The tokens of a step that belong to one rank, packed row after row: `offsets` are those of the rows,
// `sample` the token each samples from (-1: none, or for the rank's own, another rank has it), `own_slots` in
// the rank's own part of each page. There is room for as many as a rank can have; what is left over is
// padding: id 0, position 0, slot -1.
#include "striped.cuh"

OI_OP("i32 ids[N], i32 positions[N], i32 offsets[B + 1], i32 slots[N], i32 sample[B] -> "
      "i32 own_ids[(N // (size * block) + B) * block], i32 own_positions[(N // (size * block) + B) * block],"
      "i32 own_offsets[B + 1], i32 own_slots[(N // (size * block) + B) * block], i32 own_sample[B]")
OI_ATTRS {
    int32_t rank, size, block;
};

namespace oi {
namespace {

__global__ void count_rows(const int32_t* positions, const int32_t* offsets, const int32_t* sample, int64_t rows,
                           Stripe own, int32_t* own_offsets, int32_t* own_sample) {
    int64_t at = 0;
    for (int64_t b = 0; b < rows; ++b) {
        own_offsets[b] = static_cast<int32_t>(at);
        const int64_t n = offsets[b + 1] - offsets[b];
        const int64_t start = n > 0 ? positions[offsets[b]] : 0;
        const int32_t s = sample[b];
        const int64_t p = s < 0 ? 0 : positions[s];
        own_sample[b] = s >= 0 && own.has(p) ? static_cast<int32_t>(at + own.before(p) - own.before(start)) : -1;
        at += own.before(start + n) - own.before(start);
    }
    own_offsets[rows] = static_cast<int32_t>(at);
}

__global__ void pick_tokens(const int32_t* ids, const int32_t* positions, const int32_t* offsets, const int32_t* slots,
                            const int32_t* own_offsets, int64_t rows, int64_t room, Stripe own, int32_t* own_ids,
                            int32_t* own_positions, int32_t* own_slots) {
    for (int64_t n = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; n < room; n += int64_t(gridDim.x) * blockDim.x) {
        const int64_t b = row_of(own_offsets, rows, n);
        if (b == rows) {
            own_ids[n] = 0, own_positions[n] = 0, own_slots[n] = -1;
            continue;
        }
        const int64_t start = positions[offsets[b]];
        const int64_t p = own.position(own.before(start) + n - own_offsets[b]);
        const int64_t t = offsets[b] + p - start;
        own_ids[n] = ids[t], own_positions[n] = static_cast<int32_t>(p), own_slots[n] = own.slot(slots[t]);
    }
}

}  // namespace
}  // namespace oi

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void*, size_t, void* stream) {
    using namespace oi;
    const auto& a = *static_cast<const oi_attrs*>(attrs);
    if (a.rank < 0 || a.rank >= a.size) return OI_ERR_INVALID_ARG;
    const int64_t rows = in[4].shape[0], room = out[0].shape[0];
    const Stripe own{a.rank, a.size, a.block};
    const auto s = static_cast<cudaStream_t>(stream);
    const auto x = [&](int i) { return data<int32_t>(in[i]); };
    const auto y = [&](int i) { return data<int32_t>(out[i]); };
    count_rows<<<1, 1, 0, s>>>(x(1), x(2), x(4), rows, own, y(2), y(4));
    pick_tokens<<<static_cast<unsigned>(room / 256 + 1), 256, 0, s>>>(x(0), x(1), x(2), x(3), y(2), rows, room, own, y(0),
                                                                      y(1), y(3));
    return launch_status();
}
