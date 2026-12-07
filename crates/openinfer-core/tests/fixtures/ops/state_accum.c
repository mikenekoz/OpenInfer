/* state_accum_f32: a toy recurrent op with per-sequence state in a cache pool.
 *
 *   inputs:  x [T, W], cu_seqlens [B+1] i32, in_slots [B] i32, out_slots [B] i32
 *   outputs: state [U, W] (cache part, unit stride = stride[0]), y [T, W]
 *
 * For sequence b: s = in_slots[b] < 0 ? 0 : state[in_slots[b]]; for each of its tokens
 * s = 0.5 * s + x_t and y_t = s; then s goes to state[out_slots[b]] unless it is -1. */
#include <string.h>

#include "common.h"

#define MAX_W 64

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                         void* stream) {
    (void)ctx; (void)attrs; (void)ws; (void)ws_bytes; (void)stream;
    if (n_in != 4 || n_out != 2 || attrs_len != 0) return OI_ERR_INVALID_ARG;
    const oi_tensor_t *x = &in[0], *cu = &in[1], *ins = &in[2], *outs = &in[3], *st = &out[0], *y = &out[1];
    if (x->ndim != 2 || st->ndim != 2 || x->shape[1] != st->shape[1] || x->shape[1] > MAX_W) return OI_ERR_INVALID_ARG;
    const int64_t w = x->shape[1], units = st->shape[0], unit_stride = st->stride[0];
    const int64_t b_count = ins->shape[0];
    const int32_t* cuv = cu->data;
    const int32_t* inv = ins->data;
    const int32_t* outv = outs->data;
    const float* xv = x->data;
    float* sv = st->data;
    float* yv = y->data;
    for (int64_t b = 0; b < b_count; ++b) {
        float s[MAX_W] = {0};
        if (inv[b] >= units || outv[b] >= units) return OI_ERR_INVALID_ARG;
        if (inv[b] >= 0) memcpy(s, sv + inv[b] * unit_stride, (size_t)w * sizeof(float));
        for (int32_t t = cuv[b]; t < cuv[b + 1]; ++t) {
            for (int64_t j = 0; j < w; ++j) {
                s[j] = 0.5f * s[j] + xv[t * w + j];
                yv[t * w + j] = s[j];
            }
        }
        if (outv[b] >= 0) memcpy(sv + outv[b] * unit_stride, s, (size_t)w * sizeof(float));
    }
    return OI_OK;
}
