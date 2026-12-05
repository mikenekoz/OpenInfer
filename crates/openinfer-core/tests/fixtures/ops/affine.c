/* affine_f32: y[i] = x[i] * scale + (use_bias ? bias : 0) + offsets[i % 3]
 * An awkward attrs layout on purpose, to check the Rust-side packing. */
#include <stdbool.h>

#include "common.h"

typedef struct {
    bool    use_bias;
    double  scale;
    int32_t offsets[3];
    float   bias;
} affine_attrs_t;

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                         void* stream) {
    (void)ctx; (void)ws; (void)ws_bytes; (void)stream;
    if (n_in != 1 || n_out != 1 || attrs_len != sizeof(affine_attrs_t)) return OI_ERR_INVALID_ARG;
    const affine_attrs_t* a = attrs;
    const float* x = in[0].data;
    float* y = out[0].data;
    for (int64_t i = 0; i < numel(&out[0]); ++i)
        y[i] = (float)(x[i] * a->scale) + (a->use_bias ? a->bias : 0.f) + (float)a->offsets[i % 3];
    return OI_OK;
}

/* test hook */
OI_EXPORT size_t fixture_sizeof_affine_attrs(void) { return sizeof(affine_attrs_t); }
