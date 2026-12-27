/* stream_probe_f32: CPU test fixture that records which raw stream handle each launch received,
 * computes out[i] = in[i] + delta, and optionally returns OI_ERR_INVALID_ARG when fail != 0 or
 * calls a registered callback (e.g. to simulate capture invalidation). */
#include <stdint.h>

#include "common.h"

typedef struct {
    int32_t tag;
    float delta;
    int32_t fail;
} probe_attrs_t;

typedef void (*probe_hook_t)(int32_t tag, void* stream, size_t ws_bytes);
static _Thread_local probe_hook_t g_hook = NULL;

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n, const void* attrs, size_t len) {
    (void)n; (void)attrs; (void)len;
    return (size_t)numel(&max_inputs[0]) * sizeof(float);
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                         void* stream) {
    (void)ctx; (void)ws; (void)n_out; (void)attrs_len;
    const probe_attrs_t* a = (const probe_attrs_t*)attrs;
    if (g_hook) g_hook(a->tag, stream, ws_bytes);
    if (a->fail) return OI_ERR_INVALID_ARG;
    const float* src = (const float*)in[0].data;
    float* dst = (float*)out[0].data;
    int64_t count = numel(&out[0]);
    for (int64_t i = 0; i < count; ++i) {
        float acc = src[i] + a->delta;
        for (int32_t k = 1; k < n_in; ++k) {
            acc += ((const float*)in[k].data)[i];
        }
        dst[i] = acc;
    }
    return OI_OK;
}

OI_EXPORT void fixture_set_probe_hook(probe_hook_t f) { g_hook = f; }
