/* counter_i32: stateful. oi_init reads the start value from attrs; every run writes the counter
 * into out[0] and increments it; oi_destroy frees the state. Workspace: 4 bytes per input
 * element. Preparing a shape sets the counter to start + input elements. */
#include <stdlib.h>

#include "common.h"

static _Thread_local int g_destroyed = 0;
typedef void (*observer_t)(uint8_t call, int32_t start, int64_t elements, size_t workspace_bytes);
static _Thread_local observer_t observer;

OI_EXPORT int32_t oi_init(const oi_init_args_t* args, void** state) {
    if (args->attrs_len != sizeof(int32_t)) return OI_ERR_INVALID_ARG;
    int32_t* s = malloc(sizeof(int32_t));
    *s = *(const int32_t*)args->attrs;
    *state = s;
    return OI_OK;
}

OI_EXPORT void oi_destroy(void* state) {
    free(state);
    ++g_destroyed;
}

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n, const void* attrs, size_t len) {
    (void)attrs; (void)len;
    return n == 1 ? (size_t)numel(&max_inputs[0]) * 4 : 0;
}

OI_EXPORT int32_t oi_prepare(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, const oi_tensor_t* out,
                             int32_t n_out, const void* attrs, size_t attrs_len, size_t ws_bytes) {
    if (n_in != 1 || n_out != 1 || attrs_len != sizeof(int32_t) || numel(out) != 1 ||
        ws_bytes < oi_workspace(in, n_in, attrs, attrs_len)) return OI_ERR_INVALID_ARG;
    int32_t start = *(const int32_t*)attrs;
    *(int32_t*)ctx->op_state = start + (int32_t)numel(in);
    if (observer) observer('P', start, numel(in), ws_bytes);
    return OI_OK;
}

OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                         void* stream) {
    (void)attrs_len; (void)ws; (void)stream;
    if (n_in != 1 || n_out != 1 || ctx->op_state == NULL) return OI_ERR_INVALID_ARG;
    int32_t* s = ctx->op_state;
    if (observer) observer('R', *(const int32_t*)attrs, numel(in), ws_bytes);
    *(int32_t*)out[0].data = (*s)++;
    return OI_OK;
}

/* test hooks */
OI_EXPORT int fixture_destroyed_count(void) { return g_destroyed; }
OI_EXPORT void fixture_observe(observer_t f) { observer = f; }
