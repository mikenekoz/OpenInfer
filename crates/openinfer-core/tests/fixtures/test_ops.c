/* A tiny CPU kernel package used by the kernel loader tests. Kernels work on host memory.
 *
 * Build variants (-D...):
 *   BAD_VERSION  oi_abi_version() returns a version the framework does not support
 *   DUP_NAME     two entries share a name
 *   NULL_RUN     an entry without a run function
 */
#include <stdbool.h>
#include <stdlib.h>

#include "openinfer/kernel_abi.h"

static int64_t numel(const oi_tensor_t* t) {
    int64_t n = 1;
    for (int32_t i = 0; i < t->ndim; ++i) n *= t->shape[i];
    return n;
}

/* add_f32: c = a + b */
static int32_t run_add(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                       int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                       void* stream) {
    (void)ctx; (void)attrs; (void)ws; (void)ws_bytes; (void)stream;
    if (n_in != 2 || n_out != 1 || attrs_len != 0) return OI_ERR_INVALID_ARG;
    if (in[0].dtype != OI_DTYPE_F32 || in[1].dtype != OI_DTYPE_F32 || out[0].dtype != OI_DTYPE_F32)
        return OI_ERR_INVALID_ARG;
    const float* a = in[0].data;
    const float* b = in[1].data;
    float* c = out[0].data;
    for (int64_t i = 0; i < numel(&out[0]); ++i) c[i] = a[i] + b[i];
    return OI_OK;
}

/* affine_f32: y[i] = x[i] * scale + (use_bias ? bias : 0) + offsets[i % 3]
 * An awkward layout on purpose, to check the Rust-side packing. */
typedef struct {
    bool    use_bias;
    double  scale;
    int32_t offsets[3];
    float   bias;
} affine_attrs_t;

static int32_t run_affine(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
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

/* counter_i32: stateful. init reads the start value from attrs; every run writes the counter
 * into out[0] and increments it; destroy frees the state. Workspace = 4 bytes per input element. */
static int g_destroyed = 0;

static int32_t init_counter(const oi_init_args_t* args, void** state) {
    if (args->attrs_len != sizeof(int32_t)) return OI_ERR_INVALID_ARG;
    int32_t* s = malloc(sizeof(int32_t));
    *s = *(const int32_t*)args->attrs;
    *state = s;
    return OI_OK;
}

static void destroy_counter(void* state) {
    free(state);
    ++g_destroyed;
}

static size_t workspace_counter(const oi_tensor_t* max_inputs, int32_t n, const void* attrs, size_t len) {
    (void)attrs; (void)len;
    return n == 1 ? (size_t)numel(&max_inputs[0]) * 4 : 0;
}

static int32_t run_counter(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                           int32_t n_out, const void* attrs, size_t attrs_len, void* ws, size_t ws_bytes,
                           void* stream) {
    (void)in; (void)attrs; (void)attrs_len; (void)ws; (void)ws_bytes; (void)stream;
    if (n_in != 1 || n_out != 1 || ctx->op_state == NULL) return OI_ERR_INVALID_ARG;
    int32_t* s = ctx->op_state;
    *(int32_t*)out[0].data = (*s)++;
    return OI_OK;
}

#define ENTRY(n, r, w, i, d) {sizeof(oi_op_entry_t), n, r, w, i, d}

static const oi_op_entry_t k_entries[] = {
    ENTRY("add_f32", run_add, NULL, NULL, NULL),
    ENTRY("affine_f32", run_affine, NULL, NULL, NULL),
    ENTRY("counter_i32", run_counter, workspace_counter, init_counter, destroy_counter),
#ifdef DUP_NAME
    ENTRY("add_f32", run_add, NULL, NULL, NULL),
#endif
#ifdef NULL_RUN
    ENTRY("broken", NULL, NULL, NULL, NULL),
#endif
};

OI_EXPORT uint32_t oi_abi_version(void) {
#ifdef BAD_VERSION
    return 999;
#else
    return OPENINFER_KERNEL_ABI_VERSION;
#endif
}

OI_EXPORT const oi_op_entry_t* oi_kernel_package(uint32_t abi_version, int32_t* count) {
    if (abi_version != OPENINFER_KERNEL_ABI_VERSION) {
        *count = 0;
        return NULL;
    }
    *count = (int32_t)(sizeof(k_entries) / sizeof(k_entries[0]));
    return k_entries;
}

/* Test hooks */
OI_EXPORT int fixture_destroyed_count(void) { return g_destroyed; }
OI_EXPORT size_t fixture_sizeof_tensor(void) { return sizeof(oi_tensor_t); }
OI_EXPORT size_t fixture_sizeof_affine_attrs(void) { return sizeof(affine_attrs_t); }
