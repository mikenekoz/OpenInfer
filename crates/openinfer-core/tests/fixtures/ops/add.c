/* add_f32: c = a + b
 *
 * Build variants (-D...):
 *   BAD_VERSION  oi_abi_version() returns a version the framework does not support
 *   NO_RUN       oi_run is missing */
#ifdef BAD_VERSION
#define OI_NO_ABI_VERSION
#endif
#include "common.h"

#ifdef BAD_VERSION
OI_EXPORT uint32_t oi_abi_version(void) { return 999; }
#endif

#ifndef NO_RUN
OI_EXPORT int32_t oi_run(const oi_context_t* ctx, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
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
#endif

/* test hook */
OI_EXPORT size_t fixture_sizeof_tensor(void) { return sizeof(oi_tensor_t); }
