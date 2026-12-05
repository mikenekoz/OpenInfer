/* Attrs structs of the official base kernel package.
 *
 * Same rules as kernel_abi.h: struct_size first, new fields only appended at the end.
 * A kernel only reads the fields covered by attrs_len.
 */
#ifndef OPENINFER_OP_ATTRS_H
#define OPENINFER_OP_ATTRS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* rmsnorm: y = x / sqrt(mean(x^2) + eps) * (w + (weight_offset_one ? 1 : 0)) */
typedef struct {
    uint32_t struct_size;
    float    eps;
    int32_t  weight_offset_one;   /* Qwen3.5 stores zero-centered RMSNorm weights: add 1 */
} oi_rmsnorm_attrs_t;

#ifdef __cplusplus
}
#endif

#endif /* OPENINFER_OP_ATTRS_H */
