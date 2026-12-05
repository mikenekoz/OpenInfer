/* OpenInfer kernel C ABI (draft).
 *
 * Rules:
 *   - Every struct starts with struct_size; new fields are only appended at the end
 *     (exception: oi_tensor_t is passed as an array on the hot path and stays compact,
 *     without struct_size).
 *   - Every kernel package exports oi_abi_version() and oi_kernel_package().
 *   - Kernels never allocate device memory or create streams; the resources they need are
 *     created by the framework and passed in through oi_context_t.
 */
#ifndef OPENINFER_KERNEL_ABI_H
#define OPENINFER_KERNEL_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPENINFER_KERNEL_ABI_VERSION 1u
#define OPENINFER_MAX_DIMS 8

#if defined(_WIN32)
#define OI_EXPORT __declspec(dllexport)
#else
#define OI_EXPORT __attribute__((visibility("default")))
#endif

/* Data type codes. Once released a value never changes; new types are only appended.
 * Must match openinfer_api::dtype::DType on the Rust side (checked by a test).
 *
 * 4-bit types (F4E2M1, I4, U4) are packed two per byte: element 2k in the low nibble,
 * element 2k+1 in the high nibble. Shapes and strides stay in elements; the innermost
 * dimension of a packed tensor must have stride 1. */
#define OI_DTYPE_INVALID 0
#define OI_DTYPE_F32     1
#define OI_DTYPE_F16     2
#define OI_DTYPE_BF16    3
#define OI_DTYPE_F8E4M3  4
#define OI_DTYPE_F8E5M2  5
#define OI_DTYPE_I8      6
#define OI_DTYPE_U8      7
#define OI_DTYPE_I32     8
#define OI_DTYPE_I64     9
#define OI_DTYPE_BOOL    10
#define OI_DTYPE_F4E2M1  11   /* FP4, element type of NVFP4 / MXFP4; packed */
#define OI_DTYPE_I4      12   /* signed 4-bit integer; packed */
#define OI_DTYPE_U4      13   /* unsigned 4-bit integer; packed */
#define OI_DTYPE_F8E8M0  14   /* power-of-two scale, MX block-scale type */

/* Kernel return codes */
#define OI_OK              0
#define OI_ERR_INVALID_ARG 1   /* shape, dtype or attrs violate the kernel's contract */
#define OI_ERR_CUDA        2   /* launch failed */
#define OI_ERR_UNSUPPORTED 3

typedef struct {
    void*   data;
    int64_t shape[OPENINFER_MAX_DIMS];
    int64_t stride[OPENINFER_MAX_DIMS];   /* in elements */
    int32_t ndim;
    int32_t dtype;                        /* OI_DTYPE_* */
} oi_tensor_t;

typedef struct oi_comm oi_comm_t;   /* communicator created by the framework; opaque to kernels */

typedef struct {
    uint32_t   struct_size;
    oi_comm_t* comm;       /* created from the communication group the module declares */
    void*      op_state;   /* private state returned by the kernel's init */
    /* append only */
} oi_context_t;

typedef struct {
    uint32_t    struct_size;
    int32_t     device;
    const void* attrs;
    size_t      attrs_len;
    /* append only */
} oi_init_args_t;

typedef int32_t (*oi_op_fn)(
    const oi_context_t* ctx,
    const oi_tensor_t* inputs,  int32_t n_inputs,
    oi_tensor_t*       outputs, int32_t n_outputs,
    const void* attrs, size_t attrs_len,
    void* workspace,   size_t workspace_bytes,
    void* stream);

typedef size_t  (*oi_workspace_fn)(const oi_tensor_t* max_inputs, int32_t n_inputs,
                                   const void* attrs, size_t attrs_len);
typedef int32_t (*oi_init_fn)(const oi_init_args_t* args, void** op_state);
typedef void    (*oi_destroy_fn)(void* op_state);

/* One registered kernel */
typedef struct {
    uint32_t        struct_size;
    const char*     name;          /* registered name models refer to, e.g. "rmsnorm_bf16" */
    const char*     op_type;       /* kernel type, e.g. "rmsnorm" */
    oi_op_fn        run;
    oi_workspace_fn workspace;     /* may be NULL, meaning 0 bytes */
    oi_init_fn      init;          /* may be NULL */
    oi_destroy_fn   destroy;       /* may be NULL */
    const int32_t*  input_dtypes;  /* n_inputs entries, by position, OI_DTYPE_* */
    int32_t         n_inputs;
    const int32_t*  output_dtypes; /* n_outputs entries */
    int32_t         n_outputs;
    const char* const* resources;  /* required resources, e.g. "comm:tp"; may be NULL */
    int32_t         n_resources;
    /* append only */
} oi_op_entry_t;

/* Kernel package exports */
OI_EXPORT uint32_t             oi_abi_version(void);
OI_EXPORT const oi_op_entry_t* oi_kernel_package(uint32_t abi_version, int32_t* count);

#ifdef __cplusplus
}
#endif

#endif /* OPENINFER_KERNEL_ABI_H */
