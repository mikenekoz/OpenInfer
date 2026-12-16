/* OpenInfer kernel C ABI (draft).
 *
 * The framework ships no kernels. Model authors write them: one op per source file. The
 * framework compiles each file on its own (nvcc, for the local GPU) into one shared library
 * and loads it. The op is declared on the Python side (oi.register_op: a name, the source
 * file, input / output dtypes, attrs layout); that declaration is the source of truth, the
 * name is only a label.
 *
 * An op source file includes this header and defines, at global scope:
 *
 *     OI_EXPORT int32_t oi_run(...);         required
 *     OI_EXPORT size_t  oi_workspace(...);   optional: 0 bytes when absent
 *     OI_EXPORT int32_t oi_init(...);        optional: runs once per op instance
 *     OI_EXPORT int32_t oi_prepare(...);     optional: runs before capture for each graph bucket
 *     OI_EXPORT void    oi_destroy(...);     optional: frees what oi_init created
 *
 * with the signatures declared below. oi_abi_version() is defined by this header.
 *
 * Rules:
 *   - Every struct starts with struct_size; new fields are only appended at the end
 *     (exception: oi_tensor_t is passed as an array on the hot path and stays compact,
 *     without struct_size).
 *   - Kernels never allocate device memory or create streams; the resources they need are
 *     created by the framework and passed in through oi_context_t.
 *   - attrs is a plain C struct whose layout is declared on the Python side (fields in
 *     declaration order, natural C alignment). It has no struct_size header; a kernel should
 *     check attrs_len == sizeof(its attrs struct).
 *
 * CUDA Graph rules (decode steps are captured once at startup and replayed):
 *   - run() may only enqueue work on the given stream: no synchronization, no allocation,
 *     no blocking copies. It must be safe to call while the stream is being captured.
 *   - Anything that changes from step to step (sequence lengths, block tables, positions,
 *     ...) must be read from device tensors. Shapes and attrs are frozen into the graph.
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

/* A communication group, as the rank running the kernel sees it. Created and destroyed by the
 * framework; kernels only use it. Every rank of the group launches the same ops in the same
 * order, so a kernel may call collectives on its stream, during capture too. */
typedef struct {
    uint32_t struct_size;
    int32_t  rank;         /* this process in the group: 0 .. size-1 */
    int32_t  size;         /* ranks in the group, at least 2 */
    void*    handle;       /* the collective library's communicator: ncclComm_t on CUDA */
    /* append only */
} oi_comm_t;

typedef struct {
    uint32_t         struct_size;
    const oi_comm_t* comm;       /* the group this call names; NULL for ops declared without comm */
    void*            op_state;   /* private state returned by the kernel's init */
    /* append only */
} oi_context_t;

typedef struct {
    uint32_t    struct_size;
    int32_t     device;
    const void* attrs;
    size_t      attrs_len;
    /* append only */
} oi_init_args_t;

/* The functions an op source file defines (see the top of this file). */
OI_EXPORT int32_t oi_run(
    const oi_context_t* ctx,
    const oi_tensor_t* inputs,  int32_t n_inputs,
    oi_tensor_t*       outputs, int32_t n_outputs,
    const void* attrs, size_t attrs_len,
    void* workspace,   size_t workspace_bytes,
    void* stream);

/* Workspace bytes for inputs of at most these shapes. */
OI_EXPORT size_t  oi_workspace(const oi_tensor_t* max_inputs, int32_t n_inputs,
                               const void* attrs, size_t attrs_len);
OI_EXPORT int32_t oi_init(const oi_init_args_t* args, void** op_state);

/* Optional. Host-side preparation for one launch shape, outside any CUDA Graph capture: the
 * framework calls it before capturing each graph bucket, once per node, with the tensors that
 * bucket will launch with (shapes, strides, dtypes and addresses; it must not read or write the
 * data, and must not enqueue work). Use it for work that must not happen during capture, e.g.
 * choosing a GEMM algorithm for this shape and caching it in op_state. Shapes run eagerly are not
 * prepared: oi_run prepares those itself. Returns OI_OK or an error code. */
OI_EXPORT int32_t oi_prepare(const oi_context_t* ctx,
                             const oi_tensor_t* inputs, int32_t n_inputs,
                             const oi_tensor_t* outputs, int32_t n_outputs,
                             const void* attrs, size_t attrs_len, size_t workspace_bytes);

OI_EXPORT void    oi_destroy(void* op_state);

/* Defined here, so op files need not: the framework checks it when loading. Weak, so it is
 * harmless if the header ends up in more than one translation unit. Loader tests define
 * OI_NO_ABI_VERSION to provide their own. */
#ifndef OI_NO_ABI_VERSION
OI_EXPORT __attribute__((weak)) uint32_t oi_abi_version(void) { return OPENINFER_KERNEL_ABI_VERSION; }
#endif

#ifdef __cplusplus
}
#endif

#endif /* OPENINFER_KERNEL_ABI_H */
