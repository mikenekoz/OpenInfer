/* OpenInfer 算子 C ABI（草案）
 *
 * 规则：
 *   - 所有结构体首字段为 struct_size，新字段只能追加在末尾；
 *   - 每个算子包导出 oi_abi_version() 与 oi_kernel_package()；
 *   - 算子不分配显存、不创建 stream，所需资源由框架经 oi_context_t 传入。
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

typedef struct {
    void*   data;
    int64_t shape[OPENINFER_MAX_DIMS];
    int64_t stride[OPENINFER_MAX_DIMS];
    int32_t ndim;
    int32_t dtype;
} oi_tensor_t;

typedef struct oi_comm oi_comm_t;   /* 由框架创建的通信器，对算子不透明 */

typedef struct {
    uint32_t   struct_size;
    oi_comm_t* comm;       /* 框架按模块声明的通信组创建 */
    void*      op_state;   /* 算子 init 返回的私有状态 */
    /* 只在末尾追加 */
} oi_context_t;

typedef struct {
    uint32_t    struct_size;
    int32_t     device;
    const void* attrs;
    size_t      attrs_len;
    /* 只在末尾追加 */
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

/* 一个已注册算子的条目；元数据字段待定（类型、形状约束、dtype、架构、所需资源） */
typedef struct {
    uint32_t        struct_size;
    const char*     name;        /* 注册名，模型按此引用 */
    const char*     op_type;     /* 如 "gqa_attention" */
    oi_op_fn        run;
    oi_workspace_fn workspace;   /* 可为 NULL，视为 0 */
    oi_init_fn      init;        /* 可为 NULL */
    oi_destroy_fn   destroy;     /* 可为 NULL */
    /* 只在末尾追加 */
} oi_op_entry_t;

/* 算子包导出 */
uint32_t             oi_abi_version(void);
const oi_op_entry_t* oi_kernel_package(uint32_t abi_version, int32_t* count);

#ifdef __cplusplus
}
#endif

#endif /* OPENINFER_KERNEL_ABI_H */
