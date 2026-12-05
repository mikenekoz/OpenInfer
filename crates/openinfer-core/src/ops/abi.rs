//! Rust mirror of the kernel C ABI (`backends/cuda/include/openinfer/kernel_abi.h`).

use std::ffi::{c_char, c_void};

use openinfer_api::ops::TensorDesc;

pub const ABI_VERSION: u32 = 1;

pub const OI_OK: i32 = 0;

pub fn code_name(code: i32) -> &'static str {
    match code {
        0 => "OI_OK",
        1 => "OI_ERR_INVALID_ARG",
        2 => "OI_ERR_CUDA",
        3 => "OI_ERR_UNSUPPORTED",
        _ => "unknown error",
    }
}

pub type OpFn = unsafe extern "C" fn(
    ctx: *const Context,
    inputs: *const TensorDesc,
    n_inputs: i32,
    outputs: *mut TensorDesc,
    n_outputs: i32,
    attrs: *const c_void,
    attrs_len: usize,
    workspace: *mut c_void,
    workspace_bytes: usize,
    stream: *mut c_void,
) -> i32;

pub type WorkspaceFn =
    unsafe extern "C" fn(max_inputs: *const TensorDesc, n_inputs: i32, attrs: *const c_void, attrs_len: usize) -> usize;

pub type InitFn = unsafe extern "C" fn(args: *const InitArgs, op_state: *mut *mut c_void) -> i32;

pub type DestroyFn = unsafe extern "C" fn(op_state: *mut c_void);

pub type AbiVersionFn = unsafe extern "C" fn() -> u32;

pub type PackageFn = unsafe extern "C" fn(abi_version: u32, count: *mut i32) -> *const OpEntry;

/// `oi_context_t`
#[repr(C)]
pub struct Context {
    pub struct_size: u32,
    pub comm: *mut c_void,
    pub op_state: *mut c_void,
}

/// `oi_init_args_t`
#[repr(C)]
pub struct InitArgs {
    pub struct_size: u32,
    pub device: i32,
    pub attrs: *const c_void,
    pub attrs_len: usize,
}

/// `oi_op_entry_t`
#[repr(C)]
pub struct OpEntry {
    pub struct_size: u32,
    pub name: *const c_char,
    pub run: Option<OpFn>,
    pub workspace: Option<WorkspaceFn>,
    pub init: Option<InitFn>,
    pub destroy: Option<DestroyFn>,
}
