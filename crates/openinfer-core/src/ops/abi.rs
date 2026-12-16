//! Rust mirror of the kernel C ABI (`backends/cuda/include/openinfer/kernel_abi.h`).

use std::ffi::c_void;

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

pub type PrepareFn = unsafe extern "C" fn(
    ctx: *const Context,
    inputs: *const TensorDesc,
    n_inputs: i32,
    outputs: *const TensorDesc,
    n_outputs: i32,
    attrs: *const c_void,
    attrs_len: usize,
    workspace_bytes: usize,
) -> i32;

pub type DestroyFn = unsafe extern "C" fn(op_state: *mut c_void);

pub type AbiVersionFn = unsafe extern "C" fn() -> u32;

/// `oi_comm_t`
#[repr(C)]
#[derive(Debug)]
pub struct Comm {
    pub struct_size: u32,
    pub rank: i32,
    pub size: i32,
    pub handle: *mut c_void,
}

impl Comm {
    pub fn new(rank: u32, size: u32, handle: *mut c_void) -> Self {
        Self { struct_size: std::mem::size_of::<Self>() as u32, rank: rank as i32, size: size as i32, handle }
    }
}

/// `oi_context_t`
#[repr(C)]
pub struct Context {
    pub struct_size: u32,
    /// Null for ops declared without `comm`.
    pub comm: *const Comm,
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
