//! Raw FFI declarations for the OpenInfer CUDA runtime shim
//! (`backends/cuda/include/openinfer/runtime.h`).
//!
//! Empty unless the `cuda` feature is on. Every function returns a `cudaError_t` value, 0 on
//! success. Safe wrappers live in `openinfer-core::device`.

#![allow(non_camel_case_types)]

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::{c_char, c_void};

    pub const OIRT_OK: i32 = 0;
    pub const OIRT_NOT_READY: i32 = 600;
    pub const OIRT_CAPTURE_NONE: i32 = 0;
    pub const OIRT_CAPTURE_ACTIVE: i32 = 1;
    pub const OIRT_CAPTURE_INVALIDATED: i32 = 2;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct oirt_device_info_t {
        pub name: [c_char; 256],
        pub total_bytes: u64,
        pub cc_major: i32,
        pub cc_minor: i32,
        pub sm_count: i32,
    }

    extern "C" {
        pub fn oirt_error_string(code: i32) -> *const c_char;

        pub fn oirt_device_count(count: *mut i32) -> i32;
        pub fn oirt_device_info(device: i32, info: *mut oirt_device_info_t) -> i32;
        pub fn oirt_set_device(device: i32) -> i32;
        pub fn oirt_get_device(device: *mut i32) -> i32;
        pub fn oirt_device_synchronize() -> i32;
        pub fn oirt_mem_info(free_bytes: *mut u64, total_bytes: *mut u64) -> i32;

        pub fn oirt_device_malloc(ptr: *mut *mut c_void, bytes: u64) -> i32;
        pub fn oirt_device_free(ptr: *mut c_void) -> i32;
        pub fn oirt_host_alloc(ptr: *mut *mut c_void, bytes: u64) -> i32;
        pub fn oirt_host_free(ptr: *mut c_void) -> i32;

        pub fn oirt_memcpy_async(dst: *mut c_void, src: *const c_void, bytes: u64, stream: *mut c_void) -> i32;
        pub fn oirt_memset_async(dst: *mut c_void, value: i32, bytes: u64, stream: *mut c_void) -> i32;

        pub fn oirt_stream_create(stream: *mut *mut c_void) -> i32;
        pub fn oirt_stream_destroy(stream: *mut c_void) -> i32;
        pub fn oirt_stream_synchronize(stream: *mut c_void) -> i32;
        pub fn oirt_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;

        pub fn oirt_event_create(event: *mut *mut c_void, enable_timing: i32) -> i32;
        pub fn oirt_event_destroy(event: *mut c_void) -> i32;
        pub fn oirt_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
        pub fn oirt_event_query(event: *mut c_void) -> i32;
        pub fn oirt_event_synchronize(event: *mut c_void) -> i32;
        pub fn oirt_event_elapsed_ms(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;

        pub fn oirt_stream_begin_capture(stream: *mut c_void) -> i32;
        pub fn oirt_stream_capture_status(stream: *mut c_void, status: *mut i32) -> i32;
        pub fn oirt_stream_end_capture(stream: *mut c_void, graph: *mut *mut c_void) -> i32;
        pub fn oirt_graph_instantiate(exec: *mut *mut c_void, graph: *mut c_void) -> i32;
        pub fn oirt_graph_destroy(graph: *mut c_void) -> i32;
        pub fn oirt_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
        pub fn oirt_graph_exec_destroy(exec: *mut c_void) -> i32;
        pub fn oirt_get_last_error() -> i32;

        pub fn oirt_stamp(dst: *mut c_void, stream: *mut c_void) -> i32;
    }
}

#[cfg(feature = "cuda")]
pub use ffi::*;
