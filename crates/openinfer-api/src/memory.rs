//! Device and memory primitive: the memory handles components see.
//!
//! Memory model (design doc 7.3):
//! - At startup the kernel asks the driver for two large blocks, once each: a device arena
//!   (free device memory × p) and a pinned host arena. No driver-level allocation happens
//!   after that.
//! - Regions are carved from an arena in startup order and never returned: weights →
//!   activations and workspace → KV / state pools. How a region is subdivided is up to its
//!   owner (memory planner, block store, ...).
//! - Every region keeps its arena alive, so an arena always outlives its regions.
//!
//! This module only defines the handles. Arenas are implemented by the kernel
//! (openinfer-core); components cannot create regions themselves.

use std::fmt;
use std::sync::Arc;

/// Default alignment of every carve, in bytes.
pub const DEFAULT_ALIGN: u64 = 256;

/// What a region is used for; drives per-purpose accounting and trace counters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MemTag {
    /// Model weights
    Weights,
    /// Forward activations (reused by the memory planner)
    Activations,
    /// Kernel workspace
    Workspace,
    /// Paged cache groups: attention KV, replay vectors, ...
    Kv,
    /// State cache groups: recurrent and conv state of linear-attention layers, ...
    LinearState,
    /// Vision encoder activations and outputs
    Encoder,
    /// Host <-> device staging (step metadata, input tokens, ...)
    Staging,
    /// Host-memory KV pool
    HostKv,
    /// Workspace of external libraries such as cuBLAS
    Runtime,
    /// Per-step graph inputs on the device (the executor's input slots)
    Inputs,
}

impl fmt::Display for MemTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Usage snapshot of one arena.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemUsage {
    /// Total arena size
    pub capacity: u64,
    /// Bytes carved so far, including alignment padding
    pub used: u64,
    /// Bytes per tag, excluding alignment padding, sorted by tag
    pub by_tag: Vec<(MemTag, u64)>,
}

impl MemUsage {
    pub fn remaining(&self) -> u64 {
        self.capacity - self.used
    }
}

/// A contiguous range of device memory.
///
/// Cheap to clone and to slice; the underlying arena is not freed while any handle exists.
#[derive(Clone)]
pub struct DeviceRegion {
    ptr: u64,
    len: u64,
    tag: MemTag,
    _arena: Arc<dyn Send + Sync>,
}

impl DeviceRegion {
    /// For the kernel's arena only.
    ///
    /// # Safety
    /// `[ptr, ptr + len)` must lie inside device memory owned by `arena` and must not overlap
    /// any other region carved from it.
    #[doc(hidden)]
    pub unsafe fn from_raw_parts(ptr: u64, len: u64, tag: MemTag, arena: Arc<dyn Send + Sync>) -> Self {
        Self { ptr, len, tag, _arena: arena }
    }

    /// Device address.
    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn tag(&self) -> MemTag {
        self.tag
    }

    /// Sub-region `[offset, offset + len)`, or `None` if out of bounds.
    pub fn slice(&self, offset: u64, len: u64) -> Option<DeviceRegion> {
        let end = offset.checked_add(len)?;
        (end <= self.len).then(|| DeviceRegion { ptr: self.ptr + offset, len, ..self.clone() })
    }
}

impl fmt::Debug for DeviceRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DeviceRegion({:#x}, {} B, {})", self.ptr, self.len, self.tag)
    }
}

/// A contiguous range of pinned host memory. Same semantics as [`DeviceRegion`].
#[derive(Clone)]
pub struct HostRegion {
    ptr: *mut u8,
    len: u64,
    tag: MemTag,
    _arena: Arc<dyn Send + Sync>,
}

// A region is only a handle to an address range; synchronizing concurrent access is the
// user's job (usually ordered through streams / events).
unsafe impl Send for HostRegion {}
unsafe impl Sync for HostRegion {}

impl HostRegion {
    /// For the kernel's arena only.
    ///
    /// # Safety
    /// Same as [`DeviceRegion::from_raw_parts`].
    #[doc(hidden)]
    pub unsafe fn from_raw_parts(ptr: *mut u8, len: u64, tag: MemTag, arena: Arc<dyn Send + Sync>) -> Self {
        Self { ptr, len, tag, _arena: arena }
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn tag(&self) -> MemTag {
        self.tag
    }

    /// Sub-region `[offset, offset + len)`, or `None` if out of bounds.
    pub fn slice(&self, offset: u64, len: u64) -> Option<HostRegion> {
        let end = offset.checked_add(len)?;
        // SAFETY: offset <= self.len, so the pointer stays inside the same allocation
        (end <= self.len).then(|| HostRegion { ptr: unsafe { self.ptr.add(offset as usize) }, len, ..self.clone() })
    }

    /// # Safety
    /// No GPU work or other thread may write this memory for the lifetime of the slice.
    pub unsafe fn as_slice(&self) -> &[u8] {
        std::slice::from_raw_parts(self.ptr, self.len as usize)
    }

    /// # Safety
    /// No GPU work or other thread may access this memory, and no other slice may alias it,
    /// for the lifetime of the slice.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut_slice(&self) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.ptr, self.len as usize)
    }
}

impl fmt::Debug for HostRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HostRegion({:p}, {} B, {})", self.ptr, self.len, self.tag)
    }
}
