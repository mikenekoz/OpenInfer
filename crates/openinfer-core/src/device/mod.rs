//! Kernel implementation of the device and memory primitive.

pub mod backend;
mod arena;

pub use arena::{ArenaError, DeviceArena, HostArena};
pub use backend::{BackendError, DeviceInfo};
