//! Kernel implementation of the device and memory primitive, and of streams / events.
//!
//! Process and thread model (design doc 3.2): one process per rank and one GPU per process;
//! inside the process only the device thread calls CUDA. The device thread calls [`select`]
//! once at startup and never switches devices afterwards. Objects bound to the device thread
//! ([`Stream`], [`Event`], op instances) are `!Send`, so the compiler keeps them there.

mod arena;
pub mod backend;
mod graph;
mod stream;

pub use arena::{ArenaError, DeviceArena, HostArena};
pub use backend::{BackendError, CaptureStatus, DeviceInfo};
pub use graph::{CudaGraph, GRAPHS_RECORD_WORK};
pub use stream::{Event, Stream};

/// Make `ordinal` the calling thread's device. Called once, at startup, by the device thread.
pub fn select(ordinal: u32) -> Result<DeviceInfo, BackendError> {
    backend::set_device(ordinal)?;
    backend::device_info(ordinal)
}

/// Debug check that the calling thread is on `device`, i.e. that [`select`] was called with it.
pub(crate) fn debug_assert_current(device: u32) {
    if cfg!(debug_assertions) {
        let current = backend::current_device();
        assert_eq!(
            current.as_ref().ok(),
            Some(&device),
            "openinfer: device {device} used from a thread whose current device is {current:?}; \
             only the device thread may call CUDA (design doc 3.2)"
        );
    }
}
