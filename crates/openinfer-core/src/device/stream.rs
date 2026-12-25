//! Streams and events: RAII wrappers over the backend handles.
//!
//! Cross-stream dependencies are always explicit: record an [`Event`] on one stream and make
//! another stream wait on it.

use super::backend::{self, BackendError, RawEvent, RawStream};

type Result<T> = std::result::Result<T, BackendError>;

/// A non-blocking stream on the process's device.
///
/// `!Send`: it lives on the device thread (design doc 3.2).
///
/// ```compile_fail
/// fn needs_send<T: Send>() {}
/// needs_send::<openinfer_core::device::Stream>();
/// ```
#[derive(Debug)]
pub struct Stream {
    raw: RawStream,
    device: u32,
}

impl Stream {
    pub fn new(device: u32) -> Result<Self> {
        super::debug_assert_current(device);
        Ok(Self { raw: backend::stream_create()?, device })
    }

    pub fn device(&self) -> u32 {
        self.device
    }

    /// The raw handle passed to kernels.
    pub fn as_raw(&self) -> RawStream {
        self.raw
    }

    /// Block until all work submitted to this stream has finished.
    pub fn synchronize(&self) -> Result<()> {
        unsafe { backend::stream_synchronize(self.raw) }
    }

    /// Enqueue a copy of `bytes` bytes; the direction is inferred from the addresses.
    ///
    /// # Safety
    /// Both addresses must be valid device or pinned host memory of at least `bytes` bytes
    /// until the copy has run, and nothing else may write them meanwhile.
    pub unsafe fn copy_async(&self, dst: u64, src: u64, bytes: u64) -> Result<()> {
        backend::memcpy_async(dst, src, bytes, self.raw)
    }

    /// Enqueue setting `bytes` bytes of device memory to `value`.
    ///
    /// # Safety
    /// `dst` must be valid device memory of at least `bytes` bytes until the write has run, and
    /// nothing else may use it meanwhile.
    pub unsafe fn fill_async(&self, dst: u64, value: u8, bytes: u64) -> Result<()> {
        backend::memset_async(dst, value, bytes, self.raw)
    }

    /// Enqueue a write of the GPU's nanosecond timer to `dst` (8 bytes of device memory), in
    /// stream order. The first stamp in the process loads the kernel: make it outside a capture.
    ///
    /// # Safety
    /// `dst` must stay valid until the write has run, and nothing else may use it meanwhile.
    pub unsafe fn stamp(&self, dst: u64) -> Result<()> {
        backend::stamp(dst, self.raw)
    }

    /// Work submitted to this stream after this call waits for `event`'s last record.
    pub fn wait(&self, event: &Event) -> Result<()> {
        unsafe { backend::stream_wait_event(self.raw, event.raw) }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // cudaStreamDestroy returns at once; queued work still completes
        if let Err(e) = unsafe { backend::stream_destroy(self.raw) } {
            eprintln!("openinfer: failed to destroy a stream on device {}: {e}", self.device);
        }
    }
}

/// A point in a stream's work queue. `!Send`, like [`Stream`].
///
/// ```compile_fail
/// fn needs_send<T: Send>() {}
/// needs_send::<openinfer_core::device::Event>();
/// ```
#[derive(Debug)]
pub struct Event {
    raw: RawEvent,
}

impl Event {
    /// `timing`: whether [`Event::elapsed_ms`] can be used (timing makes record slightly slower).
    pub fn new(timing: bool) -> Result<Self> {
        Ok(Self { raw: backend::event_create(timing)? })
    }

    /// Mark the current end of `stream`'s queue.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        unsafe { backend::event_record(self.raw, stream.raw) }
    }

    /// Whether the recorded work has completed. Never blocks.
    pub fn is_done(&self) -> Result<bool> {
        unsafe { backend::event_query(self.raw) }
    }

    /// Block until the recorded work has completed.
    pub fn synchronize(&self) -> Result<()> {
        unsafe { backend::event_synchronize(self.raw) }
    }

    /// Milliseconds between two recorded timing events.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        unsafe { backend::event_elapsed_ms(start.raw, end.raw) }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Err(e) = unsafe { backend::event_destroy(self.raw) } {
            eprintln!("openinfer: failed to destroy an event: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_wait_and_time() {
        let a = Stream::new(0).unwrap();
        let b = Stream::new(0).unwrap();
        let start = Event::new(true).unwrap();
        let end = Event::new(true).unwrap();
        start.record(&a).unwrap();
        end.record(&a).unwrap();
        b.wait(&end).unwrap();
        b.synchronize().unwrap();
        end.synchronize().unwrap();
        assert!(end.is_done().unwrap());
        assert!(Event::elapsed_ms(&start, &end).unwrap() >= 0.0);
    }
}
