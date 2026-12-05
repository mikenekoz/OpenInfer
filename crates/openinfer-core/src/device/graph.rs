//! CUDA Graphs: the work a stream enqueues, captured once and replayed with one launch.

use super::backend::{self, BackendError, CaptureStatus, RawGraphExec};
use super::Stream;

type Result<T> = std::result::Result<T, BackendError>;

/// Whether replaying a graph re-runs its work. False on the fake backend, which runs
/// everything while capturing and records nothing: callers re-issue the work themselves.
pub const GRAPHS_RECORD_WORK: bool = backend::GRAPHS_RECORD_WORK;

impl Stream {
    /// Start capturing: work enqueued on this stream from now on is recorded, not run.
    pub fn begin_capture(&self) -> Result<()> {
        unsafe { backend::stream_begin_capture(self.as_raw()) }
    }

    pub fn capture_status(&self) -> Result<CaptureStatus> {
        unsafe { backend::stream_capture_status(self.as_raw()) }
    }

    /// Stop capturing and instantiate what was recorded. The capture ends even on error
    /// (for example when something that cannot be captured ran meanwhile).
    pub fn end_capture(&self) -> Result<CudaGraph> {
        let exec = unsafe { backend::stream_end_capture(self.as_raw())? };
        Ok(CudaGraph { exec, device: self.device() })
    }
}

/// An instantiated graph. `!Send`: it lives on the device thread, like its stream.
///
/// ```compile_fail
/// fn needs_send<T: Send>() {}
/// needs_send::<openinfer_core::device::CudaGraph>();
/// ```
#[derive(Debug)]
pub struct CudaGraph {
    exec: RawGraphExec,
    device: u32,
}

impl CudaGraph {
    /// Enqueue the recorded work on `stream`.
    ///
    /// # Safety
    /// Everything the recorded work touches (buffers, op state) must still be live.
    pub unsafe fn launch(&self, stream: &Stream) -> Result<()> {
        debug_assert_eq!(stream.device(), self.device);
        backend::graph_launch(self.exec, stream.as_raw())
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        // the owner synchronizes before dropping (cudaGraphExecDestroy does not wait)
        if let Err(e) = unsafe { backend::graph_exec_destroy(self.exec) } {
            eprintln!("openinfer: failed to destroy a CUDA graph on device {}: {e}", self.device);
        }
    }
}
