//! Captures (docs/design.md 7.8): a bounded window that turns an engine tracer's categories on and
//! writes what they record as a Chrome trace JSON file (open it in ui.perfetto.dev).
//!
//! - [`CaptureSpec`]: what `oi.Trace` describes; the same spec arms `oi.Engine` and `oi.serve`.
//! - [`Capture`]: one armed capture. The engine drives its window (device steps, or seconds) and
//!   a writer thread drains the tracer's rings into the file while it is open.
//! - The file format is in `json.rs`; [`summary`] reads it back into numbers.

mod capture;
mod json;
mod spec;
pub mod summary;

pub use capture::{Capture, CaptureId, CaptureResult, CaptureState, CaptureStatus};
pub use spec::{CaptureSpec, GpuDetail, Window, DEFAULT_MAX_BYTES, MIN_MAX_BYTES};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TraceError {
    /// The spec is invalid (a user error).
    #[error("trace: {0}")]
    Spec(String),
    /// The output file cannot be created.
    #[error("trace output {path}: {message}")]
    Io { path: String, message: String },
    /// This engine cannot do what the spec asks (a GPU detail it did not prepare, a capture
    /// already armed).
    #[error("trace: {0}")]
    Unavailable(String),
}

#[cfg(test)]
mod tests;
