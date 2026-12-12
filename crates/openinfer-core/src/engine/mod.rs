//! The engine: requests, scheduling, and turning scheduling decisions into executor steps
//! (docs/design.md 7.5).
//!
//! - [`sched`]: the scheduler's view and decisions, and the M0 scheduler.
//! - [`lower`]: from resolved rows to the framework-defined graph inputs, with bucket padding.
//! - [`Engine`]: requests, validation, admission, allocation, commit; [`device`]: running lowered
//!   steps on an [`crate::exec::Executor`].
//! - [`build_engine`]: construct an executor-backed engine on its device thread.

pub mod build;
mod core;
pub mod device;
pub mod lower;
pub mod sched;

pub use self::core::{
    Device, DeviceCapabilities, Engine, EngineConfig, EngineError, EngineStats, Finish, NewRequest, Output, Sampling,
    StepResult, TokenLogprobs, TopLogprobs,
};
pub use build::{build_engine, BuildConfig, BuildError, BuildReport};
pub use sched::CheckpointPolicy;

/// A request, numbered by the engine in arrival order.
pub type ReqId = u64;

/// A step, numbered by the engine in submission order.
pub type StepId = u64;
