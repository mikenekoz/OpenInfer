//! The engine: requests, scheduling, and turning scheduling decisions into executor steps.
//!
//! - [`sched`]: the scheduler's view and decisions, and the M0 scheduler.
//! - [`lower`]: from resolved rows to the graph inputs, with bucket padding; [`inputs`]: the ones
//!   the model defines itself.
//! - [`Engine`]: requests, validation, admission, allocation, commit; [`device`]: running lowered
//!   steps on an [`crate::exec::Executor`].
//! - [`build_engine`]: construct an executor-backed engine on its device thread (the factory of
//!   the config tree's root); [`components`]: the built-in components and their slots.

pub mod build;
pub mod components;
mod core;
pub mod device;
pub mod inputs;
pub mod lower;
pub mod plan;
mod retained;
pub mod sched;

pub use self::core::{
    Device, DeviceCapabilities, Engine, EngineConfig, EngineError, EngineStats, Finish, NewRequest, Output, Sampling,
    StepResult, TokenLogprobs, TopLogprobs,
};
pub use build::{build_engine, build_engine_on, build_follower_on, BuildError, BuildReport, Follower};
pub use inputs::{HostTensor, InputValue, PlacedRows};
pub use sched::CheckpointPolicy;

/// A request, numbered by the engine in arrival order.
pub type ReqId = u64;

/// A step, numbered by the engine in submission order.
pub type StepId = u64;
