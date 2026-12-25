//! OpenInfer framework core: kernel mechanisms, assembler, built-in components, serving.

pub use openinfer_api as api;

pub mod cache;
pub mod comm;
pub mod config;
pub mod device;
pub mod engine;
pub mod exec;
pub mod graph;
pub mod memory;
pub mod ops;
pub mod rank;
pub mod stage;
pub mod trace;
pub mod transfer;
pub mod values;
pub mod weights;
