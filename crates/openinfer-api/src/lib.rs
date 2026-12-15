//! OpenInfer primitive interfaces and composition mechanism.
//!
//! The source-level interfaces that most need to be right the first time:
//! - primitives: the few low-level mechanisms the kernel provides (docs/design.md, section 2.1)
//! - composition: trait + constructor + registered name
//!
//! Component-level traits are extracted on demand: one is added to this crate only when a
//! second implementation appears.

/// Data types.
pub mod dtype;

/// Device and memory: region handles, usage tags, usage accounting.
pub mod memory;

/// Cache spec: every buffer a model keeps across steps (paged and per-sequence state groups).
pub mod cache;

/// Prefix matching: request paths, block keys, the PrefixIndex trait.
pub mod prefix;

/// Weight manifests: graph weights as recipes over checkpoint tensors.
pub mod weights;

/// Block store: physical block allocation, reference counts, leases.
pub mod blocks {}

/// Asynchronous copy / transfer: submission and completion events.
pub mod transfer {}

/// Streams and events.
pub mod stream {}

/// Communication groups: communicators and IPC buffers created per group name.
pub mod comm {}

/// Kernel invocation: op declarations, tensor descriptors, attrs.
pub mod ops;

/// Graphs traced from Python: tensors with symbolic shapes and a linear node sequence.
pub mod graph;

/// Unified timeline tracing: categories, sites, the per-engine tracer and its macros.
pub mod trace;

/// Composition: slots, components, the registry, and config-tree-to-object-tree construction.
pub mod registry;

pub use dtype::{DType, Element};
