//! Memory planning: where activations and kernel workspaces live.
//!
//! After tracing, every activation tensor and every node's workspace gets a fixed offset in
//! one activation region, sized for the largest step. Addresses never change, so the same
//! layout serves every step and every CUDA Graph bucket. Graphs that never run at the same
//! time (the text step and the vision encoder, on one stream) share one region: plan each
//! from offset 0 and size the region with [`shared_size`].
//!
//! Not planned here: weights (fixed, by the weight loader), graph inputs (a multi-slot input
//! region owned by the executor), KV and other state that lives across steps.

mod layout;
mod plan;

pub use layout::{layout, layout_with, Buffer, Layout};
pub use plan::{
    plan_activations, plan_activations_with_schedule, shared_size, ActivationPlan, InplacePair, PlanError, Slot,
};
