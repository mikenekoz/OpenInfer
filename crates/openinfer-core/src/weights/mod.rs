//! Weights: reading checkpoints, evaluating manifests, and the device store every executor binds
//! to (docs/design.md 7.2).

pub mod checkpoint;
pub mod eval;
pub mod load;
pub mod store;

pub use checkpoint::{Checkpoint, CheckpointError, TensorEntry};
pub use eval::{Evaluator, HostTensor, Source, WeightError};
pub use load::{check_sources, load, unused, LoadConfig, LoadReport};
pub use store::{WeightEntry, WeightStore};

impl Source for Checkpoint {
    fn spec(&self, key: &str) -> Option<openinfer_api::weights::Spec> {
        self.get(key).map(|e| (e.shape.clone(), e.dtype))
    }

    fn read(&self, key: &str, region: &[std::ops::Range<i64>]) -> Result<Vec<u8>, WeightError> {
        Ok(self.read_box(key, region)?)
    }
}
