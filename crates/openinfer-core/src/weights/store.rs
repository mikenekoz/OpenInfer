//! The weight store: one device region holding every weight of a rank, which every executor
//! binds to by name (docs/design.md 7.2.2).

use std::collections::BTreeMap;
use std::sync::Arc;

use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Graph};
use openinfer_api::memory::{DeviceRegion, MemTag, DEFAULT_ALIGN};

use super::WeightError;
use crate::device::DeviceArena;

/// Where one weight is in the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightEntry {
    pub shape: Vec<i64>,
    pub dtype: DType,
    /// Offset in the store's region, a multiple of [`DEFAULT_ALIGN`].
    pub offset: u64,
    pub bytes: u64,
}

/// Every weight of a set of graphs, in one region.
#[derive(Debug)]
pub struct WeightStore {
    entries: BTreeMap<String, WeightEntry>,
    region: Option<DeviceRegion>,
}

impl WeightStore {
    /// The union of the weights of `graphs`, by name, laid out in name order. A weight used by
    /// several graphs must have the same constant shape and dtype in each.
    pub fn plan(graphs: &[&Graph]) -> Result<BTreeMap<String, WeightEntry>, WeightError> {
        let mut specs: BTreeMap<String, (Vec<i64>, DType)> = BTreeMap::new();
        for g in graphs {
            for (name, id) in g.weights() {
                let t = &g.tensors()[id];
                let err = |message: String| WeightError::Weight { name: name.to_owned(), message };
                let shape: Vec<i64> = t
                    .shape
                    .iter()
                    .map(|d| d.eval(&Bindings::default()))
                    .collect::<Result<_, _>>()
                    .map_err(|_| err("its shape uses step symbols".into()))?;
                match specs.get(name) {
                    Some(have) if *have != (shape.clone(), t.dtype) => {
                        return Err(err(format!(
                            "{} {shape:?} in one graph, {} {:?} in another",
                            t.dtype, have.1, have.0
                        )))
                    }
                    Some(_) => {}
                    None => {
                        specs.insert(name.to_owned(), (shape, t.dtype));
                    }
                }
            }
        }
        let mut entries = BTreeMap::new();
        let mut end = 0u64;
        for (name, (shape, dtype)) in specs {
            if shape.iter().any(|&d| d < 0) {
                return Err(WeightError::Weight {
                    name: name.clone(),
                    message: format!("negative dimension in {shape:?}"),
                });
            }
            let numel = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d as u64));
            let bytes = numel.and_then(|n| dtype.storage_bytes(n)).ok_or_else(|| WeightError::Weight {
                name: name.clone(),
                message: format!("shape {shape:?} is too large"),
            })?;
            let offset = end.div_ceil(DEFAULT_ALIGN) * DEFAULT_ALIGN;
            end = offset + bytes;
            entries.insert(name, WeightEntry { shape, dtype, offset, bytes });
        }
        Ok(entries)
    }

    /// Carve one region for the weights of `graphs` ([`WeightStore::plan`]). Not filled.
    pub fn carve(arena: &Arc<DeviceArena>, graphs: &[&Graph]) -> Result<Self, WeightError> {
        let entries = Self::plan(graphs)?;
        let bytes = entries.values().map(|e| e.offset + e.bytes).max().unwrap_or(0);
        let region = if bytes == 0 {
            None
        } else {
            let r = arena.carve(bytes, MemTag::Weights).map_err(|e| WeightError::Weight {
                name: "<all>".into(),
                message: format!("carving {bytes} bytes: {e}"),
            })?;
            Some(r)
        };
        Ok(Self { entries, region })
    }

    pub fn entries(&self) -> &BTreeMap<String, WeightEntry> {
        &self.entries
    }

    pub fn entry(&self, name: &str) -> Option<&WeightEntry> {
        self.entries.get(name)
    }

    /// The whole region (`None` without weights).
    pub fn region(&self) -> Option<&DeviceRegion> {
        self.region.as_ref()
    }

    /// One weight's memory.
    pub fn weight(&self, name: &str) -> Option<DeviceRegion> {
        let e = self.entries.get(name)?;
        self.region.as_ref()?.slice(e.offset, e.bytes)
    }

    /// Whether `graph`'s weights are all here, with the same shapes and dtypes.
    pub fn check(&self, graph: &Graph) -> Result<(), WeightError> {
        let want = Self::plan(&[graph])?;
        for (name, w) in want {
            match self.entries.get(&name) {
                Some(e) if e.shape == w.shape && e.dtype == w.dtype => {}
                Some(e) => {
                    return Err(WeightError::Weight {
                        name,
                        message: format!(
                            "{} {:?} in the graph, {} {:?} in the store",
                            w.dtype, w.shape, e.dtype, e.shape
                        ),
                    })
                }
                None => return Err(WeightError::Weight { name, message: "not in the weight store".into() }),
            }
        }
        Ok(())
    }
}
