//! Cache pools: device memory for every group of a model's [`CacheSpec`] (docs/design.md,
//! section 7.4), and the [`BlockStore`] bookkeeping of their units.
//!
//! [`CachePools::carve`] cuts one region per group from the arena, placed as the group's
//! layout says. Pools are carved once and never move, so the executor can bind cache tensors
//! to fixed addresses before capturing CUDA Graphs. A paged group's unit 0 is its null unit:
//! zeroed here and never allocated, so padding rows can read it. State groups have no null
//! unit (kernels see `in_slot == -1` instead).

pub mod index;
pub mod manager;
pub mod resume;
mod store;

use std::sync::Arc;

use openinfer_api::cache::{CacheRef, CacheSpec, GroupKind, PoolPlacement};
use openinfer_api::memory::{DeviceRegion, MemTag};

use crate::device::{backend, ArenaError, BackendError, DeviceArena};

pub use store::{BlockError, BlockStore, Lease, UnitId, UnitState};

#[derive(Debug, thiserror::Error)]
pub enum PoolError {
    #[error("{0}")]
    Config(String),
    #[error(transparent)]
    Arena(#[from] ArenaError),
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// One group's region.
#[derive(Debug)]
pub struct Pool {
    region: DeviceRegion,
    placement: PoolPlacement,
    null_unit: bool,
}

impl Pool {
    pub fn region(&self) -> &DeviceRegion {
        &self.region
    }

    /// Units in the pool, the null unit included.
    pub fn units(&self) -> u64 {
        self.placement.units
    }

    pub fn placement(&self) -> &PoolPlacement {
        &self.placement
    }

    /// Fresh bookkeeping for this pool's units.
    pub fn store(&self) -> BlockStore {
        BlockStore::new(self.placement.units as u32, self.null_unit)
    }

    /// Device address of unit `unit` of one part.
    pub fn part_address(&self, entry: usize, part: usize, unit: u64) -> u64 {
        let p = self.placement.parts[entry][part];
        self.region.ptr() + p.offset + unit * p.unit_stride
    }
}

/// The pools of every group of one spec.
#[derive(Debug)]
pub struct CachePools {
    spec: CacheSpec,
    pools: Vec<Pool>,
}

impl CachePools {
    /// Carve `units[g]` units for group `g` (the null unit of a paged group included, so a
    /// paged group needs at least 2). Paged groups are tagged [`MemTag::Kv`], state groups
    /// [`MemTag::LinearState`].
    pub fn carve(arena: &Arc<DeviceArena>, spec: CacheSpec, units: &[u64]) -> Result<Self, PoolError> {
        if units.len() != spec.groups().len() {
            return Err(PoolError::Config(format!(
                "{} unit counts for {} cache groups",
                units.len(),
                spec.groups().len()
            )));
        }
        let mut pools = Vec::with_capacity(units.len());
        for (g, &n) in spec.groups().iter().zip(units) {
            let paged = matches!(g.kind, GroupKind::Paged { .. });
            let min = if paged { 2 } else { 1 };
            if n < min || n > u32::MAX as u64 {
                return Err(PoolError::Config(format!(
                    "cache group {:?}: {n} units; needs {min}..={} ({})",
                    g.name,
                    u32::MAX,
                    if paged { "the null unit and at least one more" } else { "at least one" }
                )));
            }
            let placement =
                g.place(n).ok_or_else(|| PoolError::Config(format!("cache group {:?}: {n} units overflow", g.name)))?;
            let tag = if paged { MemTag::Kv } else { MemTag::LinearState };
            let region = arena.carve_aligned(placement.bytes, g.align(), tag)?;
            let pool = Pool { region, placement, null_unit: paged };
            if paged {
                // the null unit is read by padding rows: keep it zero
                for (e, entry) in g.entries.iter().enumerate() {
                    for (p, part) in entry.parts.iter().enumerate() {
                        let zeros = vec![0u8; part.bytes() as usize];
                        // SAFETY: unit 0 of this part lies inside the region just carved
                        unsafe { backend::memcpy(pool.part_address(e, p, 0), zeros.as_ptr() as u64, part.bytes())? };
                    }
                }
            }
            pools.push(pool);
        }
        Ok(Self { spec, pools })
    }

    pub fn spec(&self) -> &CacheSpec {
        &self.spec
    }

    pub fn pools(&self) -> &[Pool] {
        &self.pools
    }

    pub fn pool(&self, group: usize) -> &Pool {
        &self.pools[group]
    }

    /// The tensor a kernel sees for one part: its address, `[units, *shape]` and strides
    /// in elements (the leading one is the unit stride, the rest contiguous).
    pub fn part_tensor(&self, r: CacheRef) -> (u64, Vec<i64>, Vec<i64>) {
        let pool = &self.pools[r.group];
        let part = self.spec.part(r);
        let place = pool.placement.parts[r.entry][r.part];
        let mut shape = vec![pool.placement.units as i64];
        shape.extend(&part.shape);
        let mut strides = vec![0i64; shape.len()];
        let mut s = 1i64;
        for i in (1..shape.len()).rev() {
            strides[i] = s;
            s *= shape[i];
        }
        strides[0] = place.unit_stride_elements(part.dtype) as i64;
        (pool.part_address(r.entry, r.part, 0), shape, strides)
    }
}

#[cfg(test)]
mod tests;
