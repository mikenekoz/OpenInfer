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

use std::sync::{Arc, OnceLock};

use openinfer_api::cache::{CacheRef, CacheSpec, Group, GroupKind, PoolPlacement};
use openinfer_api::memory::{DeviceRegion, HostRegion, MemTag};

use crate::device::{backend, ArenaError, BackendError, DeviceArena, HostArena};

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

/// The memory of one pool.
#[derive(Clone, Debug)]
pub enum PoolRegion {
    Device(DeviceRegion),
    /// Pinned host memory: a tier transfers copy to and from; kernels never read it.
    Host(HostRegion),
}

impl PoolRegion {
    /// The address, as copies take it (device and pinned host memory share one address space).
    pub fn ptr(&self) -> u64 {
        match self {
            PoolRegion::Device(r) => r.ptr(),
            PoolRegion::Host(r) => r.as_ptr() as u64,
        }
    }

    #[allow(clippy::len_without_is_empty)] // a pool is never empty
    pub fn len(&self) -> u64 {
        match self {
            PoolRegion::Device(r) => r.len(),
            PoolRegion::Host(r) => r.len(),
        }
    }
}

/// The units of one group in one place.
#[derive(Debug)]
pub struct Pool {
    group: Group,
    region: PoolRegion,
    placement: PoolPlacement,
    null_unit: bool,
    /// The id of the pool's block store, once taken.
    store: OnceLock<u64>,
}

impl Pool {
    /// Carve `units` units of `group` from pinned host memory, placed as the group's layout says
    /// (give a copy of the group with another [`openinfer_api::cache::PoolLayout`] for a tier laid
    /// out differently). No null unit: kernels do not read it.
    pub fn carve_host(arena: &Arc<HostArena>, group: Group, units: u64) -> Result<Self, PoolError> {
        let placement = place(&group, units, 1)?;
        let region = PoolRegion::Host(arena.carve_aligned(placement.bytes, group.align(), tag(&group))?);
        Ok(Self { group, region, placement, null_unit: false, store: OnceLock::new() })
    }

    /// The group whose units these are.
    pub fn group(&self) -> &Group {
        &self.group
    }

    pub fn region(&self) -> &PoolRegion {
        &self.region
    }

    /// Units in the pool, the null unit included.
    pub fn units(&self) -> u64 {
        self.placement.units
    }

    pub fn placement(&self) -> &PoolPlacement {
        &self.placement
    }

    /// The bookkeeping of this pool's units, all free. Taken once: a second store would give out
    /// the same units, so asking again panics.
    pub fn store(&self) -> BlockStore {
        let store = BlockStore::new(self.placement.units as u32, self.null_unit);
        assert!(self.store.set(store.id()).is_ok(), "cache group {:?}: the pool's store is taken", self.group.name);
        store
    }

    /// Whether `lease` pins a unit of this pool.
    pub fn owns(&self, lease: &Lease) -> bool {
        self.store.get() == Some(&lease.store_id())
    }

    /// Device address of unit `unit` of one part.
    pub fn part_address(&self, entry: usize, part: usize, unit: u64) -> u64 {
        let p = self.placement.parts[entry][part];
        self.region.ptr() + p.offset + unit * p.unit_stride
    }
}

fn is_paged(group: &Group) -> bool {
    matches!(group.kind, GroupKind::Paged { .. })
}

fn tag(group: &Group) -> MemTag {
    if is_paged(group) {
        MemTag::Kv
    } else {
        MemTag::LinearState
    }
}

/// Place `units` units of a group; `min` is 2 when one of them is the null unit, else 1.
fn place(group: &Group, units: u64, min: u64) -> Result<PoolPlacement, PoolError> {
    let name = &group.name;
    if units < min || units > u32::MAX as u64 {
        return Err(PoolError::Config(format!(
            "cache group {name:?}: {units} units; needs {min}..={} ({})",
            u32::MAX,
            if min == 2 { "the null unit and at least one more" } else { "at least one" }
        )));
    }
    group.place(units).ok_or_else(|| PoolError::Config(format!("cache group {name:?}: {units} units overflow")))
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
            let paged = is_paged(g);
            let placement = place(g, n, if paged { 2 } else { 1 })?;
            let region = PoolRegion::Device(arena.carve_aligned(placement.bytes, g.align(), tag(g))?);
            let pool = Pool { group: g.clone(), region, placement, null_unit: paged, store: OnceLock::new() };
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
