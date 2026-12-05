//! Device-memory arena and pinned host-memory arena: each is requested from the driver once
//! at startup; regions are then carved from it and never returned.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use openinfer_api::memory::{DeviceRegion, HostRegion, MemTag, MemUsage, DEFAULT_ALIGN};

use super::backend::{self, BackendError};

#[derive(Debug, thiserror::Error)]
pub enum ArenaError {
    #[error("device memory fraction p must be in (0, 1], got {0}")]
    InvalidFraction(f64),
    #[error("alignment must be a power of two, got {0}")]
    InvalidAlign(u64),
    #[error("cannot carve a zero-byte region ({tag})")]
    ZeroSize { tag: MemTag },
    #[error("arena out of space: {tag} needs {requested} bytes, {remaining} of {capacity} bytes remain")]
    OutOfSpace { tag: MemTag, requested: u64, remaining: u64, capacity: u64 },
    #[error(transparent)]
    Backend(#[from] BackendError),
}

pub type Result<T> = std::result::Result<T, ArenaError>;

/// Sequential carver: pure logic, never touches the device. Aligns absolute addresses;
/// alignment padding counts toward `used` but not toward any tag.
#[derive(Debug)]
struct Carver {
    base: u64,
    capacity: u64,
    cursor: u64,
    by_tag: BTreeMap<MemTag, u64>,
}

impl Carver {
    fn new(base: u64, capacity: u64) -> Self {
        Self { base, capacity, cursor: 0, by_tag: BTreeMap::new() }
    }

    /// Returns the new region's offset from `base`. Leaves the state unchanged on error.
    fn carve(&mut self, bytes: u64, align: u64, tag: MemTag) -> Result<u64> {
        if !align.is_power_of_two() {
            return Err(ArenaError::InvalidAlign(align));
        }
        if bytes == 0 {
            return Err(ArenaError::ZeroSize { tag });
        }
        let align = align.max(DEFAULT_ALIGN);
        let out_of_space = || ArenaError::OutOfSpace {
            tag,
            requested: bytes,
            remaining: self.capacity - self.cursor,
            capacity: self.capacity,
        };
        let addr = self.base + self.cursor;
        let aligned = addr.checked_next_multiple_of(align).ok_or_else(out_of_space)?;
        let offset = aligned - self.base;
        let end = offset.checked_add(bytes).ok_or_else(out_of_space)?;
        if end > self.capacity {
            return Err(out_of_space());
        }
        self.cursor = end;
        *self.by_tag.entry(tag).or_default() += bytes;
        Ok(offset)
    }

    fn usage(&self) -> MemUsage {
        MemUsage {
            capacity: self.capacity,
            used: self.cursor,
            by_tag: self.by_tag.iter().map(|(&t, &b)| (t, b)).collect(),
        }
    }
}

// ---------------------------------------------------------------------------

/// The device-memory arena of one device. One per device, owned by the kernel.
#[derive(Debug)]
pub struct DeviceArena {
    device: u32,
    base: u64,
    carver: Mutex<Carver>,
}

impl DeviceArena {
    /// Reserve `free device memory × fraction` bytes, rounded down to 256 bytes. Called once,
    /// on the device thread, after [`super::select`].
    pub fn reserve(device: u32, fraction: f64) -> Result<Arc<Self>> {
        if !(fraction > 0.0 && fraction <= 1.0) {
            return Err(ArenaError::InvalidFraction(fraction));
        }
        super::debug_assert_current(device);
        let (free, _) = backend::mem_info()?;
        let bytes = ((free as f64 * fraction) as u64) / DEFAULT_ALIGN * DEFAULT_ALIGN;
        Self::with_capacity(device, bytes)
    }

    /// Reserve an exact number of bytes, for tests or callers that computed the total themselves.
    pub fn with_capacity(device: u32, bytes: u64) -> Result<Arc<Self>> {
        if bytes == 0 {
            return Err(ArenaError::ZeroSize { tag: MemTag::Runtime });
        }
        super::debug_assert_current(device);
        // SAFETY: released exactly once, in Drop
        let base = unsafe { backend::device_malloc(bytes)? };
        Ok(Arc::new(Self { device, base, carver: Mutex::new(Carver::new(base, bytes)) }))
    }

    /// Carve a region with the default 256-byte alignment.
    pub fn carve(self: &Arc<Self>, bytes: u64, tag: MemTag) -> Result<DeviceRegion> {
        self.carve_aligned(bytes, DEFAULT_ALIGN, tag)
    }

    /// Carve a region aligned to `max(align, 256)`.
    pub fn carve_aligned(self: &Arc<Self>, bytes: u64, align: u64, tag: MemTag) -> Result<DeviceRegion> {
        let offset = self.carver.lock().unwrap().carve(bytes, align, tag)?;
        let keep: Arc<dyn Send + Sync> = self.clone();
        // SAFETY: the range lies inside this arena and the carver never hands out overlapping ranges
        Ok(unsafe { DeviceRegion::from_raw_parts(self.base + offset, bytes, tag, keep) })
    }

    pub fn device(&self) -> u32 {
        self.device
    }

    pub fn capacity(&self) -> u64 {
        self.carver.lock().unwrap().capacity
    }

    pub fn remaining(&self) -> u64 {
        self.usage().remaining()
    }

    pub fn usage(&self) -> MemUsage {
        self.carver.lock().unwrap().usage()
    }
}

impl Drop for DeviceArena {
    fn drop(&mut self) {
        // The last region handle is gone (at shutdown); wait for in-flight device work, then
        // free the memory. The process only ever uses this one device.
        let r = backend::device_synchronize().and_then(|_| unsafe { backend::device_free(self.base) });
        if let Err(e) = r {
            eprintln!("openinfer: failed to free the device arena of device {}: {e}", self.device);
        }
    }
}

// ---------------------------------------------------------------------------

/// Pinned host-memory arena. Reserved once at startup with a configured size; the future
/// host-memory KV pool is carved from it too.
#[derive(Debug)]
pub struct HostArena {
    base: *mut u8,
    carver: Mutex<Carver>,
}

// SAFETY: base is only an address; carving is guarded by the mutex and synchronizing region
// contents is up to the users
unsafe impl Send for HostArena {}
unsafe impl Sync for HostArena {}

impl HostArena {
    pub fn reserve(bytes: u64) -> Result<Arc<Self>> {
        if bytes == 0 {
            return Err(ArenaError::ZeroSize { tag: MemTag::Staging });
        }
        // SAFETY: released exactly once, in Drop
        let base = unsafe { backend::host_alloc(bytes)? };
        Ok(Arc::new(Self { base, carver: Mutex::new(Carver::new(base as u64, bytes)) }))
    }

    pub fn carve(self: &Arc<Self>, bytes: u64, tag: MemTag) -> Result<HostRegion> {
        self.carve_aligned(bytes, DEFAULT_ALIGN, tag)
    }

    pub fn carve_aligned(self: &Arc<Self>, bytes: u64, align: u64, tag: MemTag) -> Result<HostRegion> {
        let offset = self.carver.lock().unwrap().carve(bytes, align, tag)?;
        let keep: Arc<dyn Send + Sync> = self.clone();
        // SAFETY: same as DeviceArena::carve_aligned
        Ok(unsafe { HostRegion::from_raw_parts(self.base.add(offset as usize), bytes, tag, keep) })
    }

    pub fn capacity(&self) -> u64 {
        self.carver.lock().unwrap().capacity
    }

    pub fn remaining(&self) -> u64 {
        self.usage().remaining()
    }

    pub fn usage(&self) -> MemUsage {
        self.carver.lock().unwrap().usage()
    }
}

impl Drop for HostArena {
    fn drop(&mut self) {
        // The last region handle is gone (at shutdown). Copies to or from this memory may
        // still be queued: wait for the device first, as the device arena does.
        let r = backend::device_synchronize().and_then(|_| unsafe { backend::host_free(self.base) });
        if let Err(e) = r {
            eprintln!("openinfer: failed to free the pinned host arena: {e}");
        }
    }
}

// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn carver_aligns_and_accounts() {
        let mut c = Carver::new(0x1000, 4096);
        assert_eq!(c.carve(100, 256, MemTag::Weights).unwrap(), 0);
        assert_eq!(c.carve(100, 1, MemTag::Weights).unwrap(), 256); // alignments below 256 are raised to 256
        assert_eq!(c.carve(10, 1024, MemTag::Kv).unwrap(), 1024);
        let u = c.usage();
        assert_eq!(u.used, 1034);
        assert_eq!(u.by_tag, vec![(MemTag::Weights, 200), (MemTag::Kv, 10)]);
    }

    #[test]
    fn carver_aligns_absolute_address() {
        // with a base that is not 4096-aligned, the offset must make the absolute address aligned
        let mut c = Carver::new(0x100, 1 << 16);
        let off = c.carve(1, 4096, MemTag::Kv).unwrap();
        assert_eq!((0x100 + off) % 4096, 0);
    }

    #[test]
    fn carver_errors_leave_state_unchanged() {
        let mut c = Carver::new(0, 1024);
        c.carve(512, 256, MemTag::Weights).unwrap();
        assert!(matches!(c.carve(3, 3, MemTag::Kv), Err(ArenaError::InvalidAlign(3))));
        assert!(matches!(c.carve(0, 256, MemTag::Kv), Err(ArenaError::ZeroSize { .. })));
        assert!(matches!(
            c.carve(513, 256, MemTag::Kv),
            Err(ArenaError::OutOfSpace { requested: 513, remaining: 512, capacity: 1024, .. })
        ));
        assert!(c.carve(u64::MAX, 256, MemTag::Kv).is_err());
        assert_eq!(c.usage().used, 512);
        assert_eq!(c.carve(512, 256, MemTag::Kv).unwrap(), 512); // fills the arena exactly
        assert_eq!(c.usage().remaining(), 0);
    }

    #[test]
    fn reserve_rejects_bad_fraction() {
        for p in [0.0, -0.1, 1.5, f64::NAN] {
            assert!(matches!(DeviceArena::reserve(0, p), Err(ArenaError::InvalidFraction(_))));
        }
    }

    #[test]
    fn reserve_takes_fraction_of_free_memory() {
        let (free, _) = backend::mem_info().unwrap();
        let a = DeviceArena::reserve(0, 0.01).unwrap();
        assert!(a.capacity() > 0);
        assert_eq!(a.capacity() % DEFAULT_ALIGN, 0);
        // other tests may allocate concurrently, so only the upper bound is checked
        assert!(a.capacity() <= free / 100 + DEFAULT_ALIGN);
    }

    #[test]
    fn device_regions_are_disjoint_and_aligned() {
        let a = DeviceArena::with_capacity(0, 8 * MIB).unwrap();
        let w = a.carve(3 * MIB + 7, MemTag::Weights).unwrap();
        let k = a.carve(MIB, MemTag::Kv).unwrap();
        assert_eq!(w.ptr() % DEFAULT_ALIGN, 0);
        assert_eq!(k.ptr() % DEFAULT_ALIGN, 0);
        assert!(w.ptr() + w.len() <= k.ptr());
        assert!(a.carve(8 * MIB, MemTag::Kv).is_err());

        let s = k.slice(256, 512).unwrap();
        assert_eq!(s.ptr(), k.ptr() + 256);
        assert_eq!(s.tag(), MemTag::Kv);
        assert!(k.slice(MIB - 1, 2).is_none());
        assert!(k.slice(u64::MAX, 2).is_none());
    }

    #[test]
    fn regions_keep_arena_alive() {
        let a = DeviceArena::with_capacity(0, MIB).unwrap();
        let weak = Arc::downgrade(&a);
        let r = a.carve(1024, MemTag::Activations).unwrap();
        let sub = r.slice(0, 16).unwrap();
        drop(a);
        drop(r);
        assert!(weak.upgrade().is_some(), "the arena must stay alive while a sub-region exists");
        drop(sub);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn host_device_roundtrip() {
        let dev = DeviceArena::with_capacity(0, MIB).unwrap();
        let host = HostArena::reserve(MIB).unwrap();
        let src = host.carve(4096, MemTag::Staging).unwrap();
        let dst = host.carve(4096, MemTag::Staging).unwrap();
        let d = dev.carve(4096, MemTag::Activations).unwrap();
        unsafe {
            for (i, b) in src.as_mut_slice().iter_mut().enumerate() {
                *b = (i * 7) as u8;
            }
            backend::memcpy(d.ptr(), src.as_ptr() as u64, 4096).unwrap();
            backend::memcpy(dst.as_ptr() as u64, d.ptr(), 4096).unwrap();
            assert_eq!(src.as_slice(), dst.as_slice());
        }
        assert_eq!(host.usage().by_tag, vec![(MemTag::Staging, 8192)]);
    }
}
