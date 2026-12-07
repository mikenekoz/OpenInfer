//! Loading: fill a [`WeightStore`] from a checkpoint by a manifest (docs/design.md 7.2.3).
//!
//! Everything is checked before any tensor data is read: the manifest against the checkpoint
//! ([`Evaluator::new`]), and the manifest's targets against the store, one to one with the same
//! shapes and dtypes. Then each weight is evaluated in chunks of whole rows of at most
//! `chunk_bytes`, written into one of `slots` pinned staging buffers and copied to its place on
//! the device asynchronously; a buffer is reused once its copy completed, so reading and
//! evaluating overlap the copies. The pinned buffers are allocated for the load and freed after.
//! Runs on the device thread: it is the only code here that calls CUDA.

use std::collections::{BTreeMap, BTreeSet};

use openinfer_api::weights::WeightManifest;

use super::{Checkpoint, Evaluator, WeightError, WeightStore};
use crate::device::{backend, Event, Stream};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadConfig {
    /// Bytes of one staging buffer, and the most bytes evaluated at once (one row may be more).
    pub chunk_bytes: u64,
    /// Staging buffers: copies in flight.
    pub slots: usize,
    /// The most bytes an op may evaluate beyond what it is asked for (see [`Evaluator`]).
    pub budget: u64,
}

impl Default for LoadConfig {
    fn default() -> Self {
        Self { chunk_bytes: 16 << 20, slots: 4, budget: 256 << 20 }
    }
}

/// What a load did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadReport {
    /// Bytes written to the device.
    pub bytes: u64,
    /// Checkpoint tensors no weight is made from, counted by name prefix (the first two
    /// dot-separated parts, e.g. `model.visual`).
    pub unused: BTreeMap<String, usize>,
}

/// Fill every weight of `store` from `checkpoint` by `manifest`, copying on `stream`; returns
/// after every copy completed.
pub fn load(
    manifest: &WeightManifest,
    checkpoint: &Checkpoint,
    store: &WeightStore,
    stream: &Stream,
    cfg: &LoadConfig,
) -> Result<LoadReport, WeightError> {
    if cfg.chunk_bytes == 0 || cfg.slots == 0 {
        return Err(WeightError::Weight {
            name: "<config>".into(),
            message: format!("chunk_bytes and slots must be positive, got {cfg:?}"),
        });
    }
    check_sources(manifest, checkpoint)?;
    let eval = Evaluator::new(manifest, checkpoint, cfg.budget)?;
    check_targets(manifest, store)?;

    let mut staging = Staging::new(cfg.slots, cfg.chunk_bytes)?;
    let mut report = LoadReport::default();
    for (index, target) in manifest.targets().iter().enumerate() {
        let entry = store.entry(&target.name).expect("checked");
        if entry.bytes == 0 {
            continue;
        }
        let dst = store.weight(&target.name).expect("a weight with bytes has memory").ptr();
        if target.shape.is_empty() {
            let data = eval.eval(target.value, &[])?.data;
            staging.copy_all(stream, dst, &data)?;
            report.bytes += data.len() as u64;
            continue;
        }
        // chunks of whole rows of dimension 0, cut where they start on a whole byte (4-bit rows
        // of an odd element count: an even number of rows); offsets in elements, not row bytes
        let rows = target.shape[0];
        let row_bits = target.shape[1..].iter().product::<i64>() as u64 * target.dtype.bits() as u64;
        let align = 8 / gcd(row_bits, 8);
        let fit = (cfg.chunk_bytes.saturating_mul(8) / row_bits.max(1)).clamp(1, rows as u64);
        let per_chunk = (fit.div_ceil(align) * align) as i64;
        let mut row = 0;
        while row < rows {
            let end = (row + per_chunk).min(rows);
            let data = eval.eval_rows(index, row..end)?.data;
            staging.copy_all(stream, dst + row as u64 * row_bits / 8, &data)?;
            report.bytes += data.len() as u64;
            row = end;
        }
    }
    staging.finish(stream)?;
    report.unused = unused(manifest, checkpoint);
    Ok(report)
}

/// Checkpoint tensors no recipe of `manifest` reads, counted by name prefix (the first two
/// dot-separated parts).
pub fn unused(manifest: &WeightManifest, checkpoint: &Checkpoint) -> BTreeMap<String, usize> {
    let used: BTreeSet<&str> = manifest.sources().into_iter().collect();
    let mut out = BTreeMap::new();
    let names = checkpoint.tensors().map(|(n, _)| n).chain(checkpoint.unsupported_tensors().map(|(n, _)| n));
    for name in names.filter(|n| !used.contains(n)) {
        let prefix: Vec<&str> = name.splitn(3, '.').take(2).collect();
        *out.entry(prefix.join(".")).or_default() += 1;
    }
    out
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Every checkpoint tensor the manifest reads has a dtype this build supports (an unsupported
/// one is reported by name and dtype rather than as missing).
pub fn check_sources(manifest: &WeightManifest, checkpoint: &Checkpoint) -> Result<(), WeightError> {
    for key in manifest.sources() {
        if let Some(dtype) = checkpoint.unsupported(key) {
            return Err(WeightError::Weight {
                name: key.to_owned(),
                message: format!("checkpoint dtype {dtype} is not supported"),
            });
        }
    }
    Ok(())
}

/// Every weight of the store has exactly one target with its shape and dtype, and no target is
/// for a weight the store does not have.
fn check_targets(manifest: &WeightManifest, store: &WeightStore) -> Result<(), WeightError> {
    let err = |name: &str, message: String| WeightError::Weight { name: name.to_owned(), message };
    for t in manifest.targets() {
        match store.entry(&t.name) {
            None => return Err(err(&t.name, "the manifest makes it but no graph uses it".into())),
            Some(e) if e.shape != t.shape || e.dtype != t.dtype => {
                return Err(err(
                    &t.name,
                    format!("the manifest makes {} {:?}, the graphs use {} {:?}", t.dtype, t.shape, e.dtype, e.shape),
                ))
            }
            Some(_) => {}
        }
    }
    for name in store.entries().keys() {
        if manifest.target(name).is_none() {
            return Err(err(name, "no recipe in the weight manifest".into()));
        }
    }
    Ok(())
}

/// Pinned staging buffers, each with the event of its last copy.
struct Staging {
    bytes: u64,
    buffers: Vec<(*mut u8, Event, bool)>,
    next: usize,
}

impl Staging {
    fn new(slots: usize, bytes: u64) -> Result<Self, WeightError> {
        let fail =
            |e: crate::device::BackendError| WeightError::Weight { name: "<staging>".into(), message: e.to_string() };
        // every buffer goes into `staging` as soon as it exists: on an error, Drop frees them
        let mut staging = Self { bytes, buffers: Vec::with_capacity(slots), next: 0 };
        for _ in 0..slots {
            let event = Event::new(false).map_err(fail)?;
            // SAFETY: freed in Drop, after every copy from it completed
            let ptr = unsafe { backend::host_alloc(bytes) }.map_err(fail)?;
            staging.buffers.push((ptr, event, false));
        }
        Ok(staging)
    }

    /// Copy `data` of any length to device address `dst`, a buffer at a time.
    fn copy_all(&mut self, stream: &Stream, dst: u64, data: &[u8]) -> Result<(), WeightError> {
        let bytes = usize::try_from(self.bytes).unwrap_or(usize::MAX);
        for (i, piece) in data.chunks(bytes).enumerate() {
            self.copy(stream, dst + (i * bytes) as u64, piece)?;
        }
        Ok(())
    }

    /// Copy `data` (at most one buffer) to device address `dst` through the next buffer.
    fn copy(&mut self, stream: &Stream, dst: u64, data: &[u8]) -> Result<(), WeightError> {
        let fail =
            |e: crate::device::BackendError| WeightError::Weight { name: "<staging>".into(), message: e.to_string() };
        debug_assert!(data.len() as u64 <= self.bytes);
        let (ptr, event, busy) = &mut self.buffers[self.next];
        if *busy {
            event.synchronize().map_err(fail)?;
        }
        // SAFETY: the buffer is `bytes` long and no copy reads it any more
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), *ptr, data.len());
            stream.copy_async(dst, *ptr as u64, data.len() as u64).map_err(fail)?;
        }
        event.record(stream).map_err(fail)?;
        *busy = true;
        self.next = (self.next + 1) % self.buffers.len();
        Ok(())
    }

    fn finish(&mut self, stream: &Stream) -> Result<(), WeightError> {
        stream.synchronize().map_err(|e| WeightError::Weight { name: "<staging>".into(), message: e.to_string() })?;
        self.buffers.iter_mut().for_each(|b| b.2 = false);
        Ok(())
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        for (ptr, event, busy) in &self.buffers {
            if *busy {
                // a failed load: wait before freeing what a copy may still read
                let _ = event.synchronize();
            }
            // SAFETY: allocated by host_alloc in new, no copy reads it any more
            let _ = unsafe { backend::host_free(*ptr) };
        }
    }
}

#[cfg(test)]
mod tests;
