//! A rank-local row store. The leader assigns logical slots to the union of
//! consumed ranges. All ranks use the same slots, but only their own addresses.
use super::lower::Lowered;
use super::EngineError;
use crate::device::DeviceArena;
use crate::exec::{Base, Copy, Executor, InputContent, Ticket};
use openinfer_api::graph::{Bindings, Expr, Graph, Sym, TensorId};
use openinfer_api::memory::{DeviceRegion, MemTag};
use std::sync::Arc;

pub(super) struct Retained {
    region: DeviceRegion,
    stride: u64,
}

pub(super) fn row_bytes(graph: &Graph, id: TensorId) -> Result<u64, EngineError> {
    let t = &graph.tensors()[id];
    let bad = || EngineError::Config("an entry edge needs [T, ...] with a fixed, byte-aligned row shape".into());
    if t.shape.first() != Some(&Expr::Sym(Sym::T)) {
        return Err(bad());
    }
    let mut bytes = t.dtype.element_bytes().ok_or_else(bad)?;
    for dim in &t.shape[1..] {
        let n = dim.eval(&Bindings::default()).map_err(|_| bad())?;
        bytes = bytes.checked_mul(u64::try_from(n).map_err(|_| bad())?).filter(|&n| n > 0).ok_or_else(bad)?;
    }
    Ok(bytes)
}

impl Retained {
    pub(super) fn carve(arena: &Arc<DeviceArena>, stride: u64, rows: u32) -> Result<Option<Self>, EngineError> {
        if stride == 0 {
            return Ok(None);
        }
        let bytes = stride
            .checked_mul(u64::from(rows))
            .ok_or_else(|| EngineError::Config("retained row budget overflow".into()))?;
        let region = arena.carve(bytes, MemTag::Activations).map_err(|e| EngineError::Config(e.to_string()))?;
        Ok(Some(Self { region, stride }))
    }
    pub(super) fn region(&self) -> &DeviceRegion {
        &self.region
    }

    fn spans(
        &self,
        step: &Lowered,
        save: bool,
        width: u64,
        mut copy: impl FnMut(Copy) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let rows = step.bindings.t.unwrap_or(0);
        for x in step.transfers.iter().filter(|x| x.save == save) {
            if width > self.stride
                || i64::from(x.packed) + i64::from(x.rows) > rows
                || u64::from(x.offset) + u64::from(x.rows) > self.region.len() / self.stride
            {
                return Err(EngineError::Device("entry edge exceeds the step or retained area".into()));
            }
            let mut i = 0;
            while i < x.rows {
                let count = if width == self.stride { x.rows } else { 1 };
                copy(Copy {
                    from: self.region.ptr() + (u64::from(x.offset) + u64::from(i)) * self.stride,
                    to: (u64::from(x.packed) + u64::from(i)) * width,
                    bytes: u64::from(count) * width,
                })?;
                i += count;
            }
        }
        Ok(())
    }
    pub(super) fn input(&self, step: &Lowered, width: u64) -> Result<InputContent, EngineError> {
        let mut copies = vec![];
        self.spans(step, false, width, |c| {
            copies.push(c);
            Ok(())
        })?;
        Ok(InputContent { base: Base::Byte(0), copies })
    }
    pub(super) fn save(&self, step: &Lowered, exec: &Executor, ticket: &Ticket) -> Result<(), EngineError> {
        if !step.transfers.iter().any(|x| x.save) {
            return Ok(());
        }
        let err = |e: crate::exec::ExecError| EngineError::Device(e.to_string());
        let (base, _) = exec.device_output(ticket, "output").map_err(err)?;
        let graph = exec.graph();
        let width = row_bytes(graph, graph.outputs()["output"])?;
        self.spans(step, true, width, |c| {
            // SAFETY: device_output checked contiguity. spans checks both row
            // limits. Storage remains live until all steps on this stream finish.
            unsafe { exec.stream().copy_async(c.from, base + c.to, c.bytes) }
                .map_err(|e| EngineError::Device(e.to_string()))
        })
    }
}
