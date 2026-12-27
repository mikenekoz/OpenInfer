//! The per-request instruction stream. Row ranges are absolute, even when a producer
//! runs in chunks. A loop carries one accepted token, never a device address.
use super::{Device, EngineError, ReqId};
use openinfer_api::prefix::NamespaceKey;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Op {
    Scan,
    Call,
    Loop,
}

/// Declared by the entry, independent of the operation chosen for a request.
#[derive(Clone, Copy, Debug)]
pub struct EntryPolicy {
    pub chunkable: bool,
    pub prefix_cache: Option<bool>,
    pub rewrite_kv: bool,
}

impl Default for EntryPolicy {
    fn default() -> Self {
        Self { chunkable: true, prefix_cache: None, rewrite_kv: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Operation {
    pub entry: usize,
    pub op: Op,
    pub start: u32,
    pub end: u32,
    pub source: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Transfer {
    pub req: ReqId,
    pub producer: usize,
    /// First row in the packed step, first row in retained storage, and number of rows.
    pub packed: u32,
    pub offset: u32,
    pub rows: u32,
    pub save: bool,
}

#[derive(Debug)]
pub(super) struct Program {
    ops: Vec<Operation>,
    cursor: usize,
    /// Only complete pages and checkpoints ending at or before this boundary may be shared.
    pub publish_limit: u32,
    pub resume_limit: u32,
    pub retained: u32,
    slots: Vec<u32>,
}

impl Program {
    pub fn new(
        device: &impl Device,
        layout: &super::lower::Layout,
        ops: Option<Vec<Operation>>,
        len: u32,
        limit: u32,
    ) -> Result<Self, EngineError> {
        let ops = ops.unwrap_or_else(|| {
            let prompt = if device.entry_policy(0).chunkable { Op::Scan } else { Op::Call };
            vec![
                Operation { entry: 0, op: prompt, start: 0, end: len, source: None },
                Operation { entry: 0, op: Op::Loop, start: 0, end: 0, source: Some(0) },
            ]
        });
        let bad = |s: &str| EngineError::Request(format!("invalid execution plan: {s}"));
        if ops.len() < 2 {
            return Err(bad("expected an input and a terminal loop"));
        }
        let mut resume_limit = len - 1;
        let mut publish_limit = len;
        for (i, op) in ops.iter().enumerate() {
            if (op.op == Op::Loop) != (i + 1 == ops.len()) {
                return Err(bad("only the last operation must be a loop"));
            }
            if i == 0 {
                if op.source.is_some() || op.start != 0 || op.end != len {
                    return Err(bad("first operation must cover the input"));
                }
            } else if op.op == Op::Loop {
                if op.source != Some(i - 1) || op.start != 0 || op.end != 0 {
                    return Err(bad("loop needs the preceding sample"));
                }
            } else {
                let source = op.source.filter(|&s| s < i).ok_or_else(|| bad("missing producer"))?;
                if op.op != Op::Call || op.start >= op.end || op.start < ops[source].start || op.end > ops[source].end {
                    return Err(bad("invalid range for a position reuse call"));
                }
                if source == 0 {
                    resume_limit = resume_limit.min(op.start);
                }
            }
            if op.op == Op::Call && op.end - op.start > limit {
                return Err(bad("indivisible call exceeds max_tokens"));
            }
            device.validate_operation(op, op.source.map(|s| ops[s].entry), i + 2 >= ops.len())?;
            // The plan knows the first position to be rewritten before admission. Recompute
            // its page privately and never replace it with a duplicate from the shared index.
            if device.entry_policy(op.entry).rewrite_kv {
                publish_limit = publish_limit.min(op.start);
            }
        }
        let first = ops[0];
        // Explicit sharing is checked when the model is resolved. Only automatic
        // sharing needs to decide whether this scan can restore a full prefix.
        let share = device
            .entry_policy(first.entry)
            .prefix_cache
            .unwrap_or_else(|| first.op == Op::Scan && device.writes_prefix(first.entry, layout));
        if !share {
            publish_limit = 0;
        } else if ops.len() == 2
            && (first.entry == ops[1].entry || device.entry_policy(ops[1].entry).prefix_cache == Some(true))
        {
            // A distinct loop must explicitly promise that it extends the same prefix.
            publish_limit = u32::MAX;
        }
        resume_limit = resume_limit.min(publish_limit);
        let mut plan = Self { ops, cursor: 0, publish_limit, resume_limit, retained: 0, slots: Vec::new() };
        for i in 0..plan.ops.len() - 2 {
            for (a, b) in plan.ranges(i) {
                plan.retained = plan
                    .retained
                    .checked_add(b - a)
                    .filter(|&n| n <= limit)
                    .ok_or_else(|| bad("retained rows exceed max_tokens"))?;
            }
        }
        Ok(plan)
    }
    pub fn reserve(&mut self, free: &mut Vec<u32>) {
        self.slots.extend((0..self.retained).map(|_| free.pop().expect("retention budget checked")));
    }
    pub fn release(&mut self, free: &mut Vec<u32>) {
        free.extend(self.slots.drain(..).rev());
    }
    pub fn current(&self) -> Operation {
        self.ops[self.cursor]
    }
    pub fn reset(&mut self) {
        self.cursor = 0;
    }
    pub fn advance(&mut self, end: u32) {
        if self.current().op != Op::Loop && end == self.current().end {
            self.cursor += 1;
        }
    }
    pub fn start(&self, committed: u32) -> u32 {
        if self.reuses() {
            self.current().start
        } else {
            committed
        }
    }
    pub fn reuses(&self) -> bool {
        self.current().op == Op::Call && self.cursor != 0
    }
    pub fn samples(&self, end: u32, known: u32) -> bool {
        if self.current().op == Op::Loop {
            return end == known;
        }
        self.cursor + 2 == self.ops.len() && end == self.current().end && known == self.ops[0].end
    }
    pub fn namespace(&self, base: NamespaceKey) -> NamespaceKey {
        let first = self.ops[0].entry;
        if first == 0 {
            return base;
        }
        NamespaceKey(
            Sha256::new_with_prefix(b"openinfer.entry.v1\0")
                .chain_update(base.0)
                .chain_update((first as u64).to_le_bytes())
                .finalize()
                .into(),
        )
    }
    /// The union of consumer ranges, packed without gaps in the producer's storage.
    fn ranges(&self, producer: usize) -> Vec<(u32, u32)> {
        let mut ranges: Vec<_> = self
            .ops
            .iter()
            .filter(|op| op.op != Op::Loop && op.source == Some(producer))
            .map(|op| (op.start, op.end))
            .collect();
        ranges.sort_unstable();
        let mut merged = Vec::<(u32, u32)>::new();
        for (a, b) in ranges {
            if let Some(last) = merged.last_mut().filter(|p| p.1 >= a) {
                last.1 = last.1.max(b);
            } else {
                merged.push((a, b));
            }
        }
        merged
    }
    pub fn transfers(&self, req: ReqId, start: u32, end: u32, packed: u32, out: &mut Vec<Transfer>) {
        if self.slots.is_empty() || self.current().op == Op::Loop {
            return;
        }
        for producer in self.current().source.into_iter().chain([self.cursor]) {
            let save = producer == self.cursor;
            let mut offset: u32 = (0..producer).flat_map(|i| self.ranges(i)).map(|(a, b)| b - a).sum();
            for (a, b) in self.ranges(producer) {
                let lo = start.max(a);
                let hi = end.min(b);
                if lo < hi {
                    let mut row = lo;
                    while row < hi {
                        let index = (offset + (row - a)) as usize;
                        let slot = self.slots[index];
                        let mut rows = 1;
                        while row + rows < hi && self.slots[index + rows as usize] == slot + rows {
                            rows += 1;
                        }
                        out.push(Transfer { req, producer, packed: packed + (row - start), offset: slot, rows, save });
                        row += rows;
                    }
                }
                offset += b - a;
            }
        }
    }
}
