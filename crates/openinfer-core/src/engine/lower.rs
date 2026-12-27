//! Lowering: resolved rows -> the framework-defined graph inputs.
//!
//! A row is one request advancing by `tokens.len()` tokens from position `start`. Rows are packed
//! in order: row `b` owns tokens `cu_seqlens_q[b] .. cu_seqlens_q[b + 1]`.
//!
//! | input | value |
//! |---|---|
//! | `oi.token_ids[T]` | the rows' tokens |
//! | `oi.positions[T]` | absolute positions `start, start + 1, ...` |
//! | `oi.cu_seqlens_q[B + 1]` | `0`, then the running sum of the rows' token counts |
//! | `oi.seq_lens[B]` | `start + tokens.len()` (this step's tokens included) |
//! | `oi.sample_indices[B]` | index in `0..T` of the row's last token if it samples, else -1 |
//! | `oi.sample.*[B]` | sampling parameters for active sampling rows, greedy defaults for the rest |
//! | `oi.cache.<g>.block_table[B, M]` | paged group `g`: unit of page `k` of the row, `0` (the null unit) past its pages |
//! | `oi.cache.<g>.write_slots[T]` | paged group `g`: `unit * block_size + offset` of each token's page slot |
//! | `oi.cache.<g>.in_slots[B]`, `oi.cache.<g>.out_slots[B]` | state group `g`: the unit read / written, -1 for none |
//! | `oi.cache.<g>.ckpt_slots[T]` | state group `g`: destination for the state after each token, -1 for none |
//! | any other name | an input the model defines: the values its requests gave ([`super::inputs`]) |
//!
//! Padding to a captured bucket (`pad_to`): every padding row has one token. Padding rows get
//! token 0, position 0, one token in `cu_seqlens_q`, `seq_lens` 1, `sample_indices` -1, an
//! all-zero block table row (only the null unit), write slot -1, state slots -1 and the default of
//! the model's own inputs: they read nothing real and write nothing.

use openinfer_api::cache::GroupId;
use openinfer_api::graph::Bindings;
use openinfer_api::prefix::Pos;

use super::inputs::{ModelInput, RequestInputs};
use super::Sampling;
use crate::cache::UnitId;
use crate::exec::InputContent;

pub const TOKEN_IDS: &str = "oi.token_ids";
pub const POSITIONS: &str = "oi.positions";
pub const CU_SEQLENS_Q: &str = "oi.cu_seqlens_q";
pub const SEQ_LENS: &str = "oi.seq_lens";
pub const SAMPLE_INDICES: &str = "oi.sample_indices";
pub const TEMPERATURE: &str = "oi.sample.temperature";
pub const TOP_P: &str = "oi.sample.top_p";
pub const TOP_K: &str = "oi.sample.top_k";
pub const MIN_P: &str = "oi.sample.min_p";
pub const SEED: &str = "oi.sample.seed";
pub const TOP_LOGPROBS: &str = "oi.sample.top_logprobs";
/// The graph output with one sampled token per row (`[B]`, i32).
pub const NEXT_IDS: &str = "oi.next_ids";

/// `oi.cache.<group>.<what>`.
pub fn cache_input(group: &str, what: &str) -> String {
    format!("oi.cache.{group}.{what}")
}

/// Cache groups (in input order), optional sampler inputs and the model's own inputs carried by a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub paged: Vec<PagedLayout>,
    pub state: Vec<StateLayout>,
    pub sampling: bool,
    pub logprobs: bool,
    pub inputs: Vec<ModelInput>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PagedLayout {
    pub group: GroupId,
    pub name: String,
    pub block_size: u32,
    /// `M`, the block table's width.
    pub max_blocks: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateLayout {
    pub group: GroupId,
    pub name: String,
}

/// A call over existing positions reads the full context, even for a middle slice.
#[derive(Clone, Copy, Debug)]
pub struct ReuseContext {
    pub len: Pos,
    pub rewrite_kv: bool,
}

/// One request's part of a step, with its units resolved.
#[derive(Clone, Debug)]
pub struct LowerRow<'a> {
    /// The new tokens (at least one).
    pub tokens: &'a [u32],
    /// Tokens of the request before them.
    pub start: Pos,
    pub reuse_context: Option<ReuseContext>,
    pub sample: bool,
    pub sampling: &'a Sampling,
    pub inputs: &'a RequestInputs,
    /// Per `Layout::paged` entry: the units of pages `0, 1, ...` covering the readable context.
    pub pages: Vec<&'a [UnitId]>,
    /// Per `Layout::state` entry: the unit read (`None`: zero state) and the unit written.
    pub state: Vec<(Option<UnitId>, Option<UnitId>)>,
    /// Reserved checkpoints: absolute token count and destination units in `Layout::state` order.
    pub checkpoints: Vec<(Pos, &'a [Option<UnitId>])>,
}

/// A framework input ready to copy into the executor's staging buffer.
#[derive(Clone, Debug, PartialEq)]
pub enum HostInput {
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    /// One of the model's own.
    Own(InputContent),
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RowSpec {
    pub request: u64,
    pub start: Pos,
    pub len: Pos,
}

/// A lowered step with its shape bindings and typed framework inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Lowered {
    pub rows: Vec<RowSpec>,
    pub entry: usize,
    pub transfers: Vec<super::plan::Transfer>,
    pub bindings: Bindings,
    pub inputs: Vec<(String, HostInput)>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LowerError {
    #[error("a step needs at least one row")]
    Empty,
    #[error("row {row}: no tokens")]
    NoTokens { row: usize },
    #[error("row {row}, group {group:?}: {have} pages for {len} tokens of {block_size}-token pages")]
    Pages { row: usize, group: String, have: usize, len: Pos, block_size: u32 },
    #[error("row {row}, group {group:?}: {pages} pages exceed the block table width {max_blocks}")]
    TooManyPages { row: usize, group: String, pages: usize, max_blocks: u32 },
    #[error("row {row}: {have} slots for {want} groups ({what})")]
    Groups { row: usize, have: usize, want: usize, what: &'static str },
    #[error("row {row}: checkpoint position {pos} outside ({start}, {end}]")]
    CheckpointPosition { row: usize, pos: Pos, start: Pos, end: Pos },
    #[error("cannot pad T = {t}, B = {b} to {pad:?}: padding rows have one token each")]
    Pad { t: i64, b: i64, pad: Bindings },
}

/// Lower `rows`, padded to `pad_to` if given (a captured bucket).
pub fn lower(layout: &Layout, rows: &[LowerRow<'_>], pad_to: Option<Bindings>) -> Result<Lowered, LowerError> {
    let (t, b) = step_shape(layout, rows, pad_to)?;
    let mut token_ids = Vec::with_capacity(t);
    let mut positions = Vec::with_capacity(t);
    let mut cu_seqlens_q = Vec::with_capacity(b + 1);
    let mut seq_lens = vec![1; b];
    let mut sample_indices = vec![-1; b];

    cu_seqlens_q.push(0);
    for (i, row) in rows.iter().enumerate() {
        token_ids.extend(row.tokens.iter().map(|&token| token as i32));
        positions.extend((row.start..row.seq_len()).map(|pos| pos as i32));
        let end = token_ids.len() as i32;
        cu_seqlens_q.push(end);
        seq_lens[i] = row.reuse_context.map_or_else(|| row.seq_len(), |c| c.len) as i32;
        if row.sample {
            sample_indices[i] = end - 1;
        }
    }
    cu_seqlens_q.extend((token_ids.len() + 1..=t).map(|end| end as i32));
    token_ids.resize(t, 0);
    positions.resize(t, 0);

    let mut inputs = vec![
        (TOKEN_IDS.into(), HostInput::I32(token_ids)),
        (POSITIONS.into(), HostInput::I32(positions)),
        (CU_SEQLENS_Q.into(), HostInput::I32(cu_seqlens_q)),
        (SEQ_LENS.into(), HostInput::I32(seq_lens)),
        (SAMPLE_INDICES.into(), HostInput::I32(sample_indices)),
    ];
    let inert = Sampling::default();
    let params = || {
        rows.iter().map(|row| if row.sample { row.sampling } else { &inert }).chain(std::iter::repeat(&inert)).take(b)
    };
    if layout.sampling {
        inputs.extend([
            (TEMPERATURE.into(), HostInput::F32(params().map(|p| p.temperature).collect())),
            (TOP_P.into(), HostInput::F32(params().map(|p| p.top_p).collect())),
            (TOP_K.into(), HostInput::I32(params().map(|p| p.top_k as i32).collect())),
            (MIN_P.into(), HostInput::F32(params().map(|p| p.min_p).collect())),
            (SEED.into(), HostInput::I64(params().map(|p| p.seed as i64).collect())),
        ]);
    }
    if layout.logprobs {
        let counts = params().map(|p| p.top_logprobs.map_or(-1, |k| k as i32)).collect();
        inputs.push((TOP_LOGPROBS.into(), HostInput::I32(counts)));
    }
    for (g, group) in layout.paged.iter().enumerate() {
        let width = group.max_blocks as usize;
        let mut block_table = vec![0; b * width];
        let mut write_slots = Vec::with_capacity(t);
        for (i, row) in rows.iter().enumerate() {
            let pages = row.pages[g];
            for (k, unit) in pages.iter().enumerate() {
                block_table[i * width + k] = unit.0 as i32;
            }
            if row.reuse_context.is_some_and(|c| !c.rewrite_kv) {
                write_slots.resize(write_slots.len() + row.tokens.len(), -1);
                continue;
            }
            write_slots.extend((row.start..row.seq_len()).map(|pos| {
                let unit = pages[(pos / group.block_size) as usize];
                (unit.0 * group.block_size + pos % group.block_size) as i32
            }));
        }
        write_slots.resize(t, -1);
        inputs.push((cache_input(&group.name, "block_table"), HostInput::I32(block_table)));
        inputs.push((cache_input(&group.name, "write_slots"), HostInput::I32(write_slots)));
    }
    for (g, group) in layout.state.iter().enumerate() {
        let mut in_slots = vec![-1; b];
        let mut out_slots = vec![-1; b];
        let mut ckpt_slots = vec![-1; t];
        let mut row_start = 0;
        for (i, row) in rows.iter().enumerate() {
            let (read, write) = row.state[g];
            in_slots[i] = read.map_or(-1, |unit| unit.0 as i32);
            out_slots[i] = write.map_or(-1, |unit| unit.0 as i32);
            for &(pos, units) in &row.checkpoints {
                ckpt_slots[row_start + (pos - row.start - 1) as usize] = units[g].map_or(-1, |u| u.0 as i32);
            }
            row_start += row.tokens.len();
        }
        inputs.push((cache_input(&group.name, "in_slots"), HostInput::I32(in_slots)));
        inputs.push((cache_input(&group.name, "out_slots"), HostInput::I32(out_slots)));
        inputs.push((cache_input(&group.name, "ckpt_slots"), HostInput::I32(ckpt_slots)));
    }

    for (i, input) in layout.inputs.iter().enumerate() {
        let mut at = 0;
        let values = rows.iter().enumerate().map(|(b, row)| {
            let first = if input.per_token() { at } else { b };
            at += row.tokens.len();
            (first, row.start as usize..row.seq_len() as usize, row.inputs)
        });
        let count = if input.per_token() { t } else { b };
        inputs.push((input.name.clone(), HostInput::Own(input.pack(i, count, values))));
    }

    Ok(Lowered {
        rows: vec![],
        entry: 0,
        transfers: vec![],
        bindings: Bindings { t: Some(t as i64), b: Some(b as i64), p: None },
        inputs,
    })
}

impl Lowered {
    /// Rebuild this rank's user inputs. System tensors and retained rows were
    /// already described by the leader, padding consumes no requests.
    pub fn pack_local<'a>(
        &mut self,
        defs: &[ModelInput],
        get: impl Fn(u64) -> Option<&'a RequestInputs>,
    ) -> Result<(), String> {
        let mut at = 0;
        let rows = self
            .rows
            .iter()
            .map(|r| {
                let start = at;
                at += r.len as usize;
                let input = get(r.request).ok_or_else(|| format!("no inputs for request {}", r.request))?;
                Ok::<_, String>((start, r.start as usize..(r.start + r.len) as usize, input))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (i, def) in defs.iter().enumerate() {
            let per_token = def.per_token();
            let count = if per_token { self.bindings.t } else { self.bindings.b }.expect("engine") as usize;
            let data = def.pack(
                i,
                count,
                rows.iter()
                    .enumerate()
                    .map(|(b, (offset, range, given))| (if per_token { *offset } else { b }, range.clone(), *given)),
            );
            self.inputs.push((def.name.clone(), HostInput::Own(data)));
        }
        Ok(())
    }
}

impl LowerRow<'_> {
    fn seq_len(&self) -> Pos {
        self.start + self.tokens.len() as Pos
    }
}

fn step_shape(layout: &Layout, rows: &[LowerRow<'_>], pad_to: Option<Bindings>) -> Result<(usize, usize), LowerError> {
    if rows.is_empty() {
        return Err(LowerError::Empty);
    }
    let mut t = 0;
    let b = rows.len() as i64;
    for (i, row) in rows.iter().enumerate() {
        if row.tokens.is_empty() {
            return Err(LowerError::NoTokens { row: i });
        }
        for (what, have, want) in
            [("paged", row.pages.len(), layout.paged.len()), ("state", row.state.len(), layout.state.len())]
        {
            if have != want {
                return Err(LowerError::Groups { row: i, have, want, what });
            }
        }
        let len = row.seq_len();
        for &(pos, units) in &row.checkpoints {
            if pos <= row.start || pos > len {
                return Err(LowerError::CheckpointPosition { row: i, pos, start: row.start, end: len });
            }
            if units.len() != layout.state.len() {
                return Err(LowerError::Groups {
                    row: i,
                    have: units.len(),
                    want: layout.state.len(),
                    what: "checkpoint",
                });
            }
        }
        let len = row.reuse_context.map_or(len, |c| c.len);
        for (group, pages) in layout.paged.iter().zip(&row.pages) {
            let have = pages.len();
            if have != len.div_ceil(group.block_size) as usize {
                return Err(LowerError::Pages {
                    row: i,
                    group: group.name.clone(),
                    have,
                    len,
                    block_size: group.block_size,
                });
            }
            if have > group.max_blocks as usize {
                return Err(LowerError::TooManyPages {
                    row: i,
                    group: group.name.clone(),
                    pages: have,
                    max_blocks: group.max_blocks,
                });
            }
        }
        t += row.tokens.len() as i64;
    }
    if let Some(pad) = pad_to {
        if let (Some(pt), Some(pb)) = (pad.t, pad.b) {
            if pt >= t && pb >= b && pt - t == pb - b {
                return Ok((pt as usize, pb as usize));
            }
        }
        return Err(LowerError::Pad { t, b, pad });
    }
    Ok((t as usize, b as usize))
}

#[cfg(test)]
mod tests;
