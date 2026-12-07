//! Lowering: resolved rows -> the framework-defined graph inputs (docs/design.md 7.5.4).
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
//! | `oi.cache.<g>.block_table[B, M]` | paged group `g`: unit of page `k` of the row, `0` (the null unit) past its pages |
//! | `oi.cache.<g>.write_slots[T]` | paged group `g`: `unit * block_size + offset` of each token's page slot |
//! | `oi.cache.<g>.in_slots[B]`, `oi.cache.<g>.out_slots[B]` | state group `g`: the unit read / written, -1 for none |
//!
//! Padding to a captured bucket (`pad_to`): every padding row has one token. Padding rows get
//! token 0, position 0, one token in `cu_seqlens_q`, `seq_lens` 1, `sample_indices` -1, an
//! all-zero block table row (only the null unit), write slot -1 and state slots -1: they read
//! nothing real and write nothing.

use openinfer_api::cache::GroupId;
use openinfer_api::graph::Bindings;
use openinfer_api::prefix::Pos;

use crate::cache::UnitId;

pub const TOKEN_IDS: &str = "oi.token_ids";
pub const POSITIONS: &str = "oi.positions";
pub const CU_SEQLENS_Q: &str = "oi.cu_seqlens_q";
pub const SEQ_LENS: &str = "oi.seq_lens";
pub const SAMPLE_INDICES: &str = "oi.sample_indices";
/// The graph output with one sampled token per row (`[B]`, i32).
pub const NEXT_IDS: &str = "oi.next_ids";

/// `oi.cache.<group>.<what>`.
pub fn cache_input(group: &str, what: &str) -> String {
    format!("oi.cache.{group}.{what}")
}

/// The cache groups whose inputs a step carries, in this order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub paged: Vec<PagedLayout>,
    pub state: Vec<StateLayout>,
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

/// One request's part of a step, with its units resolved.
#[derive(Clone, Debug)]
pub struct LowerRow<'a> {
    /// The new tokens (at least one).
    pub tokens: &'a [u32],
    /// Tokens of the request before them.
    pub start: Pos,
    pub sample: bool,
    /// Per `Layout::paged` entry: the units of pages `0, 1, ...` covering `[0, start + tokens.len())`
    /// (exactly `ceil((start + tokens.len()) / block_size)` of them).
    pub pages: Vec<&'a [UnitId]>,
    /// Per `Layout::state` entry: the unit read (`None`: zero state) and the unit written.
    pub state: Vec<(Option<UnitId>, Option<UnitId>)>,
}

/// A lowered step: its bindings and every input, all i32.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lowered {
    pub bindings: Bindings,
    pub inputs: Vec<(String, Vec<i32>)>,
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
    #[error("cannot pad T = {t}, B = {b} to {pad:?}: padding rows have one token each")]
    Pad { t: i64, b: i64, pad: Bindings },
}

/// Lower `rows`, padded to `pad_to` if given (a decode bucket).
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
        seq_lens[i] = row.seq_len() as i32;
        if row.sample {
            sample_indices[i] = end - 1;
        }
    }
    cu_seqlens_q.extend((token_ids.len() + 1..=t).map(|end| end as i32));
    token_ids.resize(t, 0);
    positions.resize(t, 0);

    let mut inputs = vec![
        (TOKEN_IDS.into(), token_ids),
        (POSITIONS.into(), positions),
        (CU_SEQLENS_Q.into(), cu_seqlens_q),
        (SEQ_LENS.into(), seq_lens),
        (SAMPLE_INDICES.into(), sample_indices),
    ];
    for (g, group) in layout.paged.iter().enumerate() {
        let width = group.max_blocks as usize;
        let mut block_table = vec![0; b * width];
        let mut write_slots = Vec::with_capacity(t);
        for (i, row) in rows.iter().enumerate() {
            let pages = row.pages[g];
            for (k, unit) in pages.iter().enumerate() {
                block_table[i * width + k] = unit.0 as i32;
            }
            write_slots.extend((row.start..row.seq_len()).map(|pos| {
                let unit = pages[(pos / group.block_size) as usize];
                (unit.0 * group.block_size + pos % group.block_size) as i32
            }));
        }
        write_slots.resize(t, -1);
        inputs.push((cache_input(&group.name, "block_table"), block_table));
        inputs.push((cache_input(&group.name, "write_slots"), write_slots));
    }
    for (g, group) in layout.state.iter().enumerate() {
        let mut in_slots = vec![-1; b];
        let mut out_slots = vec![-1; b];
        for (i, row) in rows.iter().enumerate() {
            let (read, write) = row.state[g];
            in_slots[i] = read.map_or(-1, |unit| unit.0 as i32);
            out_slots[i] = write.map_or(-1, |unit| unit.0 as i32);
        }
        inputs.push((cache_input(&group.name, "in_slots"), in_slots));
        inputs.push((cache_input(&group.name, "out_slots"), out_slots));
    }

    Ok(Lowered { bindings: Bindings { t: Some(t as i64), b: Some(b as i64), p: None }, inputs })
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
