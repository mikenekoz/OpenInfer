//! The usable prefix: the longest boundary a request can resume at.
//!
//! The rules depend only on the cache spec and the startup restore mode, never on the prefix
//! index implementation: an index says which boundaries exist on a request's path, these rules
//! say at which of them every group has what it needs.
//!
//! Positions and units, for a group of block size `bs`:
//! - paged: page `k` holds tokens `[k * bs, (k + 1) * bs)` and is stored at boundary `(k + 1) * bs`;
//! - state: a checkpoint at boundary `p` is the state after the first `p` tokens.
//!
//! A request resumes at `p` (it already has the first `p` tokens' cache and runs from token `p`):
//! - `p` is 0, or a boundary on the path, at most `cap`, and a multiple of [`RestoreRules::step`]
//!   (every active paged group's block size: only whole pages are shared);
//! - every active paged group has every page its coverage needs at `p`: all pages before `p`
//!   (`AllPast`), the pages overlapping `[p - past, p)` (`Window`), or those plus the pages
//!   overlapping `[0, min(sink, p))` (`SinkAndWindow`);
//! - `FromCheckpoint`: every state group has its checkpoint at `p` (at `p == 0`: the initial
//!   state);
//! - `Replay`: every state group's source group (its `Derivation.from`) additionally has every
//!   page overlapping `[base, p)`, where `base` is the request's own live state position if it is
//!   given and at most `p`, else 0 (the initial state).
//!
//! Usability is not monotone in `p` (a checkpoint may be missing at 48 and present at 64; a
//! window may be satisfied again further on), so candidates are tried from the longest down.
//! `p == 0` always works.

use openinfer_api::cache::{CacheSpec, Coverage, GroupId, GroupKind};
use openinfer_api::prefix::Pos;

use super::UnitId;

/// How state groups get their state at the resume point. Chosen at startup.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateRestore {
    /// From a state checkpoint. The configured interval must be a positive multiple of
    /// each state's alignment. Placement uses the legal grid from `checkpoint_stride()`.
    FromCheckpoint { every: u32 },
    /// Recomputed by the replay graph from the per-token data of the group it derives from.
    Replay,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RestoreError {
    #[error("state group {group:?}: Replay needs a replay derivation in the cache spec")]
    NoDerivation { group: String },
    #[error(
        "state group {group:?}: checkpoints every {every} tokens is not a positive multiple of \
             its checkpoint_align {align}"
    )]
    Every { group: String, every: u32, align: u32 },
}

/// What one group needs to resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupRule {
    /// Not allocated in this restore mode: a replay source under `FromCheckpoint`.
    Inactive,
    /// A paged group. `replay_source`: a state group replays from it (`Replay` mode only).
    Pages { block_size: u32, coverage: Coverage, replay_source: bool },
    /// A state group restored from a checkpoint at the resume point.
    Checkpoint,
    /// A state group recomputed from the pages of `source`.
    Replay { source: GroupId },
}

/// The rules of every group, compiled once at startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoreRules {
    restore: StateRestore,
    base_block_size: u32,
    step: u32,
    checkpoint_stride: Option<u32>,
    groups: Vec<GroupRule>,
}

impl RestoreRules {
    pub fn new(spec: &CacheSpec, restore: StateRestore) -> Result<Self, RestoreError> {
        let mut sources = vec![false; spec.groups().len()];
        for group in spec.groups() {
            if let GroupKind::State { replay: Some(derivation), .. } = &group.kind {
                sources[derivation.from] = true;
            }
        }

        let base_block_size = spec.base_block_size();
        let mut step = base_block_size;
        let mut state_alignment = None;
        let mut groups = Vec::with_capacity(spec.groups().len());
        for (group, is_source) in spec.groups().iter().zip(sources) {
            let rule = match group.kind {
                GroupKind::Paged { .. } if is_source && matches!(restore, StateRestore::FromCheckpoint { .. }) => {
                    GroupRule::Inactive
                }
                GroupKind::Paged { block_size, coverage } => {
                    step = lcm(step, block_size);
                    GroupRule::Pages { block_size, coverage, replay_source: is_source }
                }
                GroupKind::State { checkpoint_align, ref replay, .. } => match restore {
                    StateRestore::FromCheckpoint { every } => {
                        if every == 0 || !every.is_multiple_of(checkpoint_align) {
                            return Err(RestoreError::Every {
                                group: group.name.clone(),
                                every,
                                align: checkpoint_align,
                            });
                        }
                        state_alignment = Some(lcm(state_alignment.unwrap_or(1), checkpoint_align));
                        GroupRule::Checkpoint
                    }
                    StateRestore::Replay => {
                        let derivation =
                            replay.as_ref().ok_or_else(|| RestoreError::NoDerivation { group: group.name.clone() })?;
                        GroupRule::Replay { source: derivation.from }
                    }
                },
                _ => unreachable!("unknown cache group kind"),
            };
            groups.push(rule);
        }
        let checkpoint_stride = state_alignment.map(|align| lcm(step, align));
        Ok(Self { restore, base_block_size, step, checkpoint_stride, groups })
    }

    /// Request-local state has no value at a shared prefix boundary.
    pub(crate) fn exclude_local_state(&mut self, spec: &CacheSpec, group: GroupId) {
        assert_eq!(self.groups[group], GroupRule::Checkpoint);
        self.groups[group] = GroupRule::Inactive;
        // A private group's alignment places no constraint on a shared prefix.
        self.checkpoint_stride = self
            .groups
            .iter()
            .zip(spec.groups())
            .filter_map(|(rule, g)| match (&g.kind, rule) {
                (GroupKind::State { checkpoint_align, .. }, GroupRule::Checkpoint) => Some(*checkpoint_align),
                _ => None,
            })
            .reduce(lcm)
            .map(|align| lcm(self.step, align));
    }

    pub fn restore(&self) -> StateRestore {
        self.restore
    }

    /// Legal checkpoint positions are multiples of every state alignment and active page size.
    /// `None` without checkpoints (`Replay`, or no state group).
    pub fn checkpoint_stride(&self) -> Option<u32> {
        self.checkpoint_stride
    }

    pub fn base_block_size(&self) -> u32 {
        self.base_block_size
    }

    /// Resume points are multiples of this: the lcm of the base block size and every active
    /// paged group's block size.
    pub fn step(&self) -> u32 {
        self.step
    }

    /// By group id, as in the spec.
    pub fn groups(&self) -> &[GroupRule] {
        &self.groups
    }
}

fn lcm(a: u32, b: u32) -> u32 {
    let (mut gcd, mut remainder) = (a, b);
    while remainder != 0 {
        (gcd, remainder) = (remainder, gcd % remainder);
    }
    (a / gcd).checked_mul(b).expect("resume step exceeds u32")
}

/// Where a replay starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayBase {
    /// The zero state before the first token.
    Initial,
    /// The request's own live state, after its first `Pos` tokens (it must be on this path).
    Live(Pos),
}

/// What one active group resumes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GroupResume {
    /// The pages the group needs, `(page index, unit)` in increasing page index. For a replay
    /// source this includes the pages the replay reads.
    Pages { group: GroupId, pages: Vec<(u32, UnitId)> },
    /// `None` at position 0: the initial state.
    Checkpoint { group: GroupId, unit: Option<UnitId> },
    /// Replay `[base, len)` from the pages of `source` (listed in its `Pages` entry).
    Replay { group: GroupId, base: ReplayBase, source: GroupId },
}

/// How a request resumes: at `len` tokens, with one entry per active group, in group order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recipe {
    pub len: Pos,
    /// Deepest boundary at or before the cap covered by all active paged groups.
    pub kv_match: Pos,
    pub groups: Vec<GroupResume>,
}

/// The longest resume point at most `cap`.
///
/// `boundaries`: the positions on the request's path that are in the index, increasing.
/// `unit_at(pos, group)`: the unit of `group` stored at boundary `pos`, if any.
/// `live`: the request's live state position, for `Replay` (ignored otherwise).
pub fn best_resume(
    rules: &RestoreRules,
    cap: Pos,
    boundaries: &[Pos],
    unit_at: &dyn Fn(Pos, GroupId) -> Option<UnitId>,
    live: ReplayBase,
) -> Recipe {
    let end = boundaries.partition_point(|&pos| pos <= cap);
    let mut kv_match = None;
    for len in
        boundaries[..end].iter().rev().copied().filter(|pos| pos.is_multiple_of(rules.step)).chain(std::iter::once(0))
    {
        let has_checkpoints = len == 0
            || rules
                .groups
                .iter()
                .enumerate()
                .all(|(g, rule)| *rule != GroupRule::Checkpoint || unit_at(len, g).is_some());
        if kv_match.is_some() && !has_checkpoints {
            continue;
        }
        if let Some(groups) = groups_at(rules, len, unit_at, live) {
            let depth = *kv_match.get_or_insert_with(|| {
                if groups.iter().any(|g| matches!(g, GroupResume::Pages { .. })) {
                    len
                } else {
                    0
                }
            });
            if has_checkpoints {
                return Recipe { len, kv_match: depth, groups };
            }
        }
    }
    unreachable!("position zero always has a recipe")
}

fn groups_at(
    rules: &RestoreRules,
    len: Pos,
    unit_at: &dyn Fn(Pos, GroupId) -> Option<UnitId>,
    live: ReplayBase,
) -> Option<Vec<GroupResume>> {
    let (base, base_pos) = match live {
        ReplayBase::Live(pos) if pos <= len => (live, pos),
        _ => (ReplayBase::Initial, 0),
    };
    let mut groups = Vec::with_capacity(rules.groups.len());
    for (group, &rule) in rules.groups.iter().enumerate() {
        groups.push(match rule {
            GroupRule::Inactive => continue,
            GroupRule::Pages { block_size, coverage, replay_source } => {
                let replay_start = if replay_source { base_pos } else { len };
                let pages = required_pages(len, block_size, coverage, replay_start)
                    .map(|k| Some((k, unit_at((k + 1) * block_size, group)?)))
                    .collect::<Option<_>>()?;
                GroupResume::Pages { group, pages }
            }
            GroupRule::Checkpoint => {
                let unit = if len == 0 { None } else { unit_at(len, group) };
                GroupResume::Checkpoint { group, unit }
            }
            GroupRule::Replay { source } => GroupResume::Replay { group, base, source },
        });
    }
    Some(groups)
}

/// The page indices a paged group needs present to continue after `len` tokens (page k ends at
/// `(k + 1) * block_size`): the one rule both restoring and publishing a checkpoint use.
pub(super) fn required_pages(
    len: Pos,
    block_size: u32,
    coverage: Coverage,
    replay_start: Pos,
) -> impl Iterator<Item = u32> {
    let (sink, window_start) = match coverage {
        Coverage::AllPast => (0, 0),
        Coverage::Window { past } => (0, len.saturating_sub(past)),
        Coverage::SinkAndWindow { sink, past } => (sink.min(len), len.saturating_sub(past)),
        _ => unreachable!("unknown cache coverage"),
    };
    let sink_end = sink.div_ceil(block_size);
    let tail_start = window_start.min(replay_start) / block_size;
    (0..sink_end).chain(tail_start.max(sink_end)..len / block_size)
}

#[cfg(test)]
mod tests;
