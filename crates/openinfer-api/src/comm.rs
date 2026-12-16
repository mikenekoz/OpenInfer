//! Communication groups: which ranks talk to each other, by group name.
//!
//! A rank is one process with one GPU, numbered `0 .. world_size` over the whole job, whatever
//! machine it runs on: nothing here knows machines. A group name (`"tp"`) stands for one or more
//! disjoint lists of ranks; a rank is in at most one of them, and an op called with that group
//! talks to the ranks of its own list. The position in the list is the rank's number in the group.
//!
//! ```text
//! world_size 4, "tp": [[0, 1], [2, 3]], "pp": [[0, 2], [1, 3]]
//! rank 2 is rank 0 of 2 in "tp" (with 3) and rank 1 of 2 in "pp" (with 0)
//! ```
//!
//! The table lies beside the graphs, not in them: a graph only names groups, and every rank of
//! the job holds the same table.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GroupError {
    #[error("world_size must be at least 1")]
    EmptyWorld,
    #[error("communication group {name:?}: {message}")]
    Group { name: String, message: String },
}

/// Every communication group of a job. Checked when made or deserialized, so a value is valid.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawTable")]
pub struct GroupTable {
    world_size: u32,
    groups: BTreeMap<String, Vec<Vec<u32>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTable {
    world_size: u32,
    #[serde(default)]
    groups: BTreeMap<String, Vec<Vec<u32>>>,
}

impl TryFrom<RawTable> for GroupTable {
    type Error = GroupError;

    fn try_from(raw: RawTable) -> Result<Self, GroupError> {
        Self::new(raw.world_size, raw.groups)
    }
}

impl GroupTable {
    /// Check and build a table. Every group needs a non-empty name and at least one list; every
    /// list at least 2 ranks (a group of one has nobody to talk to: leave it out), all below
    /// `world_size`, and no rank twice in a group.
    pub fn new(world_size: u32, groups: BTreeMap<String, Vec<Vec<u32>>>) -> Result<Self, GroupError> {
        let _ = (world_size, groups);
        todo!()
    }

    pub fn world_size(&self) -> u32 {
        self.world_size
    }

    /// The lists `rank` is in, by group name in name order, each with the rank's position.
    /// Name order is the order every rank creates its communicators in.
    pub fn of_rank(&self, rank: u32) -> impl Iterator<Item = (&str, &[u32], u32)> {
        let _ = rank;
        std::iter::empty() // TODO(carbon)
    }
}
