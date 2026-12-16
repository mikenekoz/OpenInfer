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

use std::collections::{BTreeMap, HashSet};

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
        if world_size == 0 {
            return Err(GroupError::EmptyWorld);
        }
        for (name, lists) in &groups {
            let err = |message: String| GroupError::Group { name: name.clone(), message };
            if name.is_empty() {
                return Err(err("group name must not be empty".into()));
            }
            if lists.is_empty() {
                return Err(err("must have at least one rank list".into()));
            }
            let mut seen = HashSet::new();
            for list in lists {
                if list.len() < 2 {
                    return Err(err(format!("rank list {list:?} must have at least 2 ranks")));
                }
                for &r in list {
                    if r >= world_size {
                        return Err(err(format!("rank {r} is out of range for world_size {world_size}")));
                    }
                    if !seen.insert(r) {
                        return Err(err(format!("rank {r} appears more than once")));
                    }
                }
            }
        }
        Ok(Self { world_size, groups })
    }

    pub fn world_size(&self) -> u32 {
        self.world_size
    }

    /// The lists `rank` is in, by group name in name order, each with the rank's position.
    /// Name order is the order every rank creates its communicators in.
    pub fn of_rank(&self, rank: u32) -> impl Iterator<Item = (&str, &[u32], u32)> {
        self.groups.iter().filter_map(move |(name, lists)| {
            let (list, pos) = lists.iter().find_map(|l| Some((l.as_slice(), l.iter().position(|&r| r == rank)?)))?;
            Some((name.as_str(), list, pos as u32))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn groups(entries: &[(&str, Vec<Vec<u32>>)]) -> BTreeMap<String, Vec<Vec<u32>>> {
        entries.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect()
    }

    #[test]
    fn new_refuses_invalid_tables() {
        assert_eq!(GroupTable::new(0, BTreeMap::new()), Err(GroupError::EmptyWorld));

        let bad = [
            (4, groups(&[("", vec![vec![0, 1]])]), "not be empty"),
            (4, groups(&[("tp", vec![])]), "at least one rank list"),
            (4, groups(&[("tp", vec![vec![]])]), "at least 2 ranks"),
            (4, groups(&[("tp", vec![vec![0]])]), "at least 2 ranks"),
            (4, groups(&[("tp", vec![vec![0, 4]])]), "rank 4 is out of range"),
            (4, groups(&[("tp", vec![vec![2, 2]])]), "rank 2 appears more than once"),
            (4, groups(&[("tp", vec![vec![0, 1], vec![1, 2]])]), "rank 1 appears more than once"),
        ];
        for (ws, g, want) in bad {
            let e = GroupTable::new(ws, g).unwrap_err().to_string();
            assert!(e.contains(want), "expected {want:?} in: {e}");
        }
    }

    #[test]
    fn of_rank_orders_by_group_name_and_keeps_list_order() {
        let t = GroupTable::new(
            4,
            groups(&[
                ("tp", vec![vec![0, 1], vec![3, 2]]),
                ("pp", vec![vec![2, 0], vec![1, 3]]),
                ("sub", vec![vec![3, 0]]),
            ]),
        )
        .unwrap();
        assert_eq!(t.world_size(), 4);
        assert_eq!(t.of_rank(2).collect::<Vec<_>>(), vec![("pp", &[2, 0][..], 0), ("tp", &[3, 2][..], 1)]);
        assert_eq!(
            t.of_rank(3).collect::<Vec<_>>(),
            vec![("pp", &[1, 3][..], 1), ("sub", &[3, 0][..], 0), ("tp", &[3, 2][..], 0)]
        );
        assert!(t.of_rank(4).next().is_none());
    }

    #[test]
    fn json_roundtrip_and_bad_json_rejected() {
        let t = GroupTable::new(4, groups(&[("tp", vec![vec![2, 0], vec![3, 1]])])).unwrap();
        let text = serde_json::to_string(&t).unwrap();
        let back: GroupTable = serde_json::from_str(&text).unwrap();
        assert_eq!(back, t);

        let single: GroupTable = serde_json::from_value(json!({"world_size": 1})).unwrap();
        assert_eq!(single.world_size(), 1);
        assert!(single.of_rank(0).next().is_none());

        let bad_json = [
            json!({"world_size": 0}),
            json!({"world_size": 2, "groups": {"": [[0, 1]]}}),
            json!({"world_size": 2, "groups": {"tp": [[0]]}}),
            json!({"world_size": 2, "groups": {"tp": [[0, 1], [1, 0]]}}),
            json!({"world_size": 2, "groups": {"tp": [[0, 2]]}}),
            json!({"world_size": 2, "extra": true}),
        ];
        for v in bad_json {
            assert!(serde_json::from_value::<GroupTable>(v.clone()).is_err(), "accepted bad table: {v}");
        }
    }
}
