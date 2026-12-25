//! What a program is made of: its stages and engines, and the ranks they are on (docs/stages.md).
//! The front process writes it down once; every rank reads the same.

use std::collections::HashSet;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PROGRAM_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramSpec {
    pub version: u32,
    pub parts: Vec<PartSpec>,
    /// The GPU of each rank. Two ranks can share one.
    pub devices: Vec<u32>,
    /// The checkpoint whose tokenizer the text goes through.
    pub checkpoint: PathBuf,
    /// Bytes a rank with an engine keeps for values from other ranks, if a stage is on one.
    pub transfer_memory: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartSpec {
    pub name: String,
    /// One replica on each.
    pub ranks: Vec<usize>,
    pub archive: PartArchive,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartArchive {
    /// [`openinfer_core::stage::StageArchive`]
    Stage(Value),
    /// [`openinfer_core::config::Archive`]
    Engine(Value),
}

impl ProgramSpec {
    pub fn parse(text: &str) -> Result<Self, String> {
        let spec: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if spec.version != PROGRAM_VERSION {
            return Err(format!("program version {} is not supported (expected {PROGRAM_VERSION})", spec.version));
        }
        let mut names = HashSet::new();
        let mut used = vec![false; spec.devices.len()];
        for part in &spec.parts {
            let name = &part.name;
            if !names.insert(name) {
                return Err(format!("two parts are named {name:?}"));
            }
            if part.ranks.is_empty() {
                return Err(format!("{name:?} is on no rank"));
            }
            let mut own = HashSet::new();
            for &rank in &part.ranks {
                if !own.insert(rank) {
                    return Err(format!("{name:?} has two replicas on rank {rank}"));
                }
                *used.get_mut(rank).ok_or_else(|| {
                    format!("{name:?} is on rank {rank}, but there are {} ranks", spec.devices.len())
                })? = true;
            }
        }
        if let Some(rank) = used.iter().position(|used| !used) {
            return Err(format!("nothing is on rank {rank}"));
        }
        if !spec.parts.iter().any(|p| matches!(p.archive, PartArchive::Engine(_))) {
            return Err("a program needs an engine to serve".into());
        }
        Ok(spec)
    }

    /// Whether requests on `rank` may need values from other ranks.
    pub fn imports(&self, rank: usize) -> bool {
        let here = |p: &&PartSpec| p.ranks.contains(&rank);
        let engine = |p: &PartSpec| matches!(p.archive, PartArchive::Engine(_));
        // a stage with replicas here and elsewhere counts: the front picks one per call
        self.parts.iter().filter(here).any(engine)
            && self.parts.iter().any(|p| !engine(p) && p.ranks.iter().any(|&r| r != rank))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(parts: &[(&str, &[usize], &str)], ranks: usize) -> Result<ProgramSpec, String> {
        let parts: Vec<Value> = parts
            .iter()
            .map(|(name, ranks, kind)| json!({"name": name, "ranks": ranks, "archive": {*kind: {}}}))
            .collect();
        let devices = vec![0; ranks];
        let spec = json!({"version": 1, "parts": parts, "devices": devices, "checkpoint": "/x", "transfer_memory": 1});
        ProgramSpec::parse(&spec.to_string())
    }

    #[test]
    fn placements_are_checked() {
        for (parts, ranks, want) in [
            (&[("a", &[0][..], "engine"), ("a", &[0], "stage")][..], 1, "two parts are named \"a\""),
            (&[("a", &[], "engine")], 1, "on no rank"),
            (&[("a", &[0, 0], "engine")], 1, "two replicas on rank 0"),
            (&[("a", &[1], "engine")], 1, "is on rank 1, but there are 1 ranks"),
            (&[("a", &[0], "engine")], 2, "nothing is on rank 1"),
            (&[("a", &[0], "stage")], 1, "needs an engine"),
        ] {
            assert!(spec(parts, ranks).unwrap_err().contains(want), "{want}");
        }
        let s = spec(&[("v", &[0, 1], "stage"), ("a", &[1, 2], "engine")], 3).unwrap();
        assert_eq!([0, 1, 2].map(|r| s.imports(r)), [false, true, true]);
        let s = spec(&[("v", &[0], "stage"), ("a", &[0], "engine")], 1).unwrap();
        assert!(!s.imports(0));
    }
}
