//! What a program is made of: its stages and engines, and the ranks they are on.
//! The front process writes it down once; every rank reads the same.

use std::collections::HashSet;
use std::path::PathBuf;

use openinfer_core::api::comm::GroupTable;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PROGRAM_VERSION: u32 = 4;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramSpec {
    pub version: u32,
    /// Manual engine steps with raw token events, no HTTP or tokenizer.
    #[serde(default)]
    pub manual: bool,
    pub parts: Vec<PartSpec>,
    /// The GPU of each rank. Two ranks can share one.
    pub devices: Vec<u32>,
    /// The checkpoint whose tokenizer the text goes through.
    #[serde(default)]
    pub checkpoint: PathBuf,
    /// Bytes a rank with an engine keeps for values from other ranks, if a stage is on one.
    pub transfer_memory: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartSpec {
    pub name: String,
    /// Its replicas, each the ranks that make it up. The first of them leads the others.
    pub ranks: Vec<Vec<usize>>,
    pub archive: PartArchive,
    /// Who talks to whom within a replica, by position in it; for an engine on several ranks.
    #[serde(default)]
    pub groups: Option<GroupTable>,
}

impl PartSpec {
    /// The replica `rank` is in, and its position there.
    pub fn replica_of(&self, rank: usize) -> Option<(&[usize], usize)> {
        self.ranks.iter().find_map(|r| Some((r.as_slice(), r.iter().position(|&x| x == rank)?)))
    }

    /// Ranks per replica.
    pub fn size(&self) -> usize {
        self.ranks[0].len()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartArchive {
    /// [`openinfer_core::stage::StageArchive`]
    Stage(Vec<Value>),
    /// [`openinfer_core::config::Archive`], one for each rank of a replica.
    Engine(Vec<Value>),
}

impl ProgramSpec {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut raw: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if raw["version"] == 3 {
            raw["version"] = PROGRAM_VERSION.into();
            if let Some(parts) = raw["parts"].as_array_mut() {
                for part in parts {
                    if let Some(archive) = part["archive"].get_mut("stage") {
                        *archive = Value::Array(vec![archive.take()]);
                    }
                }
            }
        }
        let spec: Self = serde_json::from_value(raw).map_err(|e| e.to_string())?;
        if spec.parts.is_empty() {
            return Err("a program needs at least one part".into());
        }
        if spec.manual && spec.parts.iter().any(|p| p.ranks.len() != 1) {
            return Err("local debugging takes one replica per part".into());
        }
        if spec.version != PROGRAM_VERSION {
            return Err(format!("program version {} is not supported (expected {PROGRAM_VERSION}), re-export the program from its Python definition", spec.version));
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
            let size = part.size();
            if size == 0 || part.ranks.iter().any(|r| r.len() != size) {
                return Err(format!("{name:?}: every replica needs as many ranks as the others, got {:?}", part.ranks));
            }
            match &part.archive {
                PartArchive::Stage(archives) | PartArchive::Engine(archives) if archives.len() != size => {
                    return Err(format!("{name:?}: {} archives for {size} ranks", archives.len()));
                }
                _ => {}
            }
            let groups = part.groups.as_ref().map_or(1, |g| g.world_size() as usize);
            if groups != size {
                return Err(format!("{name:?}: its groups are for {groups} ranks, a replica has {size}"));
            }
            let mut own = HashSet::new();
            for &rank in part.ranks.iter().flatten() {
                if !own.insert(rank) {
                    return Err(format!("{name:?} is on rank {rank} twice"));
                }
                *used.get_mut(rank).ok_or_else(|| {
                    format!("{name:?} is on rank {rank}, but there are {} ranks", spec.devices.len())
                })? = true;
            }
        }
        // Ranks of one replica wait for each other in every step. Two replicas that share some ranks
        // but not all would come to wait for each other; with the same ranks in the same order,
        // one leader tells them all what comes next.
        let several = |p: &PartSpec| p.ranks.iter().filter(|r| r.len() > 1).cloned().collect::<Vec<_>>();
        let replicas: Vec<_> = spec.parts.iter().flat_map(|p| several(p).into_iter().map(|r| (&p.name, r))).collect();
        for (i, (a, ra)) in replicas.iter().enumerate() {
            for (b, rb) in &replicas[..i] {
                if ra != rb && ra.iter().any(|r| rb.contains(r)) {
                    return Err(format!(
                        "{b:?} on ranks {rb:?} and {a:?} on ranks {ra:?} would wait for each other: \
                         give them the same ranks, in the same order, or none in common"
                    ));
                }
            }
        }
        if let Some(rank) = used.iter().position(|used| !used).filter(|_| !spec.manual) {
            return Err(format!("nothing is on rank {rank}"));
        }
        if !spec.manual && !spec.parts.iter().any(|p| matches!(p.archive, PartArchive::Engine(_))) {
            return Err("a program needs an engine to serve".into());
        }
        Ok(spec)
    }

    /// Whether requests on `rank` may need values from other ranks.
    pub fn imports(&self, rank: usize) -> bool {
        let member = |p: &PartSpec| p.replica_of(rank).is_some();
        let engine = |p: &PartSpec| matches!(p.archive, PartArchive::Engine(_));
        // a stage with replicas here and elsewhere counts: the front picks one per call
        self.parts.iter().any(|p| engine(p) && member(p))
            && self.parts.iter().any(|p| !engine(p) && p.ranks.iter().flatten().any(|&r| r != rank))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(parts: &[(&str, &[&[usize]], &str)], ranks: usize) -> Result<ProgramSpec, String> {
        let part = |(name, ranks, kind): &(&str, &[&[usize]], &str)| {
            let size = ranks.first().map_or(1, |r| r.len());
            let archive = json!(vec![json!({}); size]);
            let groups = if size > 1 { json!({"world_size": size, "groups": {}}) } else { Value::Null };
            json!({"name": name, "ranks": ranks, "archive": {*kind: archive}, "groups": groups})
        };
        let parts: Vec<Value> = parts.iter().map(part).collect();
        let devices = vec![0; ranks];
        let spec = json!({"version": PROGRAM_VERSION, "parts": parts, "devices": devices, "checkpoint": "/x", "transfer_memory": 1});
        ProgramSpec::parse(&spec.to_string())
    }

    #[test]
    fn placements_are_checked() {
        for (parts, ranks, want) in [
            (&[("a", &[&[0][..]][..], "engine"), ("a", &[&[0]], "stage")][..], 1, "two parts are named \"a\""),
            (&[("a", &[], "engine")], 1, "on no rank"),
            (&[("a", &[&[0], &[0]], "engine")], 1, "on rank 0 twice"),
            (&[("a", &[&[0, 0]], "engine")], 1, "on rank 0 twice"),
            (&[("a", &[&[1]], "engine")], 1, "is on rank 1, but there are 1 ranks"),
            (&[("a", &[&[0]], "engine")], 2, "nothing is on rank 1"),
            (&[("a", &[&[0]], "stage")], 1, "needs an engine"),
            (&[("a", &[&[0, 1], &[2]], "engine")], 3, "as many ranks as the others"),
            (&[("a", &[&[0, 1]], "engine"), ("b", &[&[1, 2]], "engine")], 3, "would wait for each other"),
            (&[("a", &[&[0, 1]], "engine"), ("b", &[&[1, 0]], "engine")], 2, "would wait for each other"),
        ] {
            assert!(spec(parts, ranks).unwrap_err().contains(want), "{want}");
        }
        let s = spec(&[("v", &[&[0], &[1]], "stage"), ("a", &[&[1], &[2]], "engine")], 3).unwrap();
        assert_eq!([0, 1, 2].map(|r| s.imports(r)), [false, true, true]);
        let s = spec(&[("v", &[&[0]], "stage"), ("a", &[&[0]], "engine")], 1).unwrap();
        assert!(!s.imports(0));
        // two engines on the same ranks, and one that shares a rank but waits for nobody
        let parts: &[(&str, &[&[usize]], &str)] = &[
            ("v", &[&[0]], "stage"),
            ("a", &[&[1, 2], &[3, 4]], "engine"),
            ("b", &[&[1, 2]], "engine"),
            ("c", &[&[2]], "engine"),
        ];
        let s = spec(parts, 5).unwrap();
        assert_eq!([0, 1, 2, 3, 4].map(|r| s.imports(r)), [false, true, true, true, true]);
        assert_eq!(s.parts[1].replica_of(4), Some((&[3, 4][..], 1)));
    }
}
