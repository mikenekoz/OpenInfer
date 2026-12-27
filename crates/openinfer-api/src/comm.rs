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

use crate::graph::{Graph, TensorId, Transfer, TransferDirection};
use crate::ops::AttrValue;

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GroupError {
    #[error("world_size must be at least 1")]
    EmptyWorld,
    #[error("communication group {name:?}: {message}")]
    Group { name: String, message: String },
    /// Ranks that would wait for each other for good.
    #[error("{0}")]
    Order(String),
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

    /// Whether nobody talks to anybody.
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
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

/// Check that ranks which run `graphs` (by rank) together get to the end. A communicating call returns
/// only when every rank of its list has made it, so the ranks must make their calls in a
/// matching order; if not, they hang, and nothing says why. Plays the calls through.
pub fn check_order(graphs: &[&Graph], table: &GroupTable) -> Result<(), GroupError> {
    if graphs.len() != table.world_size() as usize {
        return Err(GroupError::Order(format!("{} graphs for {} ranks", graphs.len(), table.world_size())));
    }
    let calls = |g: &Graph| -> Vec<usize> { (0..g.nodes().len()).filter(|&n| g.nodes()[n].comm.is_some()).collect() };
    let calls: Vec<Vec<usize>> = graphs.iter().map(|g| calls(g)).collect();
    let mut at = vec![0; graphs.len()];
    let mut completed_pairs: HashSet<(String, u32)> = HashSet::new();
    let next = |at: &[usize], r: usize| calls[r].get(at[r]).copied();
    let what = |at: &[usize], r: usize| match next(at, r) {
        Some(n) => {
            let group = graphs[r].nodes()[n].comm.as_deref().unwrap();
            format!("rank {r} is at {} in group {group:?}", graphs[r].describe_node(n))
        }
        None => format!("rank {r} is done"),
    };
    loop {
        let mut progress = false;
        for r in 0..graphs.len() {
            let Some(n) = next(&at, r) else { continue };
            let group = graphs[r].nodes()[n].comm.as_deref().unwrap();
            let Some((_, list, position)) = table.of_rank(r as u32).find(|g| g.0 == group) else {
                let message = format!("{} uses it, but rank {r} is in no list of it", graphs[r].describe_node(n));
                return Err(GroupError::Group { name: group.into(), message });
            };
            // placement-generated point-to-point copies carry `transfer = {pair, direction}`
            if let Some((tr, peer)) = exchange(graphs[r], n) {
                let Some(&o) = usize::try_from(peer).ok().and_then(|p| list.get(p)) else {
                    return Err(GroupError::Order(format!("{}: there is no rank {peer} in the group", what(&at, r))));
                };
                let o = o as usize;
                if o == r {
                    return Err(GroupError::Order(format!("{}: cannot transfer with itself", what(&at, r))));
                }
                let Some(m) = next(&at, o) else { continue };
                let Some((other_tr, other_peer)) = exchange(graphs[o], m) else { continue };
                let other_group = graphs[o].nodes()[m].comm.as_deref().unwrap();
                if other_group != group {
                    if tr.pair == other_tr.pair {
                        let (a, b) = (what(&at, r), what(&at, o));
                        return Err(GroupError::Order(format!(
                            "{a}, {b}: transfer pair {} uses different groups ({group:?} vs {other_group:?})",
                            tr.pair
                        )));
                    }
                    continue;
                }
                if other_peer != i64::from(position) {
                    if tr.pair == other_tr.pair {
                        let (a, b) = (what(&at, r), what(&at, o));
                        return Err(GroupError::Order(format!(
                            "{a}, {b}: transfer pair {} peer mismatch (peer {other_peer}, expected {position})",
                            tr.pair
                        )));
                    }
                    continue;
                }
                if tr.direction == other_tr.direction {
                    if tr.pair == other_tr.pair {
                        let (a, b) = (what(&at, r), what(&at, o));
                        let dir = match tr.direction {
                            TransferDirection::Send => "send",
                            TransferDirection::Recv => "recv",
                        };
                        return Err(GroupError::Order(format!(
                            "{a}, {b}: transfer pair {} has direction {dir:?} on both ranks",
                            tr.pair
                        )));
                    }
                    continue;
                }
                if tr.pair != other_tr.pair {
                    let (a, b) = (what(&at, r), what(&at, o));
                    return Err(GroupError::Order(format!(
                        "{a}, {b}: transfer pair {} cannot meet transfer pair {}",
                        tr.pair, other_tr.pair
                    )));
                }
                let sends = tr.direction == TransferDirection::Send;
                let (from, to) = if sends { ((r, n), (o, m)) } else { ((o, m), (r, n)) };
                let sent = tensors(graphs[from.0], &graphs[from.0].nodes()[from.1].inputs);
                let taken = tensors(graphs[to.0], &graphs[to.0].nodes()[to.1].outputs);
                if sent != taken {
                    let (a, b) = (what(&at, from.0), what(&at, to.0));
                    return Err(GroupError::Order(format!("{a}, {b}: one sends {sent:?}, the other takes {taken:?}")));
                }
                if !completed_pairs.insert((group.to_owned(), tr.pair)) {
                    let (a, b) = (what(&at, from.0), what(&at, to.0));
                    return Err(GroupError::Order(format!(
                        "{a}, {b}: transfer pair {} is used more than once",
                        tr.pair
                    )));
                }
                at[r] += 1;
                at[o] += 1;
                progress = true;
                continue;
            }
            let here = |&o: &u32| {
                next(&at, o as usize).filter(|&m| graphs[o as usize].nodes()[m].comm.as_deref() == Some(group))
            };
            let Some(heads) = list.iter().map(here).collect::<Option<Vec<usize>>>() else { continue };
            for (&o, &m) in list.iter().zip(&heads) {
                if let Some(why) = differ((graphs[r], n), (graphs[o as usize], m)) {
                    let (a, b) = (what(&at, r), what(&at, o as usize));
                    return Err(GroupError::Order(format!("{a}, {b}: {why}")));
                }
            }
            list.iter().for_each(|&o| at[o as usize] += 1);
            progress = true;
        }
        if !progress {
            break;
        }
    }
    if (0..graphs.len()).all(|r| next(&at, r).is_none()) {
        return Ok(());
    }
    let ranks: Vec<String> = (0..graphs.len()).map(|r| what(&at, r)).collect();
    Err(GroupError::Order(format!("the ranks would wait for each other for good: {}", ranks.join("; "))))
}

/// Whether node `n` is one half of a placement-generated copy from rank to rank: its `(pair, direction)`
/// metadata and the peer position in the group from `attrs.peer`.
fn exchange(g: &Graph, n: usize) -> Option<(Transfer, i64)> {
    let node = &g.nodes()[n];
    let tr = node.transfer?;
    let peer = node.attrs.iter().find(|(k, _)| k == "peer")?;
    match peer.1 {
        AttrValue::Int(peer) => Some((tr, peer)),
        _ => None,
    }
}

/// The dtypes and shapes of tensors.
fn tensors(g: &Graph, ids: &[TensorId]) -> Vec<String> {
    let one = |&id: &TensorId| {
        let t = &g.tensors()[id];
        let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        format!("{} [{}]", t.dtype, shape.join(", "))
    };
    ids.iter().map(one).collect()
}

/// Why two calls cannot be one collective, as far as can be told without knowing the op.
fn differ(a: (&Graph, usize), b: (&Graph, usize)) -> Option<String> {
    let name = |(g, n): (&Graph, usize)| g.ops()[g.nodes()[n].op].name.clone();
    if name(a) != name(b) {
        return Some("they are different ops".into());
    }
    // a root may have more to give or to take than the others, on one side
    let (x, y) = (&a.0.nodes()[a.1], &b.0.nodes()[b.1]);
    let (xi, yi) = (tensors(a.0, &x.inputs), tensors(b.0, &y.inputs));
    let (xo, yo) = (tensors(a.0, &x.outputs), tensors(b.0, &y.outputs));
    (xi != yi && xo != yo).then(|| format!("one gives {xi:?}, the other {yi:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A graph that makes these calls: (op, group, width of the tensor).
    fn calls(calls: &[(&str, &str, i64)]) -> Graph {
        let ops = ["reduce", "gather"].map(
            |n| json!({"name": n, "source": "x.cu", "inputs": ["f32"], "outputs": ["f32"], "attrs": [], "comm": true}),
        );
        let mut tensors = Vec::new();
        let mut nodes = Vec::new();
        for (i, (op, group, width)) in calls.iter().enumerate() {
            tensors.push(
                json!({"id": 2 * i, "kind": "input", "name": format!("x{i}"), "dtype": "f32", "shape": ["T", width]}),
            );
            tensors.push(json!({"id": 2 * i + 1, "kind": "activation", "dtype": "f32", "shape": ["T", width]}));
            let op = usize::from(*op == "gather");
            nodes.push(json!({"op": op, "inputs": [2 * i], "outputs": [2 * i + 1], "comm": group}));
        }
        let graph = json!({"version": 2, "ops": ops, "tensors": tensors, "nodes": nodes, "outputs": {}});
        Graph::from_json(&graph.to_string()).unwrap()
    }

    #[test]
    fn calls_must_meet() {
        let table = groups(&[("tp", vec![vec![0, 1], vec![2, 3]]), ("cp", vec![vec![0, 2], vec![1, 3]])]);
        let table = GroupTable::new(4, table).unwrap();
        let check = |ranks: [&[(&str, &str, i64)]; 4]| {
            let graphs = ranks.map(calls);
            check_order(&graphs.each_ref(), &table).map_err(|e| e.to_string())
        };
        let both: &[_] = &[("reduce", "tp", 4), ("gather", "cp", 4), ("reduce", "tp", 8)];
        assert_eq!(check([both; 4]), Ok(()));
        // the lists of a group do not wait for each other
        let one: &[_] = &[("reduce", "tp", 4)];
        assert_eq!(check([one, one, &[], &[]]), Ok(()));

        // 0 waits for 2 in cp, 2 for 3 in tp, 3 for 1 in cp, 1 for 0 in tp
        let (tp_first, cp_first): (&[_], &[_]) =
            (&[("reduce", "tp", 4), ("reduce", "cp", 4)], &[("reduce", "cp", 4), ("reduce", "tp", 4)]);
        let e = check([cp_first, tp_first, tp_first, cp_first]).unwrap_err();
        assert!(e.contains("wait for each other") && e.contains("rank 3 is at node 0 (reduce) in group \"cp\""), "{e}");
        let e = check([both, &both[..2], both, both]).unwrap_err();
        assert!(e.contains("rank 1 is done"), "{e}");

        let e = check([one, &[("gather", "tp", 4)], &[], &[]]).unwrap_err();
        assert!(e.contains("different ops"), "{e}");
        let e = check([one, &[("reduce", "tp", 5)], &[], &[]]).unwrap_err();
        assert!(e.contains("f32 [T, 4]") && e.contains("f32 [T, 5]"), "{e}");
        let e = check([&[("reduce", "pp", 4)], &[], &[], &[]]).unwrap_err();
        assert!(e.contains("\"pp\"") && e.contains("in no list"), "{e}");
    }

    fn groups(entries: &[(&str, Vec<Vec<u32>>)]) -> BTreeMap<String, Vec<Vec<u32>>> {
        entries.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect()
    }

    /// A graph of copies, as (pair, sends, peer, width, group).
    fn copies_in(copies: &[(u32, bool, i64, i64, &str)]) -> Graph {
        // Arbitrary user op names: no `oi.send.` / `oi.recv.` special-casing.
        let ops = json!([
            {"name": "send_op", "source": "s.cu", "inputs": ["f32"], "outputs": ["f32"], "attrs": [["peer", "i32"]], "comm": true},
            {"name": "recv_op", "source": "r.cu", "inputs": [], "outputs": ["f32"], "attrs": [["peer", "i32"]], "comm": true},
        ]);
        let (mut tensors, mut nodes) = (Vec::new(), Vec::new());
        for (i, &(pair, sends, peer, width, group)) in copies.iter().enumerate() {
            let made = if sends { json!([1]) } else { json!(["T", width]) };
            tensors.push(
                json!({"id": 2 * i, "kind": "input", "name": format!("x{i}"), "dtype": "f32", "shape": ["T", width]}),
            );
            tensors.push(json!({"id": 2 * i + 1, "kind": "activation", "dtype": "f32", "shape": made}));
            let inputs = if sends { vec![2 * i] } else { vec![] };
            let dir = if sends { "send" } else { "recv" };
            nodes.push(json!({
                "op": usize::from(!sends),
                "inputs": inputs,
                "outputs": [2 * i + 1],
                "attrs": {"peer": peer},
                "comm": group,
                "transfer": {"pair": pair, "direction": dir},
            }));
        }
        let graph = json!({"version": 2, "ops": ops, "tensors": tensors, "nodes": nodes, "outputs": {}});
        Graph::from_json(&graph.to_string()).unwrap()
    }

    fn copies(copies: &[(u32, bool, i64, i64)]) -> Graph {
        let with_group: Vec<_> =
            copies.iter().map(|&(pair, sends, peer, w)| (pair, sends, peer, w, "oi.ranks")).collect();
        copies_in(&with_group)
    }

    #[test]
    fn copies_must_meet() {
        let table =
            GroupTable::new(3, groups(&[("oi.ranks", vec![vec![0, 1, 2]]), ("alt", vec![vec![0, 1, 2]])])).unwrap();
        let check = |ranks: [&[(u32, bool, i64, i64)]; 3]| {
            let graphs = ranks.map(copies);
            check_order(&graphs.each_ref(), &table).map_err(|e| e.to_string())
        };
        // only the two ranks of a copy take part in it
        check([&[(0, true, 1, 4), (1, false, 2, 8)], &[(0, false, 0, 4)], &[(1, true, 0, 8)]]).unwrap();
        // both send first (different pairs, deadlock)
        let e = check([&[(0, true, 1, 4), (1, false, 1, 4)], &[(1, true, 0, 4), (0, false, 0, 4)], &[]]).unwrap_err();
        assert!(e.contains("wait for each other"), "{e}");
        // same pair, same direction (both send or both recv)
        let e = check([&[(0, true, 1, 4)], &[(0, true, 0, 4)], &[]]).unwrap_err();
        assert!(e.contains("transfer pair 0 has direction \"send\" on both ranks"), "{e}");
        let e = check([&[(0, false, 1, 4)], &[(0, false, 0, 4)], &[]]).unwrap_err();
        assert!(e.contains("transfer pair 0 has direction \"recv\" on both ranks"), "{e}");
        // opposite directions facing each other, mismatched pair id
        let e = check([&[(0, true, 1, 4)], &[(9, false, 0, 4)], &[]]).unwrap_err();
        assert!(e.contains("transfer pair 0 cannot meet transfer pair 9"), "{e}");
        // same pair id, wrong peer
        let e = check([&[(0, true, 1, 4)], &[(0, false, 2, 4)], &[]]).unwrap_err();
        assert!(e.contains("peer mismatch"), "{e}");
        // different pairs waiting on third rank
        let e = check([&[(0, true, 1, 4)], &[(1, false, 2, 4)], &[]]).unwrap_err();
        assert!(e.contains("wait for each other"), "{e}");
        // mismatched tensor spec
        let e = check([&[(0, true, 1, 4)], &[(0, false, 0, 5)], &[]]).unwrap_err();
        assert!(e.contains("one sends [\"f32 [T, 4]\"], the other takes [\"f32 [T, 5]\"]"), "{e}");
        // peer out of range
        let e = check([&[(0, true, 7, 4)], &[], &[]]).unwrap_err();
        assert!(e.contains("no rank 7"), "{e}");
        // self-transfer
        let e = check([&[(0, true, 0, 4)], &[], &[]]).unwrap_err();
        assert!(e.contains("cannot transfer with itself"), "{e}");
        // reused pair id across two separate transfers
        let four = GroupTable::new(4, groups(&[("oi.ranks", vec![vec![0, 1, 2, 3]])])).unwrap();
        let graphs = [
            copies(&[(0, true, 1, 4)]),
            copies(&[(0, false, 0, 4)]),
            copies(&[(0, true, 3, 4)]),
            copies(&[(0, false, 2, 4)]),
        ];
        let e = check_order(&graphs.each_ref(), &four).unwrap_err().to_string();
        assert!(e.contains("transfer pair 0 is used more than once"), "{e}");
        // mismatched comm group for same pair
        let g0 = copies_in(&[(0, true, 1, 4, "oi.ranks")]);
        let g1 = copies_in(&[(0, false, 0, 4, "alt")]);
        let g2 = copies_in(&[]);
        let e = check_order(&[&g0, &g1, &g2], &table).unwrap_err().to_string();
        assert!(e.contains("different groups"), "{e}");

        // an op named `oi.send.f32` without `transfer` metadata is treated as a regular group collective
        let legacy_named = Graph::from_json(
            &json!({
                "version": 2,
                "ops": [{"name": "oi.send.f32", "source": "s.cu", "inputs": ["f32"], "outputs": ["f32"],
                         "attrs": [["peer", "i32"]], "comm": true}],
                "tensors": [
                    {"id": 0, "kind": "input", "name": "x", "dtype": "f32", "shape": ["T", 4]},
                    {"id": 1, "kind": "activation", "dtype": "f32", "shape": ["T", 4]},
                ],
                "nodes": [{"op": 0, "inputs": [0], "outputs": [1], "attrs": {"peer": 1}, "comm": "oi.ranks"}],
                "outputs": {},
            })
            .to_string(),
        )
        .unwrap();
        let empty = copies(&[]);
        let e = check_order(&[&legacy_named, &legacy_named, &empty], &table).unwrap_err().to_string();
        assert!(e.contains("rank 2 is done"), "{e}");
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
