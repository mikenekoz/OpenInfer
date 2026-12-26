use super::*;
use serde_json::{json, Value};

fn spec(mut groups: Value) -> CacheSpec {
    for group in groups.as_array_mut().unwrap() {
        group["entries"] = json!([{"name": "layer", "parts": [{"name": "x", "shape": [1], "dtype": "bf16"}]}]);
    }
    CacheSpec::from_json(&json!({"version": 1, "base_block_size": 16, "groups": groups}).to_string()).unwrap()
}

fn kv_rules(block_size: u32, coverage: Value) -> RestoreRules {
    let kv = spec(json!([{"name": "kv", "kind": "paged", "block_size": block_size, "coverage": coverage}]));
    RestoreRules::new(&kv, StateRestore::Replay).unwrap()
}

fn hybrid() -> CacheSpec {
    spec(json!([
        {"name": "state", "kind": "state", "checkpoint_align": 32, "replay": {"from": "input", "graph": "replay"}},
        {"name": "input", "kind": "paged", "block_size": 48},
        {"name": "kv", "kind": "paged", "block_size": 32}
    ]))
}

fn resume(rules: &RestoreRules, cap: Pos, live: ReplayBase, stored: &[&[Pos]]) -> Recipe {
    let unit_at = |pos, group: GroupId| stored[group].iter().position(|&p| p == pos).map(|i| UnitId(i as u32 + 1));
    best_resume(rules, cap, &[16, 32, 48, 64, 80, 96], &unit_at, live)
}

fn pages(group: GroupId, pairs: &[(u32, u32)]) -> GroupResume {
    GroupResume::Pages { group, pages: pairs.iter().map(|&(k, id)| (k, UnitId(id))).collect() }
}

#[test]
fn all_past_needs_a_contiguous_prefix_through_the_cap() {
    let rules = kv_rules(16, json!("all_past"));
    for (cap, stored, len) in
        [(96, &[16, 32, 48][..], 48), (96, &[16, 32, 64, 80, 96], 32), (47, &[16, 32, 48, 64], 32)]
    {
        assert_eq!(resume(&rules, cap, ReplayBase::Initial, &[stored]).len, len);
    }
}

#[test]
fn larger_pages_skip_partial_boundaries() {
    let rules = kv_rules(32, json!("all_past"));
    assert_eq!((rules.base_block_size(), rules.step()), (16, 32));
    for (cap, len, expected) in [(16, 0, &[][..]), (48, 32, &[(0, 1)][..]), (64, 64, &[(0, 1), (1, 2)][..])] {
        assert_eq!(
            resume(&rules, cap, ReplayBase::Initial, &[&[32, 64]]),
            Recipe { len, kv_match: len, groups: vec![pages(0, expected)] }
        );
    }
}

#[test]
fn only_active_page_sizes_contribute_to_step() {
    let spec = hybrid();
    let kv = GroupRule::Pages { block_size: 32, coverage: Coverage::AllPast, replay_source: false };
    let checkpoint = RestoreRules::new(&spec, StateRestore::FromCheckpoint { every: 32 }).unwrap();
    assert_eq!(checkpoint.step(), 32);
    assert_eq!(checkpoint.groups(), &[GroupRule::Checkpoint, GroupRule::Inactive, kv]);

    let replay = RestoreRules::new(&spec, StateRestore::Replay).unwrap();
    assert_eq!(replay.step(), 96);
    assert_eq!(
        replay.groups(),
        &[
            GroupRule::Replay { source: 1 },
            GroupRule::Pages { block_size: 48, coverage: Coverage::AllPast, replay_source: true },
            kv,
        ]
    );
}

#[test]
fn checkpoints_and_kv_must_both_be_present() {
    let rules = RestoreRules::new(&hybrid(), StateRestore::FromCheckpoint { every: 32 }).unwrap();
    let checkpoints = &[32, 96];
    let check = |kv: &[Pos], len, kv_match, unit, expected: &[(u32, u32)]| {
        assert_eq!(
            resume(&rules, 96, ReplayBase::Initial, &[checkpoints, &[], kv]),
            Recipe { len, kv_match, groups: vec![GroupResume::Checkpoint { group: 0, unit }, pages(2, expected)] }
        );
    };
    check(&[32, 64, 96], 96, 96, Some(UnitId(2)), &[(0, 1), (1, 2), (2, 3)]);
    check(&[32, 64], 32, 64, Some(UnitId(1)), &[(0, 1)]);
    check(&[32, 96], 32, 32, Some(UnitId(1)), &[(0, 1)]);
    check(&[64, 96], 0, 0, None, &[]);
}

#[test]
fn a_gap_can_age_out_of_a_window() {
    let rules = kv_rules(16, json!({"window": 17}));
    for (cap, len, expected) in [(48, 16, &[(0, 1)][..]), (64, 64, &[(2, 2), (3, 3)][..])] {
        assert_eq!(
            resume(&rules, cap, ReplayBase::Initial, &[&[16, 48, 64]]),
            Recipe { len, kv_match: len, groups: vec![pages(0, expected)] }
        );
    }
}

#[test]
fn sink_and_window_require_the_union_of_overlapping_pages() {
    let rules = kv_rules(16, json!({"sink_and_window": [17, 17]}));
    let check = |cap, kv: &[Pos], len, expected: &[(u32, u32)]| {
        assert_eq!(
            resume(&rules, cap, ReplayBase::Initial, &[kv]),
            Recipe { len, kv_match: len, groups: vec![pages(0, expected)] }
        );
    };
    check(96, &[16, 32, 80, 96], 96, &[(0, 1), (1, 2), (4, 3), (5, 4)]);
    check(48, &[16, 32, 48], 48, &[(0, 1), (1, 2), (2, 3)]);
    check(96, &[16, 80, 96], 16, &[(0, 1)]);
}

#[test]
fn replay_extends_page_coverage_from_the_base_of_each_candidate() {
    use ReplayBase::{Initial, Live};

    let spec = spec(json!([
        {"name": "input", "kind": "paged", "block_size": 16, "coverage": {"window": 1}},
        {"name": "state", "kind": "state", "checkpoint_align": 16, "replay": {"from": "input", "graph": "replay"}}
    ]));
    let rules = RestoreRules::new(&spec, StateRestore::Replay).unwrap();
    let check = |live, input: &[Pos], len, base, expected: &[(u32, u32)]| {
        assert_eq!(
            resume(&rules, 64, live, &[input, &[]]),
            Recipe {
                len,
                kv_match: len,
                groups: vec![pages(0, expected), GroupResume::Replay { group: 1, base, source: 0 }]
            }
        );
    };
    check(Initial, &[16, 32, 48, 64], 64, Initial, &[(0, 1), (1, 2), (2, 3), (3, 4)]);
    check(Initial, &[32, 48, 64], 0, Initial, &[]);
    check(Live(31), &[32, 48, 64], 64, Live(31), &[(1, 1), (2, 2), (3, 3)]);
    check(Live(64), &[64], 64, Live(64), &[(3, 1)]);
    check(Live(63), &[16, 48], 16, Initial, &[(0, 1)]);
}

#[test]
fn rejects_invalid_checkpoint_intervals_and_missing_derivations() {
    let spec = spec(json!([
        {"name": "input", "kind": "paged", "block_size": 16},
        {"name": "a", "kind": "state", "checkpoint_align": 16, "replay": {"from": "input", "graph": "replay"}},
        {"name": "b", "kind": "state", "checkpoint_align": 32}
    ]));
    for (every, group, align) in [(0, "a", 16), (48, "b", 32)] {
        assert_eq!(
            RestoreRules::new(&spec, StateRestore::FromCheckpoint { every }),
            Err(RestoreError::Every { group: group.into(), every, align })
        );
    }
    assert_eq!(RestoreRules::new(&spec, StateRestore::Replay), Err(RestoreError::NoDerivation { group: "b".into() }));
}

#[test]
fn checkpoint_stride() {
    let spec = |kv_block: u32| {
        let s = serde_json::json!({"version": 1, "base_block_size": 16, "groups": [
            {"name": "kv", "kind": "paged", "block_size": kv_block, "entries": [
                {"name": "l", "parts": [{"name": "k", "shape": [kv_block], "dtype": "f32"}]}]},
            {"name": "s", "kind": "state", "checkpoint_align": 16, "entries": [
                {"name": "l", "parts": [{"name": "s", "shape": [4], "dtype": "f32"}]}]}]});
        CacheSpec::from_json(&s.to_string()).unwrap()
    };
    let every = |n| StateRestore::FromCheckpoint { every: n };
    assert_eq!(RestoreRules::new(&spec(16), every(48)).unwrap().checkpoint_stride(), Some(16));
    // checkpoints must also be resume points: multiples of the 32-token pages
    assert_eq!(RestoreRules::new(&spec(32), every(48)).unwrap().checkpoint_stride(), Some(32));
    assert_eq!(RestoreRules::new(&spec(16), every(48)).unwrap().restore(), every(48));
}

#[test]
fn local_state_does_not_restrict_shared_checkpoint_positions() {
    let cache = spec(json!([
        {"name": "read", "kind": "state", "checkpoint_align": 32},
        {"name": "refine", "kind": "state", "checkpoint_align": 256}
    ]));
    let mut rules = RestoreRules::new(&cache, StateRestore::FromCheckpoint { every: 256 }).unwrap();
    rules.exclude_local_state(&cache, 1);
    assert_eq!(rules.checkpoint_stride(), Some(32));
    assert_eq!(resume(&rules, 96, ReplayBase::Initial, &[&[96], &[]]).len, 96);
}
