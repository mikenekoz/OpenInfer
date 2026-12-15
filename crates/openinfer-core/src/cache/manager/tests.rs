use openinfer_api::prefix::{NamespaceKey, RequestPath};
use serde_json::json;

use super::*;
use crate::cache::index::{HashIndex, NoneIndex};
use crate::device::DeviceArena;

const KV: GroupId = 0;
const STATE: GroupId = 1;

/// `kv` (16-token pages) and, with `state`, a recurrent state group checkpointed at 16s.
fn pools(state: bool, kv_units: u64) -> CachePools {
    let mut groups = vec![json!({"name": "kv", "kind": "paged", "block_size": 16, "entries": [
        {"name": "l0", "parts": [{"name": "k", "shape": [16, 2], "dtype": "f32"}]}]})];
    if state {
        groups.push(json!({"name": "state", "kind": "state", "checkpoint_align": 16, "entries": [
            {"name": "l1", "parts": [{"name": "s", "shape": [4], "dtype": "f32"}]}]}));
    }
    let spec = json!({"version": 1, "base_block_size": 16, "groups": groups});
    let spec = CacheSpec::from_json(&spec.to_string()).unwrap();
    let units: Vec<u64> = if state { vec![kv_units, 4] } else { vec![kv_units] };
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    CachePools::carve(&arena, spec, &units).unwrap()
}

fn manager(state: bool, index: Box<dyn PrefixIndex>) -> KvManager {
    let restore = StateRestore::FromCheckpoint { every: 32 };
    KvManager::new(&pools(state, 12), restore, index, CheckpointPolicy::default()).unwrap()
}

/// A request whose first `n` tokens are 0, 1, 2, ... (plus `tail` after them).
fn path(n: u32, tail: &[u32]) -> RequestPath {
    let mut p = RequestPath::new(NamespaceKey([7; 32]), 16, true);
    let tokens: Vec<u32> = (0..n).chain(tail.iter().copied()).collect();
    p.extend(&tokens, &[]).unwrap();
    p
}

/// What a request does after prefilling: one sealed unit per page (and checkpoint), held by it.
fn prefill(m: &mut KvManager, group: GroupId, n: usize) -> Vec<UnitId> {
    (0..n)
        .map(|_| {
            let u = m.store_mut(group).alloc().unwrap();
            m.store_mut(group).seal(u).unwrap();
            u
        })
        .collect()
}

fn pages(units: &[UnitId]) -> Vec<Published> {
    units.iter().enumerate().map(|(k, &unit)| Published { pos: (k as u32 + 1) * 16, group: KV, unit }).collect()
}

fn checkpoint(m: &mut KvManager, path: &RequestPath, pos: Pos, unit: UnitId) -> Result<CheckpointOutcome, CacheError> {
    m.publish_checkpoint(&path.path(), pos, &[(STATE, unit)], CheckpointTier::Probation, 1)
}

fn kv_pages(recipe: &Recipe) -> Vec<(u32, UnitId)> {
    match &recipe.groups[0] {
        GroupResume::Pages { pages, .. } => pages.clone(),
        g => panic!("{g:?}"),
    }
}

#[test]
fn publish_then_resume() {
    let mut m = manager(false, Box::new(HashIndex::new()));
    let a = path(48, &[]);
    let units = prefill(&mut m, KV, 3);
    let out = m.publish(&a.path(), &pages(&units), 1).unwrap();
    assert_eq!(out, vec![PublishOutcome::Accepted; 3]);
    assert_eq!(m.stats(), CacheStats { boundaries: 3, cached_units: 3, ..CacheStats::default() });
    assert_eq!(m.store(KV).refs(units[0]), Ok(2)); // the request and the cache

    // b shares the first 40 tokens: it resumes at the last whole page, 32
    let b = path(40, &[999; 30]);
    let probe = m.probe(&b.path(), b.len() - 1, ReplayBase::Initial);
    assert_eq!(probe.len, 32);
    assert_eq!(kv_pages(&probe), vec![(0, units[0]), (1, units[1])]);
    assert_eq!(m.store(KV).refs(units[0]), Ok(2), "probe holds nothing");

    let plan = m.acquire(&b.path(), b.len() - 1, ReplayBase::Initial, 2).unwrap();
    assert_eq!(plan.recipe, probe);
    assert_eq!(plan.held, vec![(KV, units[0]), (KV, units[1])]);
    assert_eq!(m.store(KV).refs(units[0]), Ok(3));
    m.release(&plan.held).unwrap();
    assert_eq!(m.store(KV).refs(units[0]), Ok(2));

    // the cap leaves the last token to compute: a 48-token prompt resumes at 32
    assert_eq!(m.probe(&a.path(), a.len() - 1, ReplayBase::Initial).len, 32);
    assert_eq!(m.probe(&a.path(), a.len(), ReplayBase::Initial).len, 48);
}

#[test]
fn duplicates_are_reported() {
    let mut m = manager(false, Box::new(HashIndex::new()));
    let a = path(32, &[]);
    let first = prefill(&mut m, KV, 2);
    m.publish(&a.path(), &pages(&first), 1).unwrap();
    // a second request computed the same prefix at the same time
    let second = prefill(&mut m, KV, 2);
    let out = m.publish(&a.path(), &pages(&second), 2).unwrap();
    assert_eq!(out, vec![PublishOutcome::Duplicate(first[0]), PublishOutcome::Duplicate(first[1])]);
    assert_eq!(m.store(KV).refs(second[0]), Ok(1), "not cached: only its request holds it");
}

#[test]
fn no_index_caches_nothing() {
    let mut m = manager(false, Box::new(NoneIndex));
    assert!(!m.needs_block_keys());
    assert!(!m.prefix_cache_enabled());
    let a = path(32, &[]);
    let units = prefill(&mut m, KV, 2);
    assert_eq!(m.publish(&a.path(), &pages(&units), 1).unwrap(), vec![PublishOutcome::Ignored; 2]);
    assert_eq!(m.store(KV).refs(units[0]), Ok(1));
    assert_eq!(m.probe(&a.path(), 32, ReplayBase::Initial).len, 0);
    assert_eq!(m.stats(), CacheStats::default());
}

#[test]
fn eviction_frees_unused_pages_from_the_end() {
    let mut m = manager(false, Box::new(HashIndex::new()));
    let a = path(64, &[]);
    let units = prefill(&mut m, KV, 4);
    m.publish(&a.path(), &pages(&units), 1).unwrap();
    m.release(&units.iter().map(|&u| (KV, u)).collect::<Vec<_>>()).unwrap(); // a finished

    // b is using the first page
    let b = path(16, &[5; 10]);
    let plan = m.acquire(&b.path(), 20, ReplayBase::Initial, 2).unwrap();
    assert_eq!(plan.recipe.len, 16);

    // ask for more than can go: the pages at 64, 48, 32 are freed; the one b holds stays
    assert_eq!(m.evict(KV, 10).unwrap(), 3);
    assert_eq!(m.store(KV).state(units[3]), Ok(UnitState::Free));
    assert_eq!(m.stats(), CacheStats { boundaries: 1, cached_units: 1, ..CacheStats::default() });
    assert_eq!(m.probe(&a.path(), 64, ReplayBase::Initial).len, 16);
    m.release(&plan.held).unwrap();
    assert_eq!(m.evict(KV, 1).unwrap(), 1);
    assert_eq!(m.stats(), CacheStats::default());
}

#[test]
fn least_recently_used_paths_go_first() {
    let mut m = manager(false, Box::new(HashIndex::new()));
    let (a, b) = (path(32, &[]), path(16, &[100; 16]));
    let ua = prefill(&mut m, KV, 2);
    m.publish(&a.path(), &pages(&ua), 1).unwrap();
    let ub = prefill(&mut m, KV, 1);
    m.publish(&b.path(), &[Published { pos: 32, group: KV, unit: ub[0] }], 2).unwrap(); // shares page 0
    m.release(&[(KV, ua[0]), (KV, ua[1]), (KV, ub[0])]).unwrap();
    // a is used again later than b
    let plan = m.acquire(&a.path(), 32, ReplayBase::Initial, 3).unwrap();
    m.release(&plan.held).unwrap();
    assert_eq!(m.evict(KV, 1).unwrap(), 1);
    assert_eq!(m.store(KV).state(ub[0]), Ok(UnitState::Free), "b's page was the oldest leaf");
    assert_eq!(m.probe(&a.path(), 32, ReplayBase::Initial).len, 32);
}

#[test]
fn checkpoints_resume_and_evict_alone() {
    let mut m = manager(true, Box::new(HashIndex::new()));
    let a = path(64, &[]);
    let kv = prefill(&mut m, KV, 4);
    let ck = prefill(&mut m, STATE, 2);
    assert_eq!(m.publish(&a.path(), &pages(&kv), 1).unwrap(), vec![PublishOutcome::Accepted; 4]);
    assert_eq!(checkpoint(&mut m, &a, 32, ck[0]).unwrap(), CheckpointOutcome::Accepted);
    assert_eq!(checkpoint(&mut m, &a, 64, ck[1]).unwrap(), CheckpointOutcome::Accepted);
    m.release(&[(STATE, ck[0]), (STATE, ck[1])]).unwrap();

    let b = path(64, &[1; 9]);
    let r = m.probe(&b.path(), b.len() - 1, ReplayBase::Initial);
    assert_eq!(r.len, 64);
    assert_eq!(r.groups[1], GroupResume::Checkpoint { group: STATE, unit: Some(ck[1]) });

    // state pressure: one checkpoint goes, the pages stay
    let plan = m.acquire(&b.path(), 40, ReplayBase::Initial, 2).unwrap(); // uses the one at 32
    assert_eq!(m.evict(STATE, 1).unwrap(), 1);
    assert_eq!(m.store(STATE).state(ck[1]), Ok(UnitState::Free));
    assert_eq!(
        m.stats(),
        CacheStats { boundaries: 4, cached_units: 5, checkpoints_evicted_probation: 1, ..CacheStats::default() }
    );
    assert_eq!(m.probe(&b.path(), b.len() - 1, ReplayBase::Initial).len, 32);
    assert_eq!(m.evict(STATE, 1).unwrap(), 0, "the other one is in use");
    m.release(&plan.held).unwrap();
}

#[test]
fn checkpoints_need_their_pages() {
    let mut m = manager(true, Box::new(HashIndex::new()));
    let a = path(64, &[]);
    let kv = prefill(&mut m, KV, 2);
    let ck = prefill(&mut m, STATE, 1);
    m.publish(&a.path(), &pages(&kv), 1).unwrap();
    // pages 48 and 64 are not cached, so a checkpoint at 64 could never be used
    let out = checkpoint(&mut m, &a, 64, ck[0]).unwrap();
    assert_eq!(out, CheckpointOutcome::Ignored);
    assert_eq!(m.store(STATE).refs(ck[0]), Ok(1));
}

#[test]
fn publish_errors() {
    let mut m = manager(false, Box::new(HashIndex::new()));
    let a = path(32, &[]);
    let open = m.store_mut(KV).alloc().unwrap(); // still being written
    let e = m.publish(&a.path(), &[Published { pos: 16, group: KV, unit: open }], 1).unwrap_err();
    assert!(e.to_string().contains("not sealed"), "{e}");
    let sealed = prefill(&mut m, KV, 1)[0];
    let e = m.publish(&a.path(), &[Published { pos: 24, group: KV, unit: sealed }], 1).unwrap_err();
    assert!(e.to_string().contains("no unit at position 24"), "{e}");
    let e = m.publish(&a.path(), &[Published { pos: 48, group: KV, unit: sealed }], 1).unwrap_err();
    assert!(matches!(e, CacheError::Prefix(PrefixError::PastPath { pos: 48, .. })), "{e}");
    assert_eq!(m.stats(), CacheStats::default(), "no boundary was created on the way");
}

/// A manager over any groups (base block 16), 8 units each (paged: plus the null unit).
fn manager_with(groups: Vec<serde_json::Value>, restore: StateRestore) -> KvManager {
    let units = groups.iter().map(|g| if g["kind"] == "paged" { 9 } else { 8 }).collect::<Vec<u64>>();
    let spec = json!({"version": 1, "base_block_size": 16, "groups": groups});
    let spec = CacheSpec::from_json(&spec.to_string()).unwrap();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let pools = CachePools::carve(&arena, spec, &units).unwrap();
    KvManager::new(&pools, restore, Box::new(HashIndex::new()), CheckpointPolicy::default()).unwrap()
}

fn paged(name: &str, block_size: u32) -> serde_json::Value {
    json!({"name": name, "kind": "paged", "block_size": block_size, "entries": [
        {"name": "l", "parts": [{"name": "x", "shape": [block_size, 2], "dtype": "f32"}]}]})
}

fn state(align: u32, replay_from: Option<&str>) -> serde_json::Value {
    let mut g = json!({"name": "state", "kind": "state", "checkpoint_align": align, "entries": [
        {"name": "l", "parts": [{"name": "s", "shape": [4], "dtype": "f32"}]}]});
    if let Some(from) = replay_from {
        g["replay"] = json!({"from": from, "graph": "replay"});
    }
    g
}

const EVERY_32: StateRestore = StateRestore::FromCheckpoint { every: 32 };

#[test]
fn eviction_leaves_paths_without_the_group_alone() {
    // two page groups with their own lifetimes; b's path only has units of the second one
    let mut m = manager_with(vec![paged("kv", 16), paged("other", 16)], EVERY_32);
    let (a, b) = (path(32, &[]), path(0, &[500; 32]));
    let other = prefill(&mut m, 1, 2);
    let at = |k: usize| (k as u32 + 1) * 16;
    m.publish(&b.path(), &[0, 1].map(|k| Published { pos: at(k), group: 1, unit: other[k] }), 1).unwrap();
    let kv = prefill(&mut m, KV, 2);
    m.publish(&a.path(), &pages(&kv), 2).unwrap();
    m.release(&[(1, other[0]), (1, other[1]), (KV, kv[0]), (KV, kv[1])]).unwrap();

    // b's path is the least recently used, but holds no kv unit
    assert_eq!(m.evict(KV, 8).unwrap(), 2);
    assert_eq!(m.store(1).state(other[1]), Ok(UnitState::Sealed));
    assert_eq!(m.stats(), CacheStats { boundaries: 2, cached_units: 2, ..CacheStats::default() });
}

#[test]
fn checkpoints_only_where_a_request_can_resume() {
    // 32-token pages over base 16: resume points are multiples of 32, so is every checkpoint
    let mut m = manager_with(vec![paged("kv", 32), state(16, None)], EVERY_32);
    let a = path(64, &[]);
    let kv = prefill(&mut m, KV, 2);
    m.publish(
        &a.path(),
        &kv.iter()
            .enumerate()
            .map(|(k, &u)| Published { pos: (k as u32 + 1) * 32, group: KV, unit: u })
            .collect::<Vec<_>>(),
        1,
    )
    .unwrap();
    let ck = prefill(&mut m, STATE, 2);
    let e = checkpoint(&mut m, &a, 48, ck[0]).unwrap_err();
    assert!(e.to_string().contains("no unit at position 48 (units are at multiples of 32)"), "{e}");
    let out = checkpoint(&mut m, &a, 64, ck[1]).unwrap();
    assert_eq!(out, CheckpointOutcome::Accepted);

    // and at multiples of checkpoint_align
    let mut m = manager_with(vec![paged("kv", 16), state(32, None)], EVERY_32);
    let kv = prefill(&mut m, KV, 1);
    m.publish(&a.path(), &pages(&kv), 1).unwrap();
    let ck = prefill(&mut m, STATE, 1)[0];
    let e = checkpoint(&mut m, &a, 16, ck).unwrap_err();
    assert!(e.to_string().contains("multiples of 32"), "{e}");
}

#[test]
fn groups_unused_by_the_restore_mode_are_not_cached() {
    let groups = || vec![paged("kv", 16), state(16, Some("log")), paged("log", 16)];
    let a = path(32, &[]);
    // FromCheckpoint: the replay log is never read
    let mut m = manager_with(groups(), EVERY_32);
    let log = prefill(&mut m, 2, 1)[0];
    let e = m.publish(&a.path(), &[Published { pos: 16, group: 2, unit: log }], 1).unwrap_err();
    assert!(e.to_string().contains("\"log\": no pages cached"), "{e}");
    // Replay: state is recomputed, never restored from a checkpoint
    let mut m = manager_with(groups(), StateRestore::Replay);
    let ck = prefill(&mut m, STATE, 1)[0];
    let e = checkpoint(&mut m, &a, 16, ck).unwrap_err();
    assert!(e.to_string().contains("checkpoints disabled"), "{e}");
    assert_eq!(m.stats(), CacheStats::default());
}

#[test]
fn a_unit_that_cannot_be_held_creates_no_boundary() {
    let mut m = manager(false, Box::new(HashIndex::new()));
    let a = path(32, &[]);
    let u = prefill(&mut m, KV, 1)[0];
    // its request let go while the GPU still reads it: on its way out, it cannot be retained
    let lease = m.store_mut(KV).lease(u, false).unwrap();
    m.release(&[(KV, u)]).unwrap();
    let e = m.publish(&a.path(), &[Published { pos: 32, group: KV, unit: u }], 1).unwrap_err();
    assert!(matches!(e, CacheError::Block(_)), "{e}");
    assert_eq!(m.stats(), CacheStats::default());
    assert!(m.store_mut(KV).end_lease(lease).unwrap());
}

fn assert_evictable(m: &mut KvManager, group: GroupId, expected: u32) {
    let predicted = m.evictable(group);
    assert_eq!(predicted, expected);
    assert_eq!(m.evict(group, u32::MAX).unwrap(), predicted);
}

#[test]
fn evictable_stops_at_a_held_middle_page() {
    let mut m = manager(false, Box::new(HashIndex::new()));
    let units = prefill(&mut m, KV, 4);
    m.publish(&path(64, &[]).path(), &pages(&units), 1).unwrap();
    m.release(&[(KV, units[0]), (KV, units[2]), (KV, units[3])]).unwrap();

    assert_evictable(&mut m, KV, 2);
    m.release(&[(KV, units[1])]).unwrap();
    assert_evictable(&mut m, KV, 2);
}

#[test]
fn evictable_excludes_held_and_leased_checkpoints() {
    let mut m = manager(true, Box::new(HashIndex::new()));
    let a = path(96, &[]);
    let kv = prefill(&mut m, KV, 6);
    let ck = prefill(&mut m, STATE, 3);
    m.publish(&a.path(), &pages(&kv), 1).unwrap();
    for (pos, &u) in [32, 64, 96].into_iter().zip(&ck) {
        checkpoint(&mut m, &a, pos, u).unwrap();
    }
    m.release(&[(STATE, ck[0]), (STATE, ck[1]), (STATE, ck[2])]).unwrap();
    let plan = m.acquire(&a.path(), 64, ReplayBase::Initial, 2).unwrap();
    let lease = m.store_mut(STATE).lease(ck[2], false).unwrap();

    assert_evictable(&mut m, STATE, 1);
    m.release(&plan.held).unwrap();
    m.store_mut(STATE).end_lease(lease).unwrap();
    assert_evictable(&mut m, STATE, 2);
}

#[test]
fn evictable_peels_across_page_groups() {
    const OTHER: GroupId = 1;
    let mut m = manager_with(vec![paged("kv", 16), paged("other", 16)], EVERY_32);
    let (a, b) = (path(48, &[]), path(0, &[500; 16]));
    let kv = prefill(&mut m, KV, 2);
    let other = prefill(&mut m, OTHER, 3);
    let mut units = pages(&kv);
    units.extend([
        Published { pos: 16, group: OTHER, unit: other[0] },
        Published { pos: 48, group: OTHER, unit: other[1] },
    ]);
    m.publish(&a.path(), &units, 1).unwrap();
    m.publish(&b.path(), &[Published { pos: 16, group: OTHER, unit: other[2] }], 1).unwrap();
    m.release(&[(KV, kv[0]), (KV, kv[1]), (OTHER, other[0]), (OTHER, other[1]), (OTHER, other[2])]).unwrap();
    let lease = m.store_mut(OTHER).lease(other[0], false).unwrap();

    assert_evictable(&mut m, KV, 1);
    m.store_mut(OTHER).end_lease(lease).unwrap();
    assert_evictable(&mut m, KV, 1);
    assert_evictable(&mut m, OTHER, 1);
}

#[test]
fn evictable_windowed_leaf_pins_shared_ancestors() {
    let mut group = paged("kv", 16);
    group["coverage"] = json!({"window": 16});
    let mut m = manager_with(vec![group], EVERY_32);
    let (a, b) = (path(48, &[]), path(32, &[500; 16]));
    let kv = prefill(&mut m, KV, 3);
    let sibling = prefill(&mut m, KV, 1)[0];
    m.publish(&a.path(), &pages(&kv), 1).unwrap();
    m.publish(&b.path(), &[Published { pos: 48, group: KV, unit: sibling }], 1).unwrap();
    m.release(&[(KV, kv[0]), (KV, kv[1]), (KV, kv[2]), (KV, sibling)]).unwrap();
    let plan = m.acquire(&a.path(), 48, ReplayBase::Initial, 2).unwrap();
    assert_eq!(plan.held, vec![(KV, kv[2])]);

    assert_evictable(&mut m, KV, 1);
    m.release(&plan.held).unwrap();
    assert_evictable(&mut m, KV, 3);
}

#[test]
fn checkpoint_lru_tracks_the_position_actually_restored() {
    use CheckpointTier::{Probation, Protected};
    let mut m = manager(true, Box::new(HashIndex::new()));
    let a = path(64, &[]);
    let b = path(0, &[777; 16]);
    let pa = prefill(&mut m, KV, 4);
    let pb = prefill(&mut m, KV, 1);
    m.publish(&a.path(), &pages(&pa), 1).unwrap();
    m.publish(&b.path(), &pages(&pb), 1).unwrap();
    let ck = prefill(&mut m, STATE, 3);
    for (path, pos, unit, tier, tick) in
        [(&a, 32, ck[0], Protected, 1), (&b, 16, ck[1], Protected, 2), (&a, 64, ck[2], Probation, 3)]
    {
        let units = [(STATE, unit)];
        m.publish_checkpoint(&path.path(), pos, &units, tier, tick).unwrap();
        m.release(&units).unwrap();
    }

    // An admission that rolls back has only pinned the checkpoint.
    let plan = m.acquire(&a.path(), 64, ReplayBase::Initial, 4).unwrap();
    m.release(&plan.held).unwrap();
    assert_eq!(m.evictable_checkpoints(STATE, Probation), 1);

    let plan = m.acquire(&a.path(), 64, ReplayBase::Initial, 5).unwrap();
    m.record_checkpoint_restore(&a.path(), plan.recipe.len, 5);
    m.release(&plan.held).unwrap();
    assert_eq!(m.evict_checkpoints(STATE, 1, Probation).unwrap(), 0);
    assert_eq!(m.evict_checkpoints(STATE, 1, Protected).unwrap(), 1);
    assert!(!m.has_checkpoint(&a.path(), 32), "passing 32 did not refresh it");
    assert!(m.has_checkpoint(&b.path(), 16));
    assert!(m.has_checkpoint(&a.path(), 64));
    assert_eq!(m.stats().checkpoints_evicted_protected, 1);
}

#[test]
fn multi_group_checkpoint_ownership_and_boundary_eviction() {
    let mut second = state(32, None);
    second["name"] = json!("state2");
    let mut m = manager_with(vec![paged("kv", 16), state(16, None), second], EVERY_32);
    let a = path(32, &[]);
    let kv = prefill(&mut m, KV, 2);
    m.publish(&a.path(), &pages(&kv), 1).unwrap();
    m.release(&[(KV, kv[0]), (KV, kv[1])]).unwrap();

    let units = [(1, prefill(&mut m, 1, 1)[0]), (2, prefill(&mut m, 2, 1)[0])];
    let publish = |m: &mut KvManager, pos, units: &[(GroupId, UnitId)]| {
        m.publish_checkpoint(&a.path(), pos, units, CheckpointTier::Probation, 1)
    };
    assert!(publish(&mut m, 16, &units).is_err(), "all groups must support the position");
    assert!(publish(&mut m, 32, &units[..1]).is_err(), "both units are required");

    let draining = prefill(&mut m, 2, 1)[0];
    let read = m.store_mut(2).lease(draining, false).unwrap();
    m.release(&[(2, draining)]).unwrap();
    assert!(publish(&mut m, 32, &[units[0], (2, draining)]).is_err());
    assert_eq!(m.store(1).refs(units[0].1), Ok(1), "rolled back the first retain");
    assert!(!m.has_checkpoint(&a.path(), 32));
    m.store_mut(2).end_lease(read).unwrap();

    assert_eq!(publish(&mut m, 32, &units).unwrap(), CheckpointOutcome::Accepted);
    m.release(&units).unwrap();

    let duplicate = [(1, prefill(&mut m, 1, 1)[0]), (2, prefill(&mut m, 2, 1)[0])];
    assert_eq!(publish(&mut m, 32, &duplicate).unwrap(), CheckpointOutcome::Duplicate);
    m.release(&duplicate).unwrap();
    for (g, u) in duplicate {
        assert_eq!(m.store(g).state(u), Ok(UnitState::Free));
    }

    let lease = m.store_mut(2).lease(units[1].1, false).unwrap();
    assert_eq!(m.evictable(1), 0, "a lease on either group keeps the whole checkpoint");
    assert_eq!(m.evict(1, 1).unwrap(), 0);
    m.store_mut(2).end_lease(lease).unwrap();
    assert_eq!(m.evictable(1), 1);
    assert_eq!(m.evict(KV, 1).unwrap(), 1);
    for (g, u) in units {
        assert_eq!(m.store(g).state(u), Ok(UnitState::Free));
    }
    assert!(!m.has_checkpoint(&a.path(), 32));
    assert_eq!(m.stats().checkpoints_evicted_probation, 1);
}

#[test]
fn windowed_checkpoint_needs_its_window_pages() {
    // a 16-token window: restoring at 32 needs the page ending at 32
    let mut kv = paged("kv", 16);
    kv["coverage"] = json!({"window": 16});
    let mut m = manager_with(vec![kv, state(16, None)], EVERY_32);
    let a = path(48, &[]);
    let pages = prefill(&mut m, KV, 2);
    let first = [Published { pos: 16, group: KV, unit: pages[0] }];
    m.publish(&a.path(), &first, 1).unwrap();
    let ck = prefill(&mut m, STATE, 2);
    // the window page is missing: the checkpoint could never be restored
    assert_eq!(checkpoint(&mut m, &a, 32, ck[0]).unwrap(), CheckpointOutcome::Ignored);
    // with the page ending at 32 it can
    m.publish(&a.path(), &[Published { pos: 32, group: KV, unit: pages[1] }], 1).unwrap();
    assert_eq!(checkpoint(&mut m, &a, 32, ck[1]).unwrap(), CheckpointOutcome::Accepted);
}
