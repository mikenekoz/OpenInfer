//! The engine against a reference device that executes the framework-defined inputs on the CPU:
//! it writes tokens where `write_slots` say, reads every past token back through `block_table`,
//! and carries a running hash of all tokens through `in_slots` / `out_slots`. Its next token
//! depends on the whole sequence, so any wrong block table, write slot, prefix reuse, checkpoint
//! fork, padding row or preemption shows up as a token different from [`oracle`].

use std::collections::HashMap;

use openinfer_api::cache::CacheSpec;
use openinfer_api::graph::Bindings;
use serde_json::json;

use super::*;
use crate::cache::index::{HashIndex, NoneIndex};
use crate::cache::CachePools;
use crate::device::DeviceArena;
use crate::engine::lower::{cache_input, CU_SEQLENS_Q, SAMPLE_INDICES, SEQ_LENS, TOKEN_IDS};

const VOCAB: u64 = 1000;
const BLOCK: u32 = 4;
const MAX_BLOCKS: u32 = 16; // 64 tokens

fn fold(s: u64, token: u32) -> u64 {
    s.wrapping_mul(1_000_003).wrapping_add(token as u64 + 1)
}

/// The token after `seq`, computed from the whole sequence (`state`: the model has a state group).
fn oracle(seq: &[u32], state: bool) -> u32 {
    let kv: u64 = seq.iter().enumerate().map(|(p, &t)| t as u64 * (p as u64 + 1)).sum();
    let s = if state { seq.iter().fold(0, |s, &t| fold(s, t)) } else { 0 };
    (kv.wrapping_add(s) % VOCAB) as u32
}

/// Generate `n` tokens after `prompt` with the oracle.
fn expected(prompt: &[u32], n: usize, state: bool) -> Vec<u32> {
    let mut seq = prompt.to_vec();
    for _ in 0..n {
        seq.push(oracle(&seq, state));
    }
    seq[prompt.len()..].to_vec()
}

struct RefDevice {
    kv: Vec<u32>,
    state: Vec<u64>,
    buckets: Vec<i64>,
    /// Tokens computed, padding excluded.
    tokens: usize,
    steps: usize,
}

impl RefDevice {
    fn new(kv_units: usize, state_units: usize, buckets: Vec<i64>) -> Self {
        Self { kv: vec![0; kv_units * BLOCK as usize], state: vec![0; state_units], buckets, tokens: 0, steps: 0 }
    }
}

impl Device for RefDevice {
    fn has_input(&self, _name: &str) -> bool {
        true
    }

    fn block_table_width(&self, _group: &str) -> Option<u32> {
        Some(MAX_BLOCKS)
    }

    fn decode_bucket(&self, rows: u32) -> Option<Bindings> {
        let n = *self.buckets.iter().find(|&&b| b >= rows as i64)?;
        Some(Bindings { t: Some(n), b: Some(n), p: None })
    }

    fn run(&mut self, step: &Lowered) -> Result<Vec<i32>, EngineError> {
        let input: HashMap<&str, &[i32]> = step.inputs.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
        let (tokens, cu, lens, sample) =
            (input[TOKEN_IDS], input[CU_SEQLENS_Q], input[SEQ_LENS], input[SAMPLE_INDICES]);
        let table = input[cache_input("kv", "block_table").as_str()];
        let slots = input[cache_input("kv", "write_slots").as_str()];
        let state_in = input.get(cache_input("state", "in_slots").as_str()).copied();
        let state_out = input.get(cache_input("state", "out_slots").as_str()).copied();
        for (t, &slot) in slots.iter().enumerate() {
            if slot >= 0 {
                self.kv[slot as usize] = tokens[t] as u32;
            }
        }
        let rows = lens.len();
        let mut next = vec![0; rows];
        for b in 0..rows {
            let mut s = state_in.map_or(0, |i| if i[b] < 0 { 0 } else { self.state[i[b] as usize] });
            for &t in &tokens[cu[b] as usize..cu[b + 1] as usize] {
                s = fold(s, t as u32);
            }
            if let Some(o) = state_out.filter(|o| o[b] >= 0) {
                self.state[o[b] as usize] = s;
            }
            if sample[b] >= 0 {
                let kv: u64 = (0..lens[b] as usize)
                    .map(|p| {
                        let unit = table[b * MAX_BLOCKS as usize + p / BLOCK as usize] as usize;
                        self.kv[unit * BLOCK as usize + p % BLOCK as usize] as u64 * (p as u64 + 1)
                    })
                    .sum();
                let state = if state_in.is_some() { s } else { 0 };
                next[b] = (kv.wrapping_add(state) % VOCAB) as i32;
            }
            // padding rows read only the null unit: their block table row is all zero
            if table[b * MAX_BLOCKS as usize..(b + 1) * MAX_BLOCKS as usize].iter().any(|&u| u != 0) {
                self.tokens += (cu[b + 1] - cu[b]) as usize;
            }
        }
        self.steps += 1;
        Ok(next)
    }
}

/// A kv group (4-token pages) and, with `state`, a state group checkpointed every 8 tokens.
fn engine(state: bool, kv_units: u64, state_units: u64, cache: bool) -> Engine<RefDevice> {
    engine_with(state, kv_units, state_units, cache, 64)
}

/// Like [`engine`], with at most `max_tokens` tokens per step.
fn engine_with(state: bool, kv_units: u64, state_units: u64, cache: bool, max_tokens: u32) -> Engine<RefDevice> {
    let mut groups = vec![json!({"name": "kv", "kind": "paged", "block_size": BLOCK, "entries": [
        {"name": "l", "parts": [{"name": "k", "shape": [BLOCK], "dtype": "i32"}]}]})];
    let mut units = vec![kv_units];
    if state {
        groups.push(json!({"name": "state", "kind": "state", "checkpoint_align": BLOCK, "entries": [
            {"name": "l", "parts": [{"name": "s", "shape": [2], "dtype": "i32"}]}]}));
        units.push(state_units);
    }
    let spec = json!({"version": 1, "base_block_size": BLOCK, "groups": groups});
    let spec = CacheSpec::from_json(&spec.to_string()).unwrap();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let pools = CachePools::carve(&arena, spec, &units).unwrap();
    let index: Box<dyn openinfer_api::prefix::PrefixIndex> =
        if cache { Box::new(HashIndex::new()) } else { Box::new(NoneIndex) };
    let kv = KvManager::new(&pools, StateRestore::FromCheckpoint { every: 8 }, index).unwrap();
    let cfg = EngineConfig {
        limits: Limits { max_tokens, max_rows: 8 },
        max_seq_len: 64,
        decode_streak: 4,
        namespace: NamespaceKey([1; 32]),
    };
    let device = RefDevice::new(kv_units as usize, state_units as usize, vec![1, 2, 4, 8]);
    Engine::new(cfg, kv, device).unwrap()
}

fn request(prompt: &[u32], n: u32) -> NewRequest {
    NewRequest { prompt: prompt.to_vec(), max_new_tokens: n, stop_tokens: vec![], priority: 0 }
}

/// Step until every request finished; the tokens of each, in submission order.
fn run(e: &mut Engine<RefDevice>, ids: &[ReqId]) -> Vec<Vec<u32>> {
    let mut out: HashMap<ReqId, Vec<u32>> = HashMap::new();
    let mut now = 100;
    while e.pending() > 0 {
        now += 1;
        for o in e.step(now).unwrap() {
            out.entry(o.req).or_default().extend(o.token);
        }
        // a step that could not run is retried and then advances: requests never stall
        assert!(e.stalled_steps() < 2, "stalled with {} requests pending", e.pending());
        assert!(now < 10_000, "no progress");
    }
    ids.iter().map(|id| out.remove(id).unwrap_or_default()).collect()
}

/// After everything finished and the cache is emptied, every unit is free again.
fn assert_no_leaks(e: &mut Engine<RefDevice>) {
    let groups = e.kv().spec().groups().len();
    for g in 0..groups {
        e.kv.evict(g, u32::MAX).unwrap();
        let s = e.kv().store(g);
        assert_eq!(s.free_count(), s.capacity() - s.null_unit().is_some() as u32, "group {g} leaks units");
    }
}

fn prompt(seed: u32, len: u32) -> Vec<u32> {
    (0..len).map(|i| (seed * 31 + i * 7) % VOCAB as u32).collect()
}

#[test]
fn one_request_matches_the_oracle() {
    for state in [false, true] {
        let mut e = engine(state, 40, 8, true);
        let p = prompt(1, 13);
        let id = e.submit(request(&p, 20), 0).unwrap();
        assert_eq!(run(&mut e, &[id]), vec![expected(&p, 20, state)], "state: {state}");
        assert_no_leaks(&mut e);
    }
}

#[test]
fn batches_with_shared_prefixes_match_and_reuse_the_cache() {
    for state in [false, true] {
        let shared = prompt(7, 24);
        let prompts: Vec<Vec<u32>> = (0..6)
            .map(|i| if i % 2 == 0 { [&shared[..], &prompt(i, 5)].concat() } else { prompt(100 + i, 9 + i) })
            .collect();
        let tokens_with = |cache: bool| {
            let mut e = engine(state, 120, 16, cache);
            let ids: Vec<ReqId> = prompts.iter().map(|p| e.submit(request(p, 12), 0).unwrap()).collect();
            let out = run(&mut e, &ids);
            for (p, got) in prompts.iter().zip(&out) {
                assert_eq!(got, &expected(p, 12, state), "state: {state}, cache: {cache}");
            }
            // the same prompts again, now from the cache
            let again: Vec<ReqId> = prompts.iter().map(|p| e.submit(request(p, 3), 0).unwrap()).collect();
            let out = run(&mut e, &again);
            for (p, got) in prompts.iter().zip(&out) {
                assert_eq!(got, &expected(p, 3, state));
            }
            assert_no_leaks(&mut e);
            e.device().tokens
        };
        let (cold, warm) = (tokens_with(false), tokens_with(true));
        assert!(warm < cold, "state: {state}: the cache saved nothing ({warm} vs {cold} tokens)");
    }
}

#[test]
fn memory_pressure_preempts_and_still_matches() {
    for state in [false, true] {
        // 12 kv units: barely more than one long request (64 tokens = 16 pages would not fit two)
        let mut e = engine(state, 13, 3, true);
        let prompts: Vec<Vec<u32>> = (0..4).map(|i| prompt(i, 10 + i)).collect();
        let ids: Vec<ReqId> = prompts.iter().map(|p| e.submit(request(p, 20), 0).unwrap()).collect();
        let out = run(&mut e, &ids);
        for (p, got) in prompts.iter().zip(&out) {
            assert_eq!(got, &expected(p, 20, state), "state: {state}");
        }
        assert_no_leaks(&mut e);
    }
}

#[test]
fn a_step_that_only_preempts_is_progress() {
    // a long prompt still in chunked prefill while a short one decodes; each fits the 10 kv units
    // alone, not together: the decode step preempts the decoding request and runs nothing
    let mut e = engine_with(true, 10, 4, false, 12);
    let prompts = [prompt(1, 30), prompt(2, 3)];
    let ids = [e.submit(request(&prompts[0], 4), 0).unwrap(), e.submit(request(&prompts[1], 30), 0).unwrap()];
    let mut out: HashMap<ReqId, Vec<u32>> = HashMap::new();
    let (mut now, mut preempt_only) = (100, 0);
    while e.pending() > 0 {
        now += 1;
        let steps = e.device().steps;
        for o in e.step(now).unwrap() {
            out.entry(o.req).or_default().extend(o.token);
        }
        preempt_only += (e.device().steps == steps && e.stalled_steps() == 0) as u32;
        assert!(e.stalled_steps() < 2 && now < 1000, "stalled with {} requests pending", e.pending());
    }
    assert!(preempt_only > 0, "the scenario did not happen");
    assert_eq!(out[&ids[0]], expected(&prompts[0], 4, true));
    assert_eq!(out[&ids[1]], expected(&prompts[1], 30, true));
    assert_no_leaks(&mut e);
}

#[test]
fn an_idle_engine_is_not_stalled() {
    let mut e = engine(true, 40, 8, true);
    for now in 1..10 {
        assert!(e.step(now).unwrap().is_empty());
        assert_eq!(e.stalled_steps(), 0);
    }
    let p = prompt(3, 9);
    let id = e.submit(request(&p, 5), 10).unwrap();
    assert_eq!(run(&mut e, &[id]), vec![expected(&p, 5, true)]);
}

#[test]
fn a_request_larger_than_the_cache_stalls() {
    // 44 tokens need 11 pages; 8 units hold 7 besides the null one
    let mut e = engine_with(false, 8, 4, false, 16);
    e.submit(request(&prompt(1, 40), 4), 0).unwrap();
    for now in 1..10 {
        e.step(now).unwrap();
    }
    assert!(e.stalled_steps() >= 2);
}

#[test]
fn stop_tokens_and_cancel() {
    let mut e = engine(true, 40, 8, true);
    let p = prompt(3, 9);
    let want = expected(&p, 10, true);
    let stop = want[4];
    let a = e.submit(NewRequest { prompt: p.clone(), max_new_tokens: 10, stop_tokens: vec![stop], priority: 0 }, 0);
    let b = e.submit(request(&prompt(4, 9), 10), 0).unwrap();
    let a = a.unwrap();
    let mut got = Vec::new();
    let mut finish = None;
    for now in 1..5 {
        for o in e.step(now).unwrap() {
            if o.req == a {
                got.extend(o.token);
                finish = finish.or(o.finish);
            }
        }
    }
    let out = e.cancel(b, 5).unwrap();
    assert_eq!(out.finish, Some(Finish::Cancelled));
    run(&mut e, &[a]);
    let first_stop = want.iter().position(|&t| t == stop).unwrap();
    assert!(got.len() <= first_stop + 1);
    assert!(matches!(e.cancel(b, 6), Err(EngineError::NoRequest(_))));
    assert_no_leaks(&mut e);
}

#[test]
fn bad_requests_are_rejected() {
    let mut e = engine(false, 40, 8, true);
    assert!(matches!(e.submit(request(&[], 4), 0), Err(EngineError::Request(_))));
    assert!(matches!(e.submit(request(&prompt(1, 64), 4), 0), Err(EngineError::Request(_))));
    assert!(matches!(e.submit(request(&prompt(1, 4), 0), 0), Err(EngineError::Request(_))));
}

#[test]
fn prompts_longer_than_a_step_advance_in_chunks() {
    for state in [false, true] {
        // 8 tokens per step: every prompt here takes several steps, cut at stride points
        let mut e = engine_with(state, 60, 8, true, 8);
        let prompts: Vec<Vec<u32>> = (0..3).map(|i| prompt(20 + i, 30 + 3 * i)).collect();
        let ids: Vec<ReqId> = prompts.iter().map(|p| e.submit(request(p, 6), 0).unwrap()).collect();
        let out = run(&mut e, &ids);
        for (p, got) in prompts.iter().zip(&out) {
            assert_eq!(got, &expected(p, 6, state), "state: {state}");
        }
        assert_no_leaks(&mut e);
    }
}

#[test]
fn admissions_sharing_a_prefix_count_it_once() {
    let mut e = engine(false, 40, 8, true);
    let p = prompt(5, 13);
    let first = e.submit(request(&p, 1), 0).unwrap();
    run(&mut e, &[first]); // its 3 whole prompt pages stay cached, held only by the cache
    let (a, b) = (e.submit(request(&p, 4), 1).unwrap(), e.submit(request(&p, 4), 1).unwrap());
    let view = EngineView::new(&e.cfg, &e.kv, &e.layout, &e.requests);
    let rows = |ids: &[ReqId]| {
        ids.iter().map(|&req| Row { req, num_tokens: 1.try_into().unwrap(), checkpoint_at_end: false }).collect()
    };
    // each resumes at 12 and needs one new page; the 3 cached pages they pin count once
    assert_eq!(view.demand(&StepPlan { admit: vec![a], rows: rows(&[a]) }), vec![4]);
    assert_eq!(view.demand(&StepPlan { admit: vec![a, b], rows: rows(&[a, b]) }), vec![5]);
}
