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
use crate::engine::lower::{
    cache_input, HostInput, CU_SEQLENS_Q, SAMPLE_INDICES, SEED, SEQ_LENS, TEMPERATURE, TOKEN_IDS, TOP_LOGPROBS,
};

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
    caps: DeviceCapabilities,
    kv: Vec<u32>,
    state: Vec<u64>,
    buckets: Vec<i64>,
    /// Tokens computed, padding excluded.
    tokens: usize,
    steps: usize,
}

impl RefDevice {
    fn new(kv_units: usize, state_units: usize, buckets: Vec<i64>, caps: DeviceCapabilities) -> Self {
        Self { kv: vec![0; kv_units * BLOCK as usize], state: vec![0; state_units], buckets, caps, tokens: 0, steps: 0 }
    }
}

impl Device for RefDevice {
    fn capabilities(&self) -> DeviceCapabilities {
        self.caps
    }

    fn has_input(&self, name: &str) -> bool {
        if name == TOP_LOGPROBS {
            self.caps.max_top_logprobs.is_some()
        } else {
            !name.starts_with("oi.sample.") || self.caps.sampling
        }
    }

    fn block_table_width(&self, _group: &str) -> Option<u32> {
        Some(MAX_BLOCKS)
    }

    fn decode_bucket(&self, rows: u32) -> Option<Bindings> {
        let n = *self.buckets.iter().find(|&&b| b >= rows as i64)?;
        Some(Bindings { t: Some(n), b: Some(n), p: None })
    }

    fn run(&mut self, step: &Lowered) -> Result<StepResult, EngineError> {
        let inputs: HashMap<_, _> = step.inputs.iter().map(|(n, v)| (n.as_str(), v)).collect();
        let i32s = |name: &str| match inputs.get(name)? {
            HostInput::I32(values) => Some(values.as_slice()),
            _ => panic!("expected i32 input {name}"),
        };
        let sampler = self.caps.sampling.then(|| {
            let (HostInput::F32(temperatures), HostInput::I64(seeds)) = (inputs[TEMPERATURE], inputs[SEED]) else {
                panic!("incorrect sampler input types")
            };
            (temperatures, seeds)
        });
        let [tokens, cu, lens, sample] =
            [TOKEN_IDS, CU_SEQLENS_Q, SEQ_LENS, SAMPLE_INDICES].map(|name| i32s(name).unwrap());
        let table = i32s(&cache_input("kv", "block_table")).unwrap();
        let slots = i32s(&cache_input("kv", "write_slots")).unwrap();
        let state_in = i32s(&cache_input("state", "in_slots"));
        let state_out = i32s(&cache_input("state", "out_slots"));
        for (t, &slot) in slots.iter().enumerate() {
            if slot >= 0 {
                self.kv[slot as usize] = tokens[t] as u32;
            }
        }
        let rows = lens.len();
        // Non-sampling rows have no meaningful output id.
        let mut next = vec![-1; rows];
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
                // Stand in for stochastic sampling by echoing the row's seed as its token.
                if let Some((_, seeds)) = sampler.filter(|(temperatures, _)| temperatures[b] > 0.0) {
                    next[b] = seeds[b] as i32;
                }
            }
            // padding rows read only the null unit: their block table row is all zero
            if table[b * MAX_BLOCKS as usize..(b + 1) * MAX_BLOCKS as usize].iter().any(|&u| u != 0) {
                self.tokens += (cu[b + 1] - cu[b]) as usize;
            }
        }
        self.steps += 1;
        let counts = i32s(TOP_LOGPROBS).unwrap_or_default();
        let logprobs = counts.iter().any(|&k| k >= 0).then(|| next.iter().map(|&id| -(id as f32)).collect());
        let top = counts.iter().any(|&k| k > 0).then(|| {
            let width = self.caps.max_top_logprobs.unwrap() as usize;
            let mut ids = Vec::new();
            let mut values = Vec::new();
            for &id in &next {
                for rank in 0..width as i32 {
                    ids.push(if rank == 1 { -1 } else { id + rank });
                    values.push(-((id + rank) as f32));
                }
            }
            TopLogprobs { ids, values, width }
        });
        Ok(StepResult { next_ids: next, logprobs, top })
    }
}

/// A kv group (4-token pages) and, with `state`, a state group checkpointed every 8 tokens.
fn engine(state: bool, kv_units: u64, state_units: u64, cache: bool) -> Engine<RefDevice> {
    engine_with(state, kv_units, state_units, cache, 64, DeviceCapabilities::default())
}

/// Like [`engine`], with at most `max_tokens` tokens per step.
fn engine_with(
    state: bool,
    kv_units: u64,
    state_units: u64,
    cache: bool,
    max_tokens: u32,
    caps: DeviceCapabilities,
) -> Engine<RefDevice> {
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
        vocab_size: VOCAB as u32,
        limits: Limits { max_tokens, max_rows: 8 },
        max_seq_len: 64,
        decode_streak: 4,
        namespace: NamespaceKey([1; 32]),
    };
    let device = RefDevice::new(kv_units as usize, state_units as usize, vec![1, 2, 4, 8], caps);
    Engine::new(cfg, kv, device).unwrap()
}

fn request(prompt: &[u32], n: u32) -> NewRequest {
    NewRequest {
        prompt: prompt.to_vec(),
        max_new_tokens: n,
        stop_tokens: vec![],
        priority: 0,
        sampling: Sampling::default(),
    }
}

/// Step until every request finishes, keeping its outputs in order.
fn run_steps(
    e: &mut Engine<RefDevice>,
    mut step: impl FnMut(&mut Engine<RefDevice>, Tick) -> Result<Vec<Output>, EngineError>,
) -> HashMap<ReqId, Vec<Output>> {
    let mut out: HashMap<ReqId, Vec<Output>> = HashMap::new();
    let mut now = 100;
    while e.pending() > 0 {
        now += 1;
        for o in step(e, now).unwrap() {
            out.entry(o.req).or_default().push(o);
        }
        // a step that could not run is retried and then advances: requests never stall
        assert!(e.stalled_steps() < 2, "stalled with {} requests pending", e.pending());
        assert!(now < 10_000, "no progress");
    }
    out
}

/// Step until every request finished; the tokens of each, in submission order.
fn run(e: &mut Engine<RefDevice>, ids: &[ReqId]) -> Vec<Vec<u32>> {
    let out = run_steps(e, Engine::step);
    ids.iter().map(|id| out.get(id).into_iter().flatten().filter_map(|o| o.token).collect()).collect()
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
        let mut preempted = false;
        let out = run_steps(&mut e, |e, now| {
            let outputs = e.step(now)?;
            preempted |= e.requests.values().any(|req| req.status == ReqStatus::Preempted);
            Ok(outputs)
        });
        assert!(preempted, "state: {state}");
        for (p, id) in prompts.iter().zip(&ids) {
            let got = &out[id];
            assert_eq!(got.iter().filter_map(|o| o.token).collect::<Vec<_>>(), expected(p, 20, state));
            assert_eq!(got[0].cached_tokens, Some(0));
            assert!(got[1..].iter().all(|o| o.cached_tokens.is_none()));
        }
        assert_no_leaks(&mut e);
    }
}

#[test]
fn a_step_that_only_preempts_is_progress() {
    // a long prompt still in chunked prefill while a short one decodes; each fits the 10 kv units
    // alone, not together: the decode step preempts the decoding request and runs nothing
    let mut e = engine_with(true, 10, 4, false, 12, DeviceCapabilities::default());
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
    let mut e = engine_with(false, 8, 4, false, 16, DeviceCapabilities::default());
    e.submit(request(&prompt(1, 40), 4), 0).unwrap();
    for now in 1..10 {
        e.step(now).unwrap();
    }
    assert!(e.stalled_steps() >= 2);
}

#[test]
fn stop_hook_finishes_one_request_while_the_other_continues() {
    let prompts = [prompt(1, 13), prompt(2, 13)];
    for limit in [3, 10] {
        let mut e = engine(true, 40, 8, true);
        let a = e.submit(request(&prompts[0], limit), 0).unwrap();
        let b = e.submit(request(&prompts[1], 7), 1).unwrap();
        let mut seen: HashMap<ReqId, Vec<u32>> = HashMap::new();
        let mut stop = |id, token| {
            let tokens = seen.entry(id).or_default();
            tokens.push(token);
            id == a && tokens.len() == 3
        };
        let out = run_steps(&mut e, |e, now| e.step_with(now, &mut stop));
        for (id, p, n, finish) in [(a, &prompts[0], 3, Finish::Stop), (b, &prompts[1], 7, Finish::Length)] {
            let want = expected(p, n, true);
            assert_eq!(seen[&id], want);
            let got = &out[&id];
            assert_eq!(got.iter().filter_map(|o| o.token).collect::<Vec<_>>(), want);
            assert!(got[..n - 1].iter().all(|o| o.finish.is_none()));
            assert_eq!(got[n - 1].finish, Some(finish));
            assert_eq!(got.len(), n);
        }
        assert_no_leaks(&mut e);
    }
}

#[test]
fn stop_tokens_skip_the_hook() {
    let p = prompt(3, 9);
    let want = expected(&p, 10, true);
    let stop_token = want[4];
    let n = want.iter().position(|&t| t == stop_token).unwrap() + 1;
    let setup = || {
        let mut e = engine(true, 40, 8, true);
        let id = e.submit(NewRequest { stop_tokens: vec![stop_token], ..request(&p, 10) }, 0).unwrap();
        (e, id)
    };
    let (mut plain, id) = setup();
    let baseline = run_steps(&mut plain, Engine::step);
    assert_eq!(baseline[&id].len(), n);
    assert_eq!(baseline[&id][n - 1].token, Some(stop_token));
    assert_eq!(baseline[&id][n - 1].finish, Some(Finish::Stop));

    let (mut e, _) = setup();
    let mut seen = Vec::new();
    let out = run_steps(&mut e, |e, now| {
        e.step_with(now, &mut |req, token| {
            assert_eq!(req, id);
            seen.push(token);
            token == stop_token
        })
    });
    assert_eq!(seen, want[..n - 1]);
    assert_eq!(out, baseline);
    assert_no_leaks(&mut e);
}

#[test]
fn first_output_reports_the_acquired_prompt_prefix() {
    let p = prompt(3, 21);
    for state in [false, true] {
        let mut e = engine(state, 40, 8, true);
        let stride = e.kv.rules().checkpoint_stride().unwrap_or(BLOCK);
        let warm = (p.len() as u32 - 1) / stride * stride;
        for cached in [0, warm] {
            let id = e.submit(request(&p, 3), 0).unwrap();
            let out = run_steps(&mut e, Engine::step);
            assert_eq!(out[&id].iter().map(|o| o.cached_tokens).collect::<Vec<_>>(), [Some(cached), None, None]);
        }
        assert_no_leaks(&mut e);
    }
}

#[test]
fn cancel_reports_the_prefix_if_no_token_has_been_emitted() {
    let p = prompt(3, 13);
    let mut e = engine_with(false, 40, 0, true, BLOCK, DeviceCapabilities::default());
    let prime = e.submit(request(&p[..BLOCK as usize + 1], 1), 0).unwrap();
    run(&mut e, &[prime]); // one cached page
    let waiting = e.submit(request(&p, 2), 101).unwrap();
    assert_eq!(e.cancel(waiting, 102).unwrap().cached_tokens, Some(0));

    let admitted = e.submit(request(&p, 2), 103).unwrap();
    assert!(e.step(104).unwrap().is_empty()); // one chunk, still in prefill
    let finish = e.cancel(admitted, 105).unwrap();
    assert_eq!(
        finish,
        Output {
            req: admitted,
            token: None,
            finish: Some(Finish::Cancelled),
            cached_tokens: Some(BLOCK),
            logprobs: None
        }
    );
    assert_no_leaks(&mut e);
}

#[test]
fn rolled_back_admission_does_not_count_the_acquired_prefix() {
    // Four usable pages. Prime one page, then propose a row needing five pages in all.
    let mut e = engine(false, 5, 0, true);
    let p = prompt(3, 5 * BLOCK);
    let prime = e.submit(request(&p[..BLOCK as usize + 1], 1), 0).unwrap();
    run(&mut e, &[prime]);
    let id = e.submit(request(&p, 1), 101).unwrap();
    let row = Row { req: id, num_tokens: (4 * BLOCK).try_into().unwrap(), checkpoint_at_end: false };
    let decision = Decision { preempt: vec![], step: Some(StepPlan { admit: vec![id], rows: vec![row] }) };
    assert!(e.apply(decision, 102, &mut |_, _| false).unwrap().is_empty());
    assert_eq!(e.requests[&id].status, ReqStatus::Waiting);
    assert_eq!(e.cancel(id, 103).unwrap().cached_tokens, Some(0));
    assert_no_leaks(&mut e);
}

#[test]
fn preemption_during_prefill_preserves_first_admission_usage() {
    let mut e = engine_with(false, 40, 0, true, BLOCK, DeviceCapabilities::default());
    let id = e.submit(request(&prompt(3, BLOCK + 1), 1), 0).unwrap();
    assert!(e.step(1).unwrap().is_empty()); // cold admission, one full page computed
    let preempt = Decision { preempt: vec![id], step: None };
    e.apply(preempt, 2, &mut |_, _| false).unwrap();

    // Re-admit from the page just cached. The first output still reports a cold admission.
    let row = Row { req: id, num_tokens: 1.try_into().unwrap(), checkpoint_at_end: false };
    let resume = Decision { preempt: vec![], step: Some(StepPlan { admit: vec![id], rows: vec![row] }) };
    let out = e.apply(resume, 3, &mut |_, _| false).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].cached_tokens, Some(0));
    assert_no_leaks(&mut e);
}

#[test]
fn stop_tokens_and_cancel() {
    let mut e = engine(true, 40, 8, true);
    let p = prompt(3, 9);
    let want = expected(&p, 10, true);
    let stop = want[4];
    let a = e.submit(NewRequest { stop_tokens: vec![stop], ..request(&p, 10) }, 0);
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
    assert_eq!(out.cached_tokens, None);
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
fn invalid_sampling_parameters_do_not_consume_request_ids() {
    let caps = DeviceCapabilities { sampling: true, max_top_logprobs: Some(3) };
    let mut e = engine_with(false, 40, 0, false, 64, caps);
    for sampling in [
        Sampling { temperature: -0.01, ..Default::default() },
        Sampling { temperature: f32::INFINITY, ..Default::default() },
        Sampling { temperature: f32::NAN, ..Default::default() },
        Sampling { top_p: 0.0, ..Default::default() },
        Sampling { top_p: 1.01, ..Default::default() },
        Sampling { top_p: f32::NAN, ..Default::default() },
        Sampling { min_p: -0.01, ..Default::default() },
        Sampling { min_p: 1.01, ..Default::default() },
        Sampling { min_p: f32::NAN, ..Default::default() },
        Sampling { top_k: i32::MAX as u32 + 1, ..Default::default() },
        Sampling { top_logprobs: Some(4), ..Default::default() },
    ] {
        assert!(matches!(e.submit(NewRequest { sampling, ..request(&[1], 1) }, 0), Err(EngineError::Request(_))));
    }
    assert_eq!(e.pending(), 0);
    assert_eq!(e.submit(request(&[1], 1), 0).unwrap(), 0);
}

#[test]
fn sampling_and_logprob_capabilities_are_independent() {
    for supports_sampling in [false, true] {
        for width in [None, Some(0), Some(3)] {
            let caps = DeviceCapabilities { sampling: supports_sampling, max_top_logprobs: width };
            let mut e = engine_with(false, 40, 0, false, 64, caps);
            assert_eq!(e.capabilities(), caps);
            let greedy = Sampling { top_p: 0.5, min_p: 1.0, top_k: i32::MAX as u32, seed: 77, ..Default::default() };
            let id = e.submit(NewRequest { sampling: greedy, ..request(&[1], 1) }, 0).unwrap();
            for (sampling, supported) in [
                (Sampling { temperature: 0.1, ..Default::default() }, supports_sampling),
                (Sampling { top_logprobs: Some(0), ..Default::default() }, width.is_some()),
                (Sampling { top_logprobs: Some(3), ..Default::default() }, width == Some(3)),
            ] {
                let result = e.submit(NewRequest { sampling, ..request(&[1], 1) }, 0);
                if supported {
                    assert!(result.is_ok());
                } else {
                    assert!(matches!(result, Err(EngineError::Request(_))));
                }
            }
            let out = run_steps(&mut e, Engine::step);
            assert_eq!(out[&id][0].token, Some(oracle(&[1], false)));
            assert_eq!(out[&id][0].logprobs, None);
        }
    }
}

#[test]
fn each_request_receives_its_sample_and_requested_logprobs() {
    let caps = DeviceCapabilities { sampling: true, max_top_logprobs: Some(3) };
    let mut e = engine_with(false, 40, 0, false, 64, caps);
    let requests = [(None, 10), (Some(0), 20), (Some(1), 30), (Some(2), 40), (Some(3), 50)];
    let ids = requests.map(|(count, seed)| {
        let sampling = Sampling { temperature: 1.0, seed, top_logprobs: count, ..Default::default() };
        e.submit(NewRequest { sampling, ..request(&[1], 2) }, 0).unwrap()
    });
    let out = run_steps(&mut e, Engine::step);
    for (id, (count, seed)) in ids.into_iter().zip(requests) {
        let token = seed as u32;
        let want = count.map(|k| {
            let top = [(token, -(token as f32)), (token + 2, -((token + 2) as f32))];
            // The reference device leaves a hole (id -1) at rank 1.
            let kept = [0, 1, 1, 2][k as usize];
            TokenLogprobs { logprob: -(token as f32), top: top[..kept].to_vec() }
        });
        assert_eq!(out[&id].len(), 2);
        for o in &out[&id] {
            assert_eq!(o.token, Some(token));
            assert_eq!(o.logprobs, want);
        }
    }
    assert_no_leaks(&mut e);
}

#[test]
fn invalid_sampled_ids_finish_only_the_affected_rows_and_release_units() {
    for state in [false, true] {
        let mut e = engine_with(state, 40, 8, true, 64, DeviceCapabilities { sampling: true, max_top_logprobs: None });
        let p = prompt(8, 8);
        let bad_ids = [u64::MAX, VOCAB].map(|seed| {
            let sampling = Sampling { temperature: 1.0, seed, ..Default::default() };
            e.submit(NewRequest { sampling, ..request(&p, 2) }, 0).unwrap()
        });
        let good = e.submit(request(&[10], 2), 0).unwrap();
        let out = run_steps(&mut e, |e, now| {
            e.step_with(now, &mut |id, _| {
                assert_eq!(id, good, "invalid tokens must not reach the stop hook");
                false
            })
        });
        for bad in bad_ids {
            assert_eq!(out[&bad].len(), 1);
            assert_eq!(out[&bad][0].finish, Some(Finish::Error));
            assert_eq!(out[&bad][0].token, None);
            assert_eq!(out[&bad][0].logprobs, None);
        }
        assert_eq!(out[&good].iter().filter_map(|o| o.token).collect::<Vec<_>>(), expected(&[10], 2, state));
        assert_eq!(out[&good][1].finish, Some(Finish::Length));

        // The failed rows ended on a page boundary. Their step must not have published the pages.
        let retry = e.submit(request(&prompt(8, 9), 1), 1).unwrap();
        assert_eq!(run_steps(&mut e, Engine::step)[&retry][0].cached_tokens, Some(0));
        assert_no_leaks(&mut e);
    }
}

#[test]
fn prompts_longer_than_a_step_advance_in_chunks() {
    for state in [false, true] {
        // 8 tokens per step: every prompt here takes several steps, cut at stride points
        let mut e = engine_with(state, 60, 8, true, 8, DeviceCapabilities::default());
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
