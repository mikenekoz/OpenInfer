//! The engine against a reference device that executes the framework-defined inputs on the CPU:
//! it writes tokens where `write_slots` say, reads every past token back through `block_table`,
//! and carries a running hash of all tokens through `in_slots` / `out_slots`. After each token
//! it saves the hash into the unit in `ckpt_slots`, if requested. Its next token depends on the
//! whole sequence, so a wrong checkpoint or KV restore changes the output relative to [`oracle`].

use std::collections::HashMap;
use std::num::NonZeroU32;

use openinfer_api::cache::CacheSpec;
use openinfer_api::graph::Bindings;
use serde_json::json;

use super::*;
use crate::cache::index::{HashIndex, NoneIndex};
use crate::cache::manager::CheckpointPolicy;
use crate::cache::CachePools;
use crate::device::DeviceArena;
use crate::engine::lower::{
    cache_input, HostInput, CU_SEQLENS_Q, POSITIONS, SAMPLE_INDICES, SEED, SEQ_LENS, TEMPERATURE, TOKEN_IDS,
    TOP_LOGPROBS,
};
use crate::engine::plan::EntryPolicy;
use crate::engine::{HostTensor, PlacedRows};
use crate::exec::Base;
use crate::values::{PoolId, ValueId, ValueInfo, UNIT};

const VOCAB: u64 = 1000;
const BLOCK: u32 = 4;

#[derive(Clone, Copy)]
struct RefLayout {
    block_size: u32,
    checkpoint_align: u32,
    max_seq_len: u32,
}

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

struct RefState {
    name: String,
    units: Vec<u64>,
    writes: Vec<u32>,
}

struct RefDevice {
    policies: HashMap<usize, EntryPolicy>,
    seen: Vec<(usize, Vec<i32>, Vec<i32>)>,
    retained: HashMap<u32, i32>,
    caps: DeviceCapabilities,
    kv: Vec<u32>,
    states: Vec<RefState>,
    layout: RefLayout,
    fail_after_writes: bool,
    /// Tokens computed, padding excluded.
    tokens: usize,
    steps: usize,
    gpu: GpuDetail,
}

impl Device for RefDevice {
    fn entry_policy(&self, entry: usize) -> EntryPolicy {
        self.policies.get(&entry).copied().unwrap_or_default()
    }

    fn gpu_timing(&self) -> GpuDetail {
        self.gpu
    }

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
        Some(self.layout.max_seq_len / self.layout.block_size)
    }

    fn entry_bucket(&self, _entry: usize, tokens: u32, rows: u32) -> Option<Bindings> {
        if tokens != rows {
            return None;
        }
        let n = [1, 2, 4, 8].into_iter().find(|&b| b >= rows as i64)?;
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
        // a model with the inputs of [`own_inputs`] sees each token with their values added
        let own = |name: &str| match inputs.get(name) {
            Some(HostInput::Own(content)) => {
                let mut bytes = match &content.base {
                    Base::Byte(b) => vec![*b; 4 * tokens.len()],
                    Base::Bytes(bytes) => bytes.clone(),
                };
                for c in &content.copies {
                    // device memory of the CPU backend
                    let from = unsafe { std::slice::from_raw_parts(c.from as *const u8, c.bytes as usize) };
                    bytes[c.to as usize..][..from.len()].copy_from_slice(from);
                }
                bytes.chunks_exact(4).map(|v| i32::from_le_bytes(v.try_into().unwrap())).collect()
            }
            _ => vec![0; tokens.len()],
        };
        let (extra, bias, placed) = (own("extra"), own("bias"), own("placed"));
        let row_of = |t: usize| cu.iter().filter(|&&end| end as usize <= t).count() - 1;
        let tokens: Vec<i32> =
            tokens.iter().enumerate().map(|(t, &x)| x + extra[t] + placed[t] + bias[row_of(t)]).collect();
        let table = i32s(&cache_input("kv", "block_table")).unwrap();
        let slots = i32s(&cache_input("kv", "write_slots")).unwrap();
        let positions = i32s(POSITIONS).unwrap();
        let rewrite = self.entry_policy(step.entry).rewrite_kv;
        if step.entry != 0 {
            self.seen.push((step.entry, positions.to_vec(), sample.to_vec()));
            for transfer in &step.transfers {
                for i in 0..transfer.rows {
                    let slot = transfer.offset + i;
                    let t = (transfer.packed + i) as usize;
                    if transfer.save {
                        self.retained.insert(slot, tokens[t]);
                    } else {
                        assert_eq!(self.retained[&slot], tokens[t]);
                        assert_eq!(slots[t] >= 0, rewrite);
                    }
                }
            }
        }
        let block = self.layout.block_size as usize;
        let width = table.len() / lens.len();
        for (t, &slot) in slots.iter().enumerate() {
            if slot >= 0 {
                self.kv[slot as usize] = tokens[t] as u32 + u32::from(rewrite);
            }
        }
        let rows = lens.len();
        let mut hashes = vec![0; rows];
        for (g, state) in self.states.iter_mut().enumerate() {
            let state_in = i32s(&cache_input(&state.name, "in_slots")).unwrap();
            let state_out = i32s(&cache_input(&state.name, "out_slots")).unwrap();
            let checkpoints = i32s(&cache_input(&state.name, "ckpt_slots")).unwrap();
            for b in 0..rows {
                let mut s = if state_in[b] < 0 { 0 } else { state.units[state_in[b] as usize] };
                for t in cu[b] as usize..cu[b + 1] as usize {
                    if step.entry == 2 {
                        continue;
                    }
                    s = fold(s, tokens[t] as u32);
                    let slot = checkpoints[t];
                    if slot >= 0 {
                        assert!(slots[t] >= 0, "padding token wrote a checkpoint");
                        assert!(!state_out.contains(&slot) && !state_in.contains(&slot));
                        state.units[slot as usize] = s;
                        state.writes.push(positions[t] as u32 + 1);
                    }
                }
                if state_out[b] >= 0 {
                    state.units[state_out[b] as usize] = s;
                }
                if g == 0 {
                    hashes[b] = s;
                } else {
                    assert_eq!(hashes[b], s, "state groups restored different prefixes");
                }
            }
        }
        // Non-sampling rows have no meaningful output id.
        let mut next = vec![-1; rows];
        for b in 0..rows {
            if sample[b] >= 0 {
                let kv: u64 = (0..lens[b] as usize)
                    .map(|p| {
                        let unit = table[b * width + p / block] as usize;
                        self.kv[unit * block + p % block] as u64 * (p as u64 + 1)
                    })
                    .sum();
                next[b] = (kv.wrapping_add(hashes[b]) % VOCAB) as i32;
                // Stand in for stochastic sampling by echoing the row's seed as its token.
                if let Some((_, seeds)) = sampler.filter(|(temperatures, _)| temperatures[b] > 0.0) {
                    next[b] = seeds[b] as i32;
                }
            }
            // padding rows read only the null unit: their block table row is all zero
            if table[b * width..(b + 1) * width].iter().any(|&u| u != 0) {
                self.tokens += (cu[b + 1] - cu[b]) as usize;
            }
        }
        self.steps += 1;
        if self.fail_after_writes {
            return Err(EngineError::Device("injected failure after cache writes".into()));
        }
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
        if step.entry == 1 {
            assert!(sample.iter().all(|&i| i < 0));
            return Ok(StepResult::default());
        }
        Ok(StepResult { next_ids: next, logprobs, top })
    }
}

/// A kv group (4-token pages) and, with `state`, a state group with aligned checkpoints.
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
    let units = [kv_units, state_units];
    let layout = RefLayout { block_size: BLOCK, checkpoint_align: BLOCK, max_seq_len: 64 };
    test_engine(layout, if state { &units } else { &units[..1] }, cache, max_tokens, caps)
}

/// The page and checkpoint sizes used by the hybrid-model placement policy examples.
fn checkpoint_engine(state_units: u64, max_tokens: u32) -> Engine<RefDevice> {
    let layout = RefLayout { block_size: 16, checkpoint_align: 64, max_seq_len: 8192 };
    test_engine(layout, &[1024, state_units], true, max_tokens, DeviceCapabilities::default())
}

fn test_engine(
    layout: RefLayout,
    units: &[u64],
    cache: bool,
    max_tokens: u32,
    caps: DeviceCapabilities,
) -> Engine<RefDevice> {
    let block = layout.block_size;
    let mut groups = vec![json!({"name": "kv", "kind": "paged", "block_size": block, "entries": [
        {"name": "l", "parts": [{"name": "k", "shape": [block], "dtype": "i32"}]}]})];
    let mut states = Vec::new();
    for (i, &count) in units[1..].iter().enumerate() {
        let name = format!("state{i}");
        groups.push(json!({"name": name, "kind": "state", "checkpoint_align": layout.checkpoint_align, "entries": [
            {"name": "l", "parts": [{"name": "s", "shape": [2], "dtype": "i32"}]}]}));
        states.push(RefState { name, units: vec![0; count as usize], writes: vec![] });
    }
    let spec = json!({"version": 1, "base_block_size": block, "groups": groups});
    let spec = CacheSpec::from_json(&spec.to_string()).unwrap();
    let arena = DeviceArena::with_capacity(0, 1 << 20).unwrap();
    let pools = CachePools::carve(&arena, spec, units).unwrap();
    let index: Box<dyn openinfer_api::prefix::PrefixIndex> =
        if cache { Box::new(HashIndex::new()) } else { Box::new(NoneIndex) };
    let restore = StateRestore::FromCheckpoint { every: layout.checkpoint_align * 2 };
    let kv = KvManager::new(&pools, restore, index, CheckpointPolicy::default()).unwrap();
    let cfg = EngineConfig {
        vocab_size: VOCAB as u32,
        limits: Limits { max_tokens, max_rows: 8 },
        max_seq_len: layout.max_seq_len,
        namespace: NamespaceKey([1; 32]),
    };
    let device = RefDevice {
        policies: HashMap::new(),
        seen: vec![],
        retained: HashMap::new(),
        caps,
        layout,
        kv: vec![0; units[0] as usize * block as usize],
        states,
        tokens: 0,
        steps: 0,
        fail_after_writes: false,
        gpu: GpuDetail::None,
    };
    Engine::new(cfg, kv, SplitScheduler::new(4), device, Tracer::new()).unwrap()
}

fn request(prompt: &[u32], n: u32) -> NewRequest {
    NewRequest {
        prompt: prompt.to_vec(),
        max_new_tokens: n,
        stop_tokens: vec![],
        priority: 0,
        sampling: Sampling::default(),
        inputs: Default::default(),
        trace_id: None,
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
    // Start the long prefill and the short decode together. Each then competes for pages
    // under the normal scheduler, which must sometimes preempt without dispatching a row.
    let plan = StepPlan {
        entry: 0,
        admit: ids.to_vec(),
        rows: ids
            .iter()
            .zip([8, 3])
            .map(|(&req, n)| Row { req, num_tokens: NonZeroU32::new(n).unwrap(), checkpoints: vec![] })
            .collect(),
    };
    e.events.clear(); // This explicit decision handles both arrivals.
    let mut out: HashMap<ReqId, Vec<u32>> = HashMap::new();
    for o in e.apply(Decision { preempt: vec![], step: Some(plan) }, 1, &mut |_, _| false).unwrap() {
        out.entry(o.req).or_default().extend(o.token);
    }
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
    let row = Row { req: id, num_tokens: (4 * BLOCK).try_into().unwrap(), checkpoints: vec![] };
    let decision = Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![id], rows: vec![row] }) };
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
    let row = Row { req: id, num_tokens: 1.try_into().unwrap(), checkpoints: vec![] };
    let resume = Decision { preempt: vec![], step: Some(StepPlan { entry: 0, admit: vec![id], rows: vec![row] }) };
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
        // 8 tokens per step: every prompt here takes several steps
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
        ids.iter().map(|&req| Row { req, num_tokens: 1.try_into().unwrap(), checkpoints: vec![] }).collect()
    };
    // each resumes at 12 and needs one new page; the 3 cached pages they pin count once
    assert_eq!(view.demand(&StepPlan { entry: 0, admit: vec![a], rows: rows(&[a]) }), vec![4]);
    assert_eq!(view.demand(&StepPlan { entry: 0, admit: vec![a, b], rows: rows(&[a, b]) }), vec![5]);
}

/// Run one unchunked prompt to completion and check both the restored state and the KV pages.
fn prefill(e: &mut Engine<RefDevice>, p: &[u32], hints: &[u32], cached: u32, now: Tick) {
    let id = e.submit_with_checkpoint_hints(request(p, 1), hints.to_vec(), now).unwrap();
    let out = e.step(now).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].req, id);
    assert_eq!(out[0].cached_tokens, Some(cached));
    assert_eq!(out[0].token, Some(oracle(p, true)));
    assert_eq!(out[0].finish, Some(Finish::Length));
}

#[test]
fn system_hint_is_written_mid_chunk_and_serves_different_questions() {
    let mut e = checkpoint_engine(12, 2048);
    let system = prompt(7, 508);
    for i in 0..3 {
        let p = [&system[..], &prompt(i + 1, 36)].concat();
        if i == 0 {
            prefill(&mut e, &p, &[508], 0, 1);
            assert_eq!(e.device().steps, 1);
            assert_eq!(e.device().states[0].writes, [448]); // Tail at 512 is too close.
        } else {
            prefill(&mut e, &p, &[], 448, u64::from(i + 1));
        }
    }
    let longer = [&system[..], &prompt(4, 222)].concat();
    let before = e.device().states[0].writes.len();
    prefill(&mut e, &longer, &[], 448, 4);
    assert_eq!(&e.device().states[0].writes[before..], [704]);
    prefill(&mut e, &longer, &[], 704, 5);
    assert_no_leaks(&mut e);
}

#[test]
fn second_request_writes_the_unhinted_fork_for_the_third() {
    let mut e = checkpoint_engine(12, 2048);
    let prefix = prompt(1, 700);
    for (i, cached) in [0, 0, 640].into_iter().enumerate() {
        let p = [&prefix[..], &prompt(30 + i as u32, 90)].concat();
        prefill(&mut e, &p, &[], cached, i as Tick);
        if i == 1 {
            assert_eq!(e.device().states[0].writes, [768, 640]);
        }
    }
    assert_eq!(e.stats().checkpoint_tokens_lost, 640);
    assert_no_leaks(&mut e);
}

#[test]
fn first_prefill_chunk_publishes_a_restorable_hint() {
    let mut e = checkpoint_engine(12, 2048);
    let p = prompt(4, 5000);
    let long = e.submit_with_checkpoint_hints(request(&p, 3), vec![512, 3008], 0).unwrap();
    assert!(e.step(1).unwrap().is_empty());
    assert_eq!(e.device().tokens, 2048);
    assert_eq!(e.device().states[0].writes, [512]);
    let short_prompt = [&p[..512], &prompt(2, 20)].concat();
    let short = e.submit(request(&short_prompt, 1), 2).unwrap();
    let view = EngineView::new(&e.cfg, &e.kv, &e.layout, &e.requests);
    assert_eq!(view.resume(short).0, 512);

    let out = run_steps(&mut e, |e, now| {
        let out = e.step(now)?;
        if out.iter().any(|o| o.req == short) {
            assert!(e.requests.contains_key(&long));
        }
        Ok(out)
    });
    assert_eq!(out[&short][0].cached_tokens, Some(512));
    assert_eq!(out[&short][0].token, Some(oracle(&short_prompt, true)));
    assert_eq!(out[&long].iter().filter_map(|o| o.token).collect::<Vec<_>>(), expected(&p, 3, true));
    assert_eq!(e.device().states[0].writes, [512, 3008]);
    assert_no_leaks(&mut e);
}

#[test]
fn one_writer_for_shared_hint_in_the_same_step() {
    let mut e = checkpoint_engine(12, 4096);
    let system = prompt(3, 508);
    let prompts: Vec<_> = (0..4).map(|i| [&system[..], &prompt(i, 36)].concat()).collect();
    let ids: Vec<_> =
        prompts.iter().map(|p| e.submit_with_checkpoint_hints(request(p, 2), vec![508], 0).unwrap()).collect();
    let first = e.step(1).unwrap();
    assert_eq!(first.len(), 4);
    assert_eq!(e.stats().checkpoints_requested, 4);
    assert_eq!(e.stats().checkpoints_reserved, 1);
    assert_eq!(e.stats().checkpoints_dropped, 0);
    assert_eq!(e.device().states[0].writes, [448]);

    // After completion only the four live units and the one shared checkpoint are held.
    let store = e.kv.store(1);
    assert_eq!(store.free_count() + 4 + 1, store.capacity());
    for u in (0..store.capacity()).map(UnitId) {
        assert_eq!(store.leases(u).unwrap(), 0);
    }
    let second = run_steps(&mut e, Engine::step);
    for (i, id) in ids.into_iter().enumerate() {
        let got = [first.iter().find(|o| o.req == id).unwrap().token.unwrap(), second[&id][0].token.unwrap()];
        assert_eq!(got.as_slice(), expected(&prompts[i], 2, true));
    }
    assert_eq!(e.stats().checkpoints_reserved, 1);
    assert_no_leaks(&mut e);
}

#[test]
fn exhausted_state_pool_drops_checkpoints_and_all_rows_keep_running() {
    let mut e = checkpoint_engine(3, 2048);
    let prompts = [prompt(1, 544), prompt(2, 544), prompt(3, 544)];
    let ids = prompts.each_ref().map(|p| e.submit_with_checkpoint_hints(request(p, 5), vec![448], 0).unwrap());
    let out = run_steps(&mut e, |e, now| {
        let out = e.step(now)?;
        assert_eq!(e.stalled_steps(), 0);
        assert_eq!(out.len(), 3);
        Ok(out)
    });
    assert_eq!(e.stats().checkpoints_requested, 3);
    assert_eq!(e.stats().checkpoints_reserved, 0);
    assert_eq!(e.stats().checkpoints_dropped, 3);
    for (p, id) in prompts.iter().zip(ids) {
        assert_eq!(out[&id].iter().filter_map(|o| o.token).collect::<Vec<_>>(), expected(p, 5, true));
    }
    assert_no_leaks(&mut e);
}

#[test]
fn one_off_tails_cannot_displace_a_hint_or_a_tail_actually_used_to_restore() {
    let mut e = checkpoint_engine(6, 2048);
    let hinted = prompt(50, 544);
    let tail = prompt(51, 193);
    prefill(&mut e, &hinted, &[448], 0, 1);
    prefill(&mut e, &tail, &[], 0, 2);
    prefill(&mut e, &tail, &[], 192, 3);
    for i in 0..20 {
        prefill(&mut e, &prompt(i, 129), &[], 0, u64::from(i) + 4);
    }
    assert!(e.stats().checkpoints_evicted_probation > 0);
    assert_eq!(e.stats().checkpoints_evicted_protected, 0);
    prefill(&mut e, &hinted, &[], 448, 24);
    prefill(&mut e, &tail, &[], 192, 25);
    assert_no_leaks(&mut e);
}

#[test]
fn readmission_replans_hints_ahead_of_the_surviving_checkpoint() {
    let mut e = checkpoint_engine(12, 1024);
    let p = prompt(7, 2500);
    let id = e.submit_with_checkpoint_hints(request(&p, 1), vec![512, 1280], 0).unwrap();
    assert!(e.step(1).unwrap().is_empty());
    assert!(e.step(2).unwrap().is_empty());
    assert_eq!(e.device().states[0].writes, [512, 1280]);
    e.apply(Decision { preempt: vec![id], step: None }, 3, &mut |_, _| false).unwrap();
    // Reclaim KV from the tip, including the checkpoint at 1280, leaving the one at 512.
    let pages = (2048 - 512) / 16;
    assert_eq!(e.kv.evict(0, pages).unwrap(), pages);
    e.event(3, Event::Requeued(id));
    let view = EngineView::new(&e.cfg, &e.kv, &e.layout, &e.requests);
    assert_eq!(view.resume(id).0, 512);
    assert!(e.step(4).unwrap().is_empty());
    assert_eq!(e.device().states[0].writes, [512, 1280, 1280]);

    let out = run_steps(&mut e, Engine::step);
    assert_eq!(e.device().states[0].writes, [512, 1280, 1280]);
    assert_eq!(out[&id][0].cached_tokens, Some(0)); // The first admission was cold.
    assert_eq!(out[&id][0].token, Some(oracle(&p, true)));
    assert_no_leaks(&mut e);
}

#[test]
fn device_error_releases_unpublished_checkpoint_and_ends_its_lease() {
    let mut e = checkpoint_engine(8, 2048);
    let p = prompt(7, 544);
    let id = e.submit_with_checkpoint_hints(request(&p, 1), vec![448], 0).unwrap();
    e.device.fail_after_writes = true;
    assert!(matches!(e.step(1), Err(EngineError::Device(_))));
    assert_eq!(e.device().states[0].writes, [448]);
    assert_eq!(e.kv.stats().cached_units, 0);
    // Only the running request's private state can remain until cancellation.
    let state = e.kv.store(1);
    assert!(state.free_count() >= state.capacity() - 1);
    for u in (0..state.capacity()).map(UnitId) {
        assert_eq!(state.leases(u).unwrap(), 0);
    }
    e.cancel(id, 2).unwrap();
    assert_no_leaks(&mut e);
}

#[test]
fn asymmetric_state_pools_reserve_every_group_for_the_highest_priority_position() {
    let layout = RefLayout { block_size: 16, checkpoint_align: 64, max_seq_len: 8192 };
    for units in [[256, 4, 12], [256, 12, 4]] {
        let mut e = test_engine(layout, &units, true, 2048, DeviceCapabilities::default());
        let tail = prompt(1, 544);
        let hinted = prompt(2, 544);
        let a = e.submit(request(&tail, 1), 0).unwrap();
        let b = e.submit_with_checkpoint_hints(request(&hinted, 1), vec![448], 0).unwrap();
        let out = e.step(1).unwrap();
        assert_eq!(out.len(), 2);
        for (id, p) in [(a, &tail), (b, &hinted)] {
            assert_eq!(out.iter().find(|o| o.req == id).unwrap().token, Some(oracle(p, true)));
        }
        assert_eq!(e.device().states[0].writes, [448]);
        assert_eq!(e.device().states[1].writes, [448]);
        assert_eq!(e.stats().checkpoints_reserved, 1);
        assert_eq!(e.stats().checkpoints_dropped, 1);
        for g in [1, 2] {
            let state = e.kv.store(g);
            assert_eq!(state.free_count() + 1, state.capacity());
        }
        prefill(&mut e, &hinted, &[], 448, 2);
        assert_no_leaks(&mut e);
    }
}

#[test]
fn recomputed_pages_switch_to_the_cached_copies() {
    // B shares A's 700-token prefix but no checkpoint inside it: it recomputes the cached pages
    // in 256-token chunks. Those pages must become the cached copies, so evicting everything
    // evictable between B's chunks cannot punch a hole before B's fork checkpoint at 640.
    let mut e = checkpoint_engine(12, 256);
    let prefix = prompt(1, 700);
    let a = [&prefix[..], &prompt(30, 90)].concat();
    let ida = e.submit(request(&a, 1), 0).unwrap();
    assert_eq!(run_steps(&mut e, Engine::step)[&ida][0].token, Some(oracle(&a, true)));

    let b = [&prefix[..], &prompt(31, 90)].concat();
    let idb = e.submit(request(&b, 1), 10).unwrap();
    let free_before = e.kv.store(0).free_count();
    assert!(e.step(11).unwrap().is_empty()); // the first chunk: 256 recomputed tokens
                                             // no private duplicates of the 16 pages B recomputed
    assert_eq!(e.kv.store(0).free_count(), free_before);
    e.kv.evict(0, u32::MAX).unwrap();
    let out = run_steps(&mut e, Engine::step);
    assert_eq!(out[&idb][0].token, Some(oracle(&b, true)));
    assert!(e.device().states[0].writes.contains(&640));

    let c = [&prefix[..], &prompt(32, 90)].concat();
    prefill(&mut e, &c, &[], 640, 100);
    assert_no_leaks(&mut e);
}

// ---------------------------------------------------------------------------------------------
// tracing

fn trace_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("openinfer-engine-trace-{}-{name}.json", std::process::id()))
}

fn trace_spec(name: &str, window: crate::trace::Window) -> CaptureSpec {
    CaptureSpec { path: trace_path(name), window, gpu: GpuDetail::None, categories: None, max_bytes: 1 << 20 }
}

fn trace_events(path: &std::path::Path) -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(path).unwrap();
    std::fs::remove_file(path).unwrap();
    let mut file: serde_json::Value = serde_json::from_str(&text).unwrap();
    std::mem::take(file["traceEvents"].as_array_mut().unwrap())
}

fn named<'a>(events: &'a [serde_json::Value], name: &str) -> Vec<&'a serde_json::Value> {
    events.iter().filter(|e| e["name"] == name).collect()
}

/// The rounds' spans: `decode B=<b>`, `prefill`, `mixed` or `idle`.
fn rounds(events: &[serde_json::Value]) -> Vec<&serde_json::Value> {
    let round = |name: &str| name == "idle" || name.starts_with("entry ");
    events
        .iter()
        .filter(|e| e["ph"] == "X" && e["cat"] == "engine" && round(e["name"].as_str().unwrap_or("")))
        .collect()
}

/// A request's async track id.
fn request_id(event: &serde_json::Value) -> &serde_json::Value {
    &event["id2"]["local"]
}

#[test]
fn a_steps_capture_covers_exactly_its_device_steps() {
    use crate::trace::Window;
    let mut e = engine(false, 64, 0, false);
    // one request of 4 output tokens: a prefill and three decode steps
    let id = e.submit(request(&prompt(1, 6), 4), 0).unwrap();
    assert_eq!(e.step(1).unwrap().len(), 1);
    let spec = trace_spec("steps", Window::Steps { skip: 1, count: 2 });
    let capture = e.arm(&spec).unwrap();
    assert_eq!(e.trace_status().unwrap().state, CaptureState::Armed);
    assert!(matches!(e.arm(&spec), Err(EngineError::Trace(TraceError::Unavailable(_)))), "one capture at a time");
    let mut finish = None;
    for now in 2..10 {
        for o in e.step(now).unwrap() {
            finish = finish.or(o.finish);
        }
    }
    assert_eq!(finish, Some(Finish::Length));
    let status = e.trace_status().unwrap();
    assert_eq!((status.id, status.state), (capture, CaptureState::Closed));
    let result = status.result.unwrap().unwrap();
    assert_eq!((result.dropped, result.truncated), (0, 0));

    let events = trace_events(&spec.path);
    // step 2 is skipped; steps 3 and 4 are recorded, with every phase of their rounds
    for name in ["entry 0 loop", "sched.decide", "engine.admit", "engine.lower", "engine.commit"] {
        assert_eq!(named(&events, name).len(), 2, "{name}");
    }
    let recorded = rounds(&events);
    let at: Vec<_> = recorded.iter().map(|e| e["args"]["now"].as_u64().unwrap()).collect();
    assert_eq!(at, [3, 4]);
    assert_eq!((recorded[0]["args"]["t"].as_u64(), recorded[0]["args"]["b"].as_u64()), (Some(1), Some(1)));
    assert_eq!(named(&events, "kv.units kv").len(), 2);
    // nobody waited during the window: that series is left out (it reads as zero)
    let requests = named(&events, "requests");
    assert_eq!(requests[0]["args"], json!({"running": 1}));
    // the request began before the window and ended in its last step
    let lifetime: Vec<_> = named(&events, "request").iter().map(|e| e["ph"].as_str().unwrap()).collect();
    assert_eq!(lifetime, ["e"]);
    assert_eq!(events.iter().filter(|e| e["ph"] == "X").count(), 10);
    assert_eq!(id, 0);
}

#[test]
fn request_lifetimes_and_milestones() {
    use crate::trace::Window;
    let mut e = engine(false, 64, 0, false);
    let spec = trace_spec("requests", Window::Steps { skip: 0, count: 100 });
    e.arm(&spec).unwrap();
    let a = e.submit(request(&prompt(1, 6), 2), 0).unwrap();
    let b = e.submit(NewRequest { trace_id: Some(77), ..request(&prompt(2, 6), 5) }, 0).unwrap();
    e.step(1).unwrap();
    e.cancel(b, 2).unwrap();
    run_steps(&mut e, Engine::step);
    drop(e); // dropping the engine closes the capture
    let summary = crate::trace::summary::summarize(&spec.path).unwrap();
    let events = trace_events(&spec.path);
    // a request's events, after the marker that names its track
    let on = |id: &str| -> Vec<(String, String)> {
        let events: Vec<_> = events.iter().filter(|e| request_id(e) == id).collect();
        let marker = events.first().unwrap();
        assert_eq!((&marker["ph"], marker["name"].as_str().unwrap().starts_with("request #")), (&json!("n"), true));
        events[1..]
            .iter()
            .map(|e| (e["ph"].as_str().unwrap().to_owned(), e["name"].as_str().unwrap().to_owned()))
            .collect()
    };
    let pairs = |v: &[(&str, &str)]| v.iter().map(|&(p, n)| (p.to_owned(), n.to_owned())).collect::<Vec<_>>();
    assert_eq!(
        on(&format!("0x{a:x}")),
        pairs(&[("b", "request"), ("n", "request.admitted"), ("n", "request.first_token"), ("e", "request")])
    );
    // a request's trace id is the caller's when given
    assert_eq!(
        on("0x4d"),
        pairs(&[("b", "request"), ("n", "request.admitted"), ("n", "request.first_token"), ("e", "request")])
    );
    let ends = named(&events, "request");
    let end_of = |id: &str| ends.iter().find(|e| request_id(e) == id && e["ph"] == "e").unwrap()["args"].clone();
    assert_eq!(end_of("0x0"), json!({"tokens": 2, "finish": "length"}));
    assert_eq!(end_of("0x4d"), json!({"tokens": 1, "finish": "cancelled"}));
    assert_eq!(named(&events, "request.first_token")[0]["cat"], "request");

    // the summary reads every event the engine writes, and counts what it ran
    assert_eq!(summary.quality.unknown_events, 0);
    assert_eq!(summary.quality.orphan_spans, 0);
    let device_rounds = summary.rounds.operations.values().map(|r| r.count).sum::<u64>();
    assert_eq!(device_rounds, rounds(&events).iter().filter(|e| e["name"] != "idle").count() as u64);
    assert_eq!(summary.rounds.all.count, rounds(&events).len() as u64);
    assert!(summary.gpu.is_none() && summary.detail.is_none() && summary.server.is_none());
    let requests = summary.requests.unwrap();
    assert_eq!(requests.complete, 2);
    assert_eq!(requests.finish, [("cancelled".to_owned(), 1), ("length".to_owned(), 1)].into());
    // the cancelled request counts for its finish reason, not for latency or output tokens
    assert_eq!((requests.latency_ns.count, requests.output_tokens.count), (1, 1));
    assert_eq!(requests.output_tokens.max, 2);
    assert_eq!(requests.ttft_ns.count, 2);
}

/// Wait (up to 5 s) until the capture's writer thread has moved it to `state`.
fn wait_for_capture<D: Device>(e: &Engine<D>, state: CaptureState) {
    let give_up = Instant::now() + std::time::Duration::from_secs(5);
    while e.trace_status().unwrap().state != state {
        assert!(Instant::now() < give_up, "capture still {:?}", e.trace_status().unwrap().state);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn a_seconds_capture_opens_and_closes_by_itself() {
    use crate::trace::Window;
    use std::time::Duration;
    let ms = Duration::from_millis;
    let mut e = engine(false, 64, 0, false);
    let spec = trace_spec("seconds", Window::Seconds { delay: ms(100), duration: ms(200) });
    e.arm(&spec).unwrap();
    e.submit(request(&prompt(1, 6), 3), 0).unwrap();
    e.step(1).unwrap(); // before the window
    wait_for_capture(&e, CaptureState::Open);
    e.step(2).unwrap();
    wait_for_capture(&e, CaptureState::Closed); // nobody steps: the window closes on time anyway
    e.step(3).unwrap();
    let events = trace_events(&spec.path);
    let at: Vec<_> = rounds(&events).iter().map(|e| e["args"]["now"].as_u64().unwrap()).collect();
    assert_eq!(at, [2]);
}
#[test]
fn captures_are_checked_against_the_engine() {
    use crate::trace::Window;
    let mut e = engine(false, 64, 0, false);
    let mut spec = trace_spec("checks", Window::Steps { skip: 0, count: 1 });
    spec.gpu = GpuDetail::Step;
    let err = e.arm(&spec).unwrap_err().to_string();
    assert!(err.contains("not prepared at startup"), "{err}");
    spec.gpu = GpuDetail::None;
    let first = e.arm(&spec).unwrap();
    assert!(e.disarm(first + 1).is_err());
    e.disarm(first).unwrap();
    e.disarm(first).unwrap(); // closed already: nothing to do
    let second = e.arm(&spec).unwrap();
    assert_eq!(second, first + 1);
    e.disarm(second).unwrap();
    // layer and op detail: only the one prepared; an op engine does not answer layer captures
    for (prepared, ok) in [
        (GpuDetail::Step, [true, true, false, false]),
        (GpuDetail::Layer, [true, true, true, false]),
        (GpuDetail::Op, [true, true, false, true]),
    ] {
        e.device.gpu = prepared;
        for (gpu, ok) in [GpuDetail::None, GpuDetail::Step, GpuDetail::Layer, GpuDetail::Op].into_iter().zip(ok) {
            spec.gpu = gpu;
            match e.arm(&spec) {
                Ok(id) => {
                    assert!(ok, "{gpu:?} on {prepared:?}");
                    e.disarm(id).unwrap();
                }
                Err(err) => assert!(!ok && err.to_string().contains("not prepared"), "{gpu:?} on {prepared:?}: {err}"),
            }
        }
    }
    std::fs::remove_file(&spec.path).unwrap();
    spec.path = std::env::temp_dir().join("openinfer-no-such-dir").join("t.json");
    assert!(matches!(e.arm(&spec), Err(EngineError::Trace(TraceError::Io { .. }))));
}

#[test]
fn seconds_windows_need_no_engine_activity() {
    use crate::trace::Window;
    use std::time::Duration;
    let ms = Duration::from_millis;
    // the window opens while the engine idles: the next request and round are recorded
    let mut e = engine(false, 64, 0, false);
    let spec = trace_spec("idle-open", Window::Seconds { delay: ms(1), duration: Duration::from_secs(3600) });
    let capture = e.arm(&spec).unwrap();
    wait_for_capture(&e, CaptureState::Open);
    let id = e.submit(request(&prompt(1, 6), 1), 0).unwrap();
    e.step(1).unwrap();
    e.disarm(capture).unwrap();
    let events = trace_events(&spec.path);
    let begins = events.iter().filter(|e| e["name"] == "request" && e["ph"] == "b").count();
    assert_eq!((begins, rounds(&events).len()), (1, 1));
    assert_eq!(request_id(named(&events, "request")[0]), &json!(format!("0x{id:x}")));

    // the window closes while the engine idles: the file is complete without another call, and
    // the next request, cancellation and round are not recorded
    let mut e = engine(false, 64, 0, false);
    let spec = trace_spec("idle-close", Window::Seconds { delay: Duration::ZERO, duration: ms(1) });
    e.arm(&spec).unwrap();
    wait_for_capture(&e, CaptureState::Closed);
    let status = e.trace_status().unwrap().result.unwrap().unwrap();
    assert_eq!(status.bytes, std::fs::metadata(&spec.path).unwrap().len());
    let a = e.submit(request(&prompt(1, 6), 1), 0).unwrap();
    e.cancel(a, 1).unwrap();
    e.submit(request(&prompt(2, 6), 1), 2).unwrap();
    e.step(3).unwrap();
    let events = trace_events(&spec.path);
    assert!(events.iter().all(|e| e["ph"] == "M" || e["name"] == "trace.status"), "{events:?}");
}

#[test]
fn first_tokens_are_marked_before_the_commit_work() {
    use crate::trace::Window;
    // two requests sampled in one step: both first tokens precede the stop hook of the first row
    let mut e = engine(false, 64, 0, false);
    let spec = trace_spec("first-token", Window::Steps { skip: 0, count: 1 });
    e.arm(&spec).unwrap();
    e.submit(request(&prompt(1, 6), 3), 0).unwrap();
    e.submit(request(&prompt(2, 6), 3), 0).unwrap();
    let tracer = e.tracer().clone();
    let mut hooked = false;
    let out = e.step_with(1, &mut |_, _| {
        if !std::mem::replace(&mut hooked, true) {
            trace_instant!(tracer, trace::ENGINE, "test.first_hook");
        }
        false
    });
    assert_eq!(out.unwrap().len(), 2);
    let events = trace_events(&spec.path);
    let firsts: Vec<_> = named(&events, "request.first_token").iter().map(|e| e["ts"].as_f64().unwrap()).collect();
    assert_eq!(firsts.len(), 2);
    let hook = named(&events, "test.first_hook")[0]["ts"].as_f64().unwrap();
    assert!(firsts.iter().all(|&t| t <= hook), "first tokens {firsts:?}, first hook call {hook}");
}

/// `extra [T]` (generated tokens repeat its last value), `bias [B]` and `placed [T]`, all added to
/// the tokens.
fn own_inputs(e: &mut Engine<RefDevice>) {
    let input = |id: u32, name: &str, dim: &str| json!({"kind": "input", "id": id, "name": name, "shape": [dim], "dtype": "i32", "default": 0});
    let mut tensors = [input(0, "extra", "T"), input(1, "bias", "B"), input(2, "placed", "T")];
    tensors[0]["after"] = json!("last");
    let graph = json!({"version": 2, "ops": [], "nodes": [], "outputs": {"y": 0}, "tensors": tensors});
    let graph = openinfer_api::graph::Graph::from_json(&graph.to_string()).unwrap();
    e.layout.inputs = ModelInput::of_graph(&graph);
}

fn i32_tensor(shape: &[i64], values: &[i32]) -> HostTensor {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    HostTensor { shape: shape.to_vec(), dtype: openinfer_api::dtype::DType::I32, bytes }
}

fn request_with(prompt: &[u32], n: u32, extra: &[i32], bias: i32) -> NewRequest {
    let inputs = [("extra", i32_tensor(&[extra.len() as i64], extra)), ("bias", i32_tensor(&[], &[bias]))];
    NewRequest { inputs: inputs.map(|(name, t)| (name.to_owned(), t.into())).into(), ..request(prompt, n) }
}

/// [`expected`] of a model with [`own_inputs`].
fn expected_with(prompt: &[u32], n: usize, state: bool, extra: &[i32], bias: i32) -> Vec<u32> {
    let last = *extra.last().unwrap();
    let seen = |i: usize, t: u32| (t as i32 + extra.get(i).copied().unwrap_or(last) + bias) as u32;
    let mut seq: Vec<u32> = prompt.iter().enumerate().map(|(i, &t)| seen(i, t)).collect();
    let mut out = Vec::new();
    for _ in 0..n {
        let token = oracle(&seq, state);
        out.push(token);
        seq.push(seen(seq.len(), token));
    }
    out
}

#[test]
fn own_inputs_follow_their_tokens_through_chunks_batches_and_preemption() {
    for state in [false, true] {
        // prompts take several steps, and the units are too few for all requests (as in
        // `memory_pressure_preempts_and_still_matches`)
        let mut e = engine_with(state, 13, 3, true, 6, DeviceCapabilities::default());
        own_inputs(&mut e);
        let cases: Vec<(Vec<u32>, Vec<i32>, i32)> = (0..4)
            .map(|i| (prompt(i, 10 + i), (0..10 + i as i32).map(|t| 100 * t + i as i32).collect(), 1000 * i as i32))
            .collect();
        let ids: Vec<ReqId> =
            cases.iter().map(|(p, extra, bias)| e.submit(request_with(p, 20, extra, *bias), 0).unwrap()).collect();
        let mut preempted = false;
        let out = run_steps(&mut e, |e, now| {
            let outputs = e.step(now)?;
            preempted |= e.requests.values().any(|req| req.status == ReqStatus::Preempted);
            Ok(outputs)
        });
        assert!(preempted, "state: {state}");
        for ((p, extra, bias), id) in cases.iter().zip(&ids) {
            let got: Vec<u32> = out[id].iter().filter_map(|o| o.token).collect();
            assert_eq!(got, expected_with(p, 20, state, extra, *bias), "state: {state}");
        }
        assert_no_leaks(&mut e);
    }
}

#[test]
fn prefixes_are_shared_by_equal_values_only() {
    for state in [false, true] {
        let mut e = engine(state, 200, 30, true);
        own_inputs(&mut e);
        let p = prompt(1, 25);
        let mut ask = |p: &[u32], extra: &[i32], bias: i32| {
            let id = e.submit(request_with(p, 9, extra, bias), 0).unwrap();
            let out = run_steps(&mut e, Engine::step).remove(&id).unwrap();
            let tokens: Vec<u32> = out.iter().filter_map(|o| o.token).collect();
            assert_eq!(tokens, expected_with(p, 9, state, extra, bias), "state: {state}");
            (out[0].cached_tokens.unwrap(), tokens)
        };
        let mut extra = vec![0; 25];
        extra[8..].fill(5);
        let (cached, reply) = ask(&p, &extra, 0);
        assert_eq!(cached, 0);
        assert_eq!(ask(&p, &extra, 0).0, 24);
        // the same tokens: other values from token 8, or 12, or for the whole request
        let mut later = extra.clone();
        later[12..].fill(6);
        let limit = |shared: u32| if state { 0..=shared } else { shared..=shared };
        assert!(limit(8).contains(&ask(&p, &[0; 25], 0).0));
        assert!(limit(12).contains(&ask(&p, &later, 0).0));
        assert_eq!(ask(&p, &extra, 7).0, 0);
        // the next turn spells out what the generated tokens repeated, and finds them
        if !state {
            let turn: Vec<u32> = [&p[..], &reply, &[3, 4]].concat();
            extra.resize(turn.len(), 5);
            assert_eq!(ask(&turn, &extra, 0).0, 32);
        }
        // leaving an input out is giving its default (the state's checkpoints are sparser than pages)
        let explicit = ask(&p, &[0; 25], 0).0;
        assert!(if state { explicit > 0 } else { explicit == 24 }, "state: {state}, {explicit}");
        let id = e.submit(request(&p, 1), 0).unwrap();
        assert_eq!(run_steps(&mut e, Engine::step)[&id][0].cached_tokens, Some(explicit), "state: {state}");
        assert_no_leaks(&mut e);
    }
}

#[test]
fn values_that_do_not_fit_are_a_request_error() {
    let mut e = engine(false, 40, 0, true);
    own_inputs(&mut e);
    let err = e.submit(request_with(&prompt(1, 5), 1, &[0; 4], 0), 0).unwrap_err();
    assert!(matches!(&err, EngineError::Request(m) if m.contains("\"extra\" is i32 [5]")), "{err}");
    assert_eq!(e.pending(), 0);
}

/// Room for `units` values.
fn value_pool(e: &mut Engine<RefDevice>, units: u64) -> PoolId {
    let arena = DeviceArena::with_capacity(0, units * UNIT).unwrap();
    let region = arena.carve(units * UNIT, openinfer_api::memory::MemTag::Encoder).unwrap();
    e.values.borrow_mut().add_pool(region)
}

/// A value of i32 rows named by `digest`, held once and not filled yet.
fn open_value(e: &Engine<RefDevice>, pool: PoolId, digest: u8, rows: usize) -> ValueId {
    let (shape, bytes) = (vec![rows as i64], 4 * rows as u64);
    let info = ValueInfo { digest: [digest; 32], shape, dtype: openinfer_api::dtype::DType::I32, bytes };
    let (id, new) = e.values.borrow_mut().open(pool, info);
    assert!(new);
    id
}

fn fill_value(e: &Engine<RefDevice>, id: ValueId, rows: &[i32]) {
    let mut values = e.values.borrow_mut();
    assert!(values.allocate(&[id]));
    let [(ptr, len)] = values.segments(id, 0..4 * rows.len() as u64).unwrap()[..] else { panic!("one unit") };
    unsafe { std::slice::from_raw_parts_mut(ptr as *mut i32, len as usize / 4) }.copy_from_slice(rows);
    values.fill(id);
}

/// Rows `0..len` of `value` at tokens `token..`.
fn request_placing(prompt: &[u32], n: u32, value: ValueId, token: u32, len: u32) -> NewRequest {
    let rows = InputValue::Rows(vec![PlacedRows { value, token, row: 0, len }]);
    NewRequest { inputs: [("placed".to_owned(), rows)].into(), ..request(prompt, n) }
}

/// [`expected_with`] rows at `token..`, which must leave the prompt's last token alone.
fn expected_placing(prompt: &[u32], n: usize, state: bool, rows: &[i32], token: usize) -> Vec<u32> {
    let mut extra = vec![0; prompt.len()];
    extra[token..token + rows.len()].copy_from_slice(rows);
    assert_eq!(extra.last(), Some(&0));
    expected_with(prompt, n, state, &extra, 0)
}

#[test]
fn requests_wait_for_their_values_and_hold_nobody_up() {
    let mut e = engine(true, 40, 8, true);
    own_inputs(&mut e);
    let pool = value_pool(&mut e, 2);
    let (p, rows) = (prompt(1, 13), [100, 200, 300, 400, 500]);
    let value = open_value(&e, pool, 1, rows.len());
    let waiting = e.submit(request_placing(&p, 6, value, 3, 5), 0).unwrap();
    let dropped = e.submit(request_placing(&p, 6, value, 3, 5), 0).unwrap();
    // the caller lets go of it: the requests still hold it
    e.values.borrow_mut().release(value).unwrap();
    let plain = e.submit(request(&p, 6), 0).unwrap();

    let mut out = Vec::new();
    for now in 1..20 {
        out.extend(e.step(now).unwrap());
        assert_eq!(e.stalled_steps(), 0);
    }
    assert!(out.iter().all(|o| o.req == plain) && out.last().unwrap().finish == Some(Finish::Length));
    assert_eq!(out.iter().filter_map(|o| o.token).collect::<Vec<_>>(), expected(&p, 6, true));
    assert_eq!(e.pending(), 2);
    assert_eq!(e.cancel(dropped, 20).unwrap().finish, Some(Finish::Cancelled));

    fill_value(&e, value, &rows);
    assert_eq!(run(&mut e, &[waiting]), [expected_placing(&p, 6, true, &rows, 3)]);
    assert!(!e.values.borrow().is_held(value));
    assert_no_leaks(&mut e);
}

#[test]
fn placed_rows_survive_chunks_and_preemption_and_tell_prefixes_apart() {
    for state in [false, true] {
        // as in `own_inputs_follow_their_tokens_through_chunks_batches_and_preemption`
        let mut e = engine_with(state, 13, 3, true, 6, DeviceCapabilities::default());
        own_inputs(&mut e);
        let pool = value_pool(&mut e, 4);
        // equal tokens, other values: a prefix taken from another request would show
        let p = prompt(5, 12);
        let rows: Vec<Vec<i32>> = (0..4).map(|i| (0..8).map(|r| 1000 * i + 10 * r + 7).collect()).collect();
        let values: Vec<ValueId> = (0..4).map(|i| open_value(&e, pool, i as u8, 8)).collect();
        let ids: Vec<ReqId> = values.iter().map(|&v| e.submit(request_placing(&p, 20, v, 2, 8), 0).unwrap()).collect();
        for (&v, rows) in values.iter().zip(&rows) {
            fill_value(&e, v, rows);
            e.values.borrow_mut().release(v).unwrap();
        }
        let mut preempted = false;
        let out = run_steps(&mut e, |e, now| {
            preempted |= e.requests.values().any(|req| req.status == ReqStatus::Preempted);
            e.step(now)
        });
        assert!(preempted, "state: {state}");
        for (id, rows) in ids.iter().zip(&rows) {
            let got: Vec<u32> = out[id].iter().filter_map(|o| o.token).collect();
            assert_eq!(got, expected_placing(&p, 20, state, rows, 2), "state: {state}");
        }
        assert!(values.iter().all(|&v| !e.values.borrow().is_held(v)));

        // the value is still there, and so is the prefix it makes
        let again = e.submit(request_placing(&p, 1, values[3], 2, 8), 0).unwrap();
        let cached = run_steps(&mut e, Engine::step)[&again][0].cached_tokens.unwrap();
        assert!(state || cached > 0, "nothing reused");
        assert_no_leaks(&mut e);
    }
}

fn three_entries(len: u32, tail: u32) -> Vec<Operation> {
    vec![
        Operation { entry: 1, op: Op::Scan, start: 0, end: len, source: None },
        Operation { entry: 2, op: Op::Call, start: len.saturating_sub(tail), end: len, source: Some(0) },
        Operation { entry: 3, op: Op::Loop, start: 0, end: 0, source: Some(1) },
    ]
}

#[test]
fn planned_steps_keep_the_tail_and_replay_silently() {
    for interrupt in [0, 1, 3, 6] {
        let mut e = engine_with(false, 64, 0, true, 4, DeviceCapabilities::default());
        let p = prompt(7, 9);
        let id = e.submit_plan(request(&p, 6), vec![], 0, Some(three_entries(9, 4))).unwrap();
        let mut steps = 0;
        let out = run_steps(&mut e, |e, now| {
            let out = e.step(now)?;
            steps += 1;
            if steps == interrupt {
                e.apply(Decision { preempt: vec![id], step: None }, now, &mut |_, _| false)?;
                e.event(now, Event::Requeued(id));
            }
            Ok(out)
        });
        let tokens: Vec<_> = out[&id].iter().map(|o| o.token.unwrap()).collect();
        assert_eq!(tokens, expected(&p, 6, false));
        assert_eq!(e.retained_free.len(), 4);
        if interrupt == 0 {
            let calls = &e.device().seen;
            assert_eq!(calls[2], (1, vec![8], vec![-1]));
            assert_eq!(calls[3], (2, vec![5, 6, 7, 8], vec![3]));
            assert_eq!(calls[4], (3, vec![9], vec![0]));
        }
        assert_no_leaks(&mut e);
    }
}

#[test]
fn equal_shape_entries_and_first_token_stop() {
    let mut e = engine(false, 40, 0, true);
    let p = prompt(5, 1);
    let mut req = request(&p, 8);
    req.stop_tokens = expected(&p, 1, false);
    let id = e.submit_plan(req, vec![], 0, Some(three_entries(1, 128))).unwrap();
    assert_eq!(run(&mut e, &[id]), vec![expected(&p, 1, false)]);
    assert_eq!(e.device().seen, vec![(1, vec![0], vec![-1]), (2, vec![0], vec![0])]);
    assert_no_leaks(&mut e);
}

#[test]
fn tail_limits_actual_cache_admission_and_cancellation_releases_slots() {
    let mut e = engine_with(false, 64, 0, true, 4, DeviceCapabilities::default());
    let p = prompt(11, 12);
    let ops = three_entries(12, 4);
    let first = e.submit_plan(request(&p, 1), vec![], 0, Some(ops.clone())).unwrap();
    run(&mut e, &[first]);
    let second = e.submit_plan(request(&p, 1), vec![], 1, Some(ops.clone())).unwrap();
    assert!(e.step(2).unwrap().is_empty());
    assert_eq!(e.requests[&second].cached_tokens, Some(8));
    assert!(e.retained_free.is_empty());
    e.cancel(second, 3).unwrap();
    assert_eq!(e.retained_free.len(), 4);
    let mut bad = ops;
    bad[1].start = 0;
    assert!(e.submit_plan(request(&p, 1), vec![], 4, Some(bad)).is_err());
    assert_no_leaks(&mut e);
}

#[test]
fn retained_tail_limits_checkpoint_resume() {
    let layout = RefLayout { block_size: 16, checkpoint_align: 32, max_seq_len: 8192 };
    let mut e = test_engine(layout, &[1024, 16], true, 256, DeviceCapabilities::default());
    let p = prompt(11, 1000);
    let warm = e.submit_plan(request(&p[..990], 1), vec![832], 0, Some(three_entries(990, 128))).unwrap();
    assert_eq!(run(&mut e, &[warm]), vec![expected(&p[..990], 1, true)]);
    e.device_mut().retained.clear();
    let id = e.submit_plan(request(&p, 2), vec![], 10, Some(three_entries(1000, 128))).unwrap();
    assert!(e.step(11).unwrap().is_empty());
    assert_eq!(e.requests[&id].cached_tokens, Some(832));
    assert_eq!(e.device().retained.len(), 128);
    assert_eq!(run(&mut e, &[id]), vec![expected(&p, 2, true)]);
    assert_no_leaks(&mut e);
}

#[test]
fn retention_scales_with_the_consumed_tail() {
    let e = engine(false, 40, 0, true);
    let plan = Program::new(e.device(), &e.layout, Some(three_entries(100_000, 128)), 100_000, 2048).unwrap();
    assert_eq!(plan.retained * 4096 * 2, 1 << 20);
    assert_eq!(plan.resume_limit, 99_872);
}

#[test]
fn scan_samples_once_regardless_of_chunk_size() {
    let p = prompt(31, 8192);
    for size in [8192, 1024, 8191] {
        let mut e = test_engine(
            RefLayout { block_size: BLOCK, checkpoint_align: BLOCK, max_seq_len: 8196 },
            &[2200],
            false,
            size,
            DeviceCapabilities::default(),
        );
        let ops = vec![
            Operation { entry: 4, op: Op::Scan, start: 0, end: 8192, source: None },
            Operation { entry: 3, op: Op::Loop, start: 0, end: 0, source: Some(0) },
        ];
        let id = e.submit_plan(request(&p, 1), vec![], 0, Some(ops)).unwrap();
        assert_eq!(run(&mut e, &[id]), vec![expected(&p, 1, false)]);
        let steps = &e.device().seen;
        assert_eq!(steps.len(), 8192u32.div_ceil(size) as usize);
        assert!(steps[..steps.len() - 1].iter().all(|(entry, _, sample)| *entry == 4 && sample == &[-1]));
        let (entry, positions, sample) = steps.last().unwrap();
        assert_eq!(
            (*entry, positions.last(), sample.as_slice()),
            (4, Some(&8191), &[(positions.len() - 1) as i32][..])
        );
        assert_no_leaks(&mut e);
    }
}

#[test]
fn whole_prompt_calls_keep_private_pages_by_default() {
    let mut e = engine(true, 32, 12, true);
    let prompts = [prompt(1, 10), [prompt(1, 8), prompt(2, 2)].concat()];
    let ids = prompts.each_ref().map(|p| {
        let ops = vec![
            Operation { entry: 4, op: Op::Call, start: 0, end: 10, source: None },
            Operation { entry: 4, op: Op::Loop, start: 0, end: 0, source: Some(0) },
        ];
        e.submit_plan(request(p, 4), vec![8], 0, Some(ops)).unwrap()
    });
    assert_eq!(e.step(1).unwrap().len(), 2);
    let a = &e.requests[&ids[0]];
    let b = &e.requests[&ids[1]];
    // A full-prompt operation can write values that depend on the suffix.
    assert_ne!(a.pages[0][0], b.pages[0][0]);
    assert_eq!(e.stats().checkpoints_reserved, 0);
    e.step(2).unwrap();
    e.step(3).unwrap();
    assert_eq!(e.requests[&ids[0]].sealed, vec![0]);
    e.step(4).unwrap();
    assert_no_leaks(&mut e);
}

#[test]
fn prefix_cache_is_independent_of_chunking() {
    for (op, share) in [(Op::Call, true), (Op::Scan, false)] {
        let mut e = engine(true, 32, 12, true);
        e.device_mut().policies.insert(4, EntryPolicy { prefix_cache: Some(share), ..Default::default() });
        let ops = vec![
            Operation { entry: 4, op, start: 0, end: 10, source: None },
            Operation { entry: 4, op: Op::Loop, start: 0, end: 0, source: Some(0) },
        ];
        for (suffix, cached) in [(2, 0), (3, if share { 8 } else { 0 })] {
            let p = [prompt(1, 8), prompt(suffix, 2)].concat();
            let id = e.submit_plan(request(&p, 1), vec![8], 0, Some(ops.clone())).unwrap();
            let out = e.step(1).unwrap();
            assert_eq!(out[0].req, id);
            assert_eq!(out[0].cached_tokens, Some(cached));
            assert_eq!(out[0].token, Some(oracle(&p, true)));
            assert_eq!(e.device().seen.last().unwrap().1, (cached as i32..10).collect::<Vec<_>>());
        }
        assert_eq!(e.stats().checkpoints_reserved, u64::from(share));
        assert_no_leaks(&mut e);
    }
}

#[test]
fn writable_reuse_keeps_the_recomputed_pages_private() {
    let mut e = engine(false, 40, 0, true);
    e.device_mut().policies.insert(2, EntryPolicy { rewrite_kv: true, ..Default::default() });
    let p = prompt(7, 14);
    let mut read = three_entries(14, 1);
    read[1].entry = 5;
    let warm = e.submit_plan(request(&p, 1), vec![], 0, Some(read.clone())).unwrap();
    assert_eq!(run(&mut e, &[warm]), vec![expected(&p, 1, false)]);

    // Rewrite a middle slice spanning two previously cached pages. Only page 0 is shareable.
    let mut rewrite = three_entries(14, 9);
    rewrite[1].end = 9;
    let ids = [0, 1].map(|_| e.submit_plan(request(&p, 2), vec![], 2, Some(rewrite.clone())).unwrap());
    assert!(e.step(3).unwrap().is_empty());
    let [a, b] = ids.map(|id| &e.requests[&id]);
    assert_eq!(a.cached_tokens, Some(4));
    assert_eq!(a.pages[0][0], b.pages[0][0]);
    for page in [1, 2] {
        assert_ne!(a.pages[0][page], b.pages[0][page]);
    }
    let mut changed = p.clone();
    changed[5..9].iter_mut().for_each(|t| *t += 1);
    assert_eq!(run(&mut e, &ids), vec![expected(&changed, 2, false); 2]);

    // A later reader still sees the original values, including the two rewritten pages.
    let reader = e.submit_plan(request(&p, 1), vec![], 5, Some(read)).unwrap();
    e.step(6).unwrap();
    assert_eq!(e.requests[&reader].cached_tokens, Some(12));
    assert_eq!(run(&mut e, &[reader]), vec![expected(&p, 1, false)]);
    assert_no_leaks(&mut e);
}

#[test]
fn rewrite_boundary_limits_state_checkpoints_too() {
    let mut e = engine(true, 32, 12, true);
    e.device_mut().policies.insert(2, EntryPolicy { rewrite_kv: true, ..Default::default() });
    let id = e.submit_plan(request(&prompt(3, 20), 2), vec![16], 0, Some(three_entries(20, 10))).unwrap();
    e.step(1).unwrap();
    assert_eq!(e.device().states[0].writes, vec![8]);
    e.cancel(id, 2).unwrap();
    assert_no_leaks(&mut e);
}

#[test]
fn a_distinct_loop_must_opt_in_to_extending_the_prompt_prefix() {
    for policy in [None, Some(true)] {
        let mut e = engine(false, 32, 0, true);
        e.device_mut().policies.insert(3, EntryPolicy { prefix_cache: policy, ..Default::default() });
        let mut p = prompt(1, 6);
        let submit = |e: &mut Engine<RefDevice>, tokens: &[u32], n| {
            let ops = vec![
                Operation { entry: 4, op: Op::Scan, start: 0, end: tokens.len() as u32, source: None },
                Operation { entry: 3, op: Op::Loop, start: 0, end: 0, source: Some(0) },
            ];
            e.submit_plan(request(tokens, n), vec![], 0, Some(ops)).unwrap()
        };
        let warm = submit(&mut e, &p, 3);
        p.extend(run(&mut e, &[warm]).pop().unwrap());
        let next = submit(&mut e, &p, 1);
        let out = e.step(2).unwrap();
        assert_eq!(out[0].req, next);
        assert_eq!(out[0].cached_tokens, Some(if policy == Some(true) { 8 } else { 4 }));
        assert_eq!(out[0].token, Some(oracle(&p, false)));
        assert_no_leaks(&mut e);
    }
}
