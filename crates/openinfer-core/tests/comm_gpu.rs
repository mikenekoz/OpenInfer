//! Communication groups on a real GPU: two rank processes on one card build an engine each and
//! serve the same requests in step. The model splits a vocabulary over the ranks: each holds a
//! share of the embedding (summed by all_reduce, in place) and of the output weights (joined by
//! all_gather), so a wrong, missing or misordered collective changes the tokens.
//!
//! Needs NCCL >= 2.30: `OPENINFER_NCCL`, or the nvidia-nccl-cu13 pip package.
#![cfg(feature = "cuda")]

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use openinfer_api::comm::GroupTable;
use openinfer_core::comm::rendezvous::{Config, Rendezvous};
use openinfer_core::comm::Job;
use openinfer_core::config::resolve;
use openinfer_core::engine::{build_engine, NewRequest, Sampling};
use openinfer_core::memory::InplacePair;
use serde_json::json;

mod common;

use common::gpu::{kernel, values};

const RANKS: usize = 2;
/// Hidden size; also each rank's share of the vocabulary.
const H: usize = 64;
const V: usize = RANKS * H;

fn weights(rank: usize) -> [(&'static str, Vec<usize>, Vec<f32>); 2] {
    let seed = 100 * rank as u64;
    [("embed", vec![V, H], values(V * H, seed + 1)), ("out", vec![H], values(H, seed + 2))]
}

/// The token after `token`: its embedding summed over the ranks, weighted by each rank's output
/// weights, argmax over all of them.
fn next_token(token: u32) -> u32 {
    let ranks: Vec<_> = (0..RANKS).map(weights).collect();
    let row = token as usize * H;
    let sum: Vec<f32> = (0..H).map(|i| ranks.iter().map(|w| w[0].2[row + i]).sum()).collect();
    let logits = ranks.iter().flat_map(|w| sum.iter().zip(&w[1].2).map(|(s, o)| s * o));
    logits.enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as u32
}

fn archive(dir: &Path, memory: u64) -> String {
    let op = |name: &str, file: &str, inputs: &[&str], output: &str, attrs: serde_json::Value| {
        let source = kernel(file);
        json!({"name": name, "source": source, "inputs": inputs, "outputs": [output], "attrs": attrs})
    };
    let comm_op = |name: &str, attrs: serde_json::Value, inplace: serde_json::Value| {
        let source = format!("{}/../../python/openinfer/kernels/{name}.cu", env!("CARGO_MANIFEST_DIR"));
        json!({"name": name, "source": source, "inputs": ["f32"], "outputs": ["f32"], "attrs": attrs,
               "inplace": inplace, "comm": true})
    };
    json!({
        "version": 2,
        "model": {
            "entries": [{"name":"forward","args":[],"chunkable":true,"positions":"append",
            "graph": {
                "version": 2,
                "ops": [
                    op("embedding", "embedding.cu", &["i32", "f32"], "f32", json!([])),
                    comm_op("all_reduce", json!([]), json!([[0, 0]])),
                    op("gather_rows", "gather_rows.cu", &["f32", "i32"], "f32", json!([])),
                    op("rmsnorm", "rmsnorm.cu", &["f32", "f32"], "f32", json!([["eps", "f32"], ["weight_offset_one", "i32"]])),
                    comm_op("all_gather", json!([["ranks", "i32"]]), json!([])),
                    op("argmax", "argmax.cu", &["f32"], "i32", json!([])),
                ],
                "tensors": [
                    {"id": 0, "kind": "input", "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
                    {"id": 1, "kind": "input", "name": "oi.sample_indices", "shape": ["B"], "dtype": "i32"},
                    {"id": 2, "kind": "input", "name": "oi.cache.kv.block_table", "shape": ["B", 8], "dtype": "i32"},
                    {"id": 3, "kind": "weight", "name": "embed", "shape": [V, H], "dtype": "f32"},
                    {"id": 4, "kind": "weight", "name": "out", "shape": [H], "dtype": "f32"},
                    {"id": 5, "kind": "activation", "shape": ["T", H], "dtype": "f32"},
                    {"id": 6, "kind": "activation", "shape": ["T", H], "dtype": "f32"},
                    {"id": 7, "kind": "activation", "shape": ["B", H], "dtype": "f32"},
                    {"id": 8, "kind": "activation", "shape": ["B", H], "dtype": "f32"},
                    {"id": 9, "kind": "activation", "shape": ["B", V], "dtype": "f32"},
                    {"id": 10, "kind": "activation", "shape": ["B"], "dtype": "i32"},
                ],
                "nodes": [
                    {"op": 0, "inputs": [0, 3], "outputs": [5]},
                    {"op": 1, "inputs": [5], "outputs": [6], "comm": "tp"},
                    {"op": 2, "inputs": [6, 1], "outputs": [7]},
                    {"op": 3, "inputs": [7, 4], "outputs": [8], "attrs": {"eps": 1e-6, "weight_offset_one": 0}},
                    {"op": 4, "inputs": [8], "outputs": [9], "attrs": {"ranks": RANKS}, "comm": "tp"},
                    {"op": 5, "inputs": [9], "outputs": [10]},
                ],
                "outputs": {"oi.next_ids": 10},
            },
            }],
            "cache": {"version": 1, "base_block_size": 4, "groups": [
                {"name": "kv", "kind": "paged", "block_size": 4,
                 "entries": [{"name": "k", "parts": [{"name": "k", "shape": [4], "dtype": "i32"}]}]},
            ]},
            "manifest": {"version": 1, "ops": [{"op": "source", "key": "embed"}, {"op": "source", "key": "out"}],
                         "targets": [{"name": "embed", "shape": [V, H], "dtype": "f32", "value": [0, 0]},
                                     {"name": "out", "shape": [H], "dtype": "f32", "value": [1, 0]}]},
            "checkpoint": dir,
        },
        "engine": {"memory": memory, "max_seq_len": 32, "max_tokens": 32, "max_rows": 4,
                   "executor": {"component": "serial", "buckets": [1, 2, 4]}},
        // op detail: every bucket gets a second, stamped graph with the collectives in it
        "trace": {"path": dir.join("trace.json"), "steps": [2, 8], "gpu": "op"},
    })
    .to_string()
}

const MEMORY: u64 = 2 << 30;

fn write_checkpoint(dir: &Path, rank: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
    for (name, shape, v) in weights(rank) {
        let start = data.len();
        data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(name.into(), json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let header = serde_json::to_vec(&header).unwrap();
    let file = [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat();
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
}

/// One rank: not a test by itself, the test below starts it as a process.
#[test]
fn rank_process() {
    let Ok(rank) = std::env::var("OI_TEST_RANK") else { return };
    let var = |name: &str| std::env::var(name).unwrap();
    let (rank, addr) = (rank.parse::<usize>().unwrap(), var("OI_TEST_ADDR"));
    let dir = PathBuf::from(var("OI_TEST_DIR")).join(format!("rank{rank}"));
    write_checkpoint(&dir, rank);

    let cfg = Config {
        rank: rank as u32,
        world_size: RANKS as u32,
        token: "comm_gpu".into(),
        name: format!("test rank {rank}"),
        timeout: Duration::from_secs(180), // the other rank may still be compiling the ops
    };
    let rendezvous = match rank {
        0 => Rendezvous::host(TcpListener::bind(&addr).unwrap(), cfg),
        _ => Rendezvous::join(&addr, cfg),
    }
    .unwrap();
    let disagree = var("OI_TEST_CASE") == "disagree";
    let name = if disagree && rank == 1 { "pp" } else { "tp" };
    let groups = GroupTable::new(RANKS as u32, [(name.to_string(), vec![vec![0, 1]])].into()).unwrap();
    let mut job = Job { rendezvous, groups };
    let fails = var("OI_TEST_CASE") == "one-fails";
    // enough for the communicator, not for the caches
    let memory = if fails && rank == 1 { MEMORY / 2 + (120 << 20) } else { MEMORY };
    let started = Instant::now();
    let built = build_engine(resolve(&archive(&dir, memory)).unwrap(), 0, Some(&mut job));
    if fails {
        let err = built.expect_err("rank 1 has too little memory").to_string();
        // it says what is wrong; the other learns that it is gone
        let want = if rank == 1 { "memory" } else { "lost" };
        assert!(err.contains(want), "rank {rank}: {err}");
        eprintln!("rank {rank} after {:?}: {err}", started.elapsed());
        return;
    }
    if disagree {
        let err = built.expect_err("the ranks have different groups").to_string();
        assert!(err.contains(r#""pp""#) && err.contains(r#""tp""#), "{err}");
        return;
    }
    let (mut engine, report) = built.unwrap();

    // NCCL's buffers came out of the configured memory
    let cache: u64 = report.cache_groups.iter().map(|g| g.1).sum();
    let arena = report.weight_bytes + report.activation_bytes + report.input_bytes + cache;
    assert!(report.comm_bytes > 0 && arena + report.comm_bytes <= MEMORY, "{report:?}");
    // all_reduce writes over its input
    assert_eq!(engine.device().executor().plan().inplace, [InplacePair { node: 1, output: 6, input: 5 }]);

    // rows join and leave, so prefill steps of several sizes run node by node and decode steps
    // replay every bucket; a step of 3 rows is padded to 4
    let mut want = Vec::new();
    for (now, (prompt, n)) in
        [(vec![5, 6, 7], 12), (vec![9], 3), (vec![70, 80, 90, 100, 11], 9), (vec![127, 0], 6)].into_iter().enumerate()
    {
        let tokens = std::iter::successors(prompt.last().copied(), |&t| Some(next_token(t))).skip(1).take(n);
        want.push(tokens.collect::<Vec<u32>>());
        let request = NewRequest {
            prompt,
            max_new_tokens: n as u32,
            stop_tokens: Vec::new(),
            priority: 0,
            sampling: Sampling::default(),
            inputs: Default::default(),
            trace_id: None,
        };
        assert_eq!(engine.submit(request, now as u64 + 1).unwrap(), now as u64);
    }
    // the expected tokens need both ranks' halves of the vocabulary
    assert!(want.iter().flatten().any(|&t| t < H as u32) && want.iter().flatten().any(|&t| t >= H as u32), "{want:?}");
    let mut got = vec![Vec::new(); want.len()];
    let mut now = 10;
    while engine.pending() > 0 {
        now += 1;
        assert!(now < 200, "no progress: {got:?}");
        for o in engine.step(now).unwrap() {
            got[o.req as usize].extend(o.token);
        }
    }
    assert_eq!(got, want);
    let stats = engine.device().stats();
    assert!(stats.graph_steps >= 8 && stats.eager_steps >= 1, "{stats:?}");
    // neither rank leaves while the other may still be in a collective with it; then the graphs
    // must go before the communicator, or this never returns
    job.rendezvous.barrier("done").unwrap();
    drop(engine);
}

/// Ranks of one test, killed if the test fails.
struct Ranks(Vec<Child>);

impl Drop for Ranks {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn run(case: &str, env: impl Fn(usize) -> Vec<(&'static str, String)>) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("comm-{case}-{}", std::process::id()));
    // a free port: closed again here, bound by rank 0
    let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let start = |rank: usize| {
        Command::new(std::env::current_exe().unwrap())
            .args(["rank_process", "--exact", "--nocapture"])
            .env("OI_TEST_RANK", rank.to_string())
            .env("OI_TEST_CASE", case)
            .env("OI_TEST_ADDR", &addr)
            .env("OI_TEST_DIR", &dir)
            .env("OPENINFER_NCCL", nccl_dir())
            .env("NCCL_MULTI_RANK_GPU_ENABLE", "1")
            .envs(env(rank))
            .spawn()
            .unwrap()
    };
    let mut ranks = Ranks((0..RANKS).map(start).collect());
    let deadline = Instant::now() + Duration::from_secs(300);
    let mut running: Vec<usize> = (0..RANKS).collect();
    while !running.is_empty() {
        running.retain(|&r| match ranks.0[r].try_wait().unwrap() {
            Some(status) => {
                assert!(status.success(), "{case}: rank {r} failed: {status}");
                false
            }
            None => true,
        });
        assert!(Instant::now() < deadline, "{case}: ranks {running:?} hang");
        std::thread::sleep(Duration::from_millis(50));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

fn nccl_dir() -> String {
    std::env::var("OPENINFER_NCCL").unwrap_or_else(|_| {
        let out = Command::new("python3")
            .args(["-c", "import nvidia.nccl as n; print(list(n.__path__)[0])"])
            .output()
            .expect("python3, to find NCCL; or set OPENINFER_NCCL");
        assert!(out.status.success(), "no NCCL: pip install nvidia-nccl-cu13, or set OPENINFER_NCCL");
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    })
}

#[test]
fn two_ranks_serve_as_one_model() {
    run("one-machine", |_| vec![]);
}

/// NCCL takes ranks with different host ids for different machines and talks over sockets.
#[test]
fn two_ranks_on_two_machines_serve_as_one_model() {
    run("two-machines", |rank| vec![("NCCL_HOSTID", format!("machine{rank}"))]);
}

/// A rank that gives up does not wait for the others, nor they for it.
#[test]
fn one_rank_that_fails_ends_the_other() {
    run("one-fails", |_| vec![]);
}

/// Found before NCCL, which would hang.
#[test]
fn ranks_with_different_groups_fail() {
    run("disagree", |_| vec![]);
}
