//! An engine on two ranks, each a thread with a device of its own, on the CPU backend: the first
//! decides, the second runs the very same steps. There are no ops: outputs are inputs.
#![cfg(not(feature = "cuda"))]

use std::collections::BTreeMap;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use openinfer_api::comm::GroupTable;
use openinfer_api::dtype::DType;
use openinfer_core::comm::rendezvous::{Config, Rendezvous};
use openinfer_core::comm::Job;
use openinfer_core::config::{check_ranks, resolve, Resolved};
use openinfer_core::engine::lower::Lowered;
use openinfer_core::engine::plan::{Op, Operation};
use openinfer_core::engine::{
    build_engine_on, build_follower_on, Device, HostTensor, InputValue, NewRequest, PlacedRows, Sampling,
};
use openinfer_core::rank::Rank;
use openinfer_core::stage::{build_stage, resolve_stage};
use serde_json::{json, Value};

/// An empty checkpoint.
fn checkpoint(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), [&2u64.to_le_bytes()[..], b"{}"].concat()).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"vocab_size": 64}"#).unwrap();
    dir
}

/// The next token is the row's length.
fn archive(name: &str, memory: u64) -> Value {
    json!({
        "version": 2,
        "model": {
            "entries": [{"name":"forward","args":[],"chunkable":true,"positions":"append",
            "graph": {"version": 2, "ops": [], "nodes": [],
                "outputs": {"oi.next_ids": 0, "media": 1, "table": 2, "tokens": 3}, "tensors": [
                {"kind": "input", "id": 0, "name": "oi.seq_lens", "shape": ["B"], "dtype": "i32"},
                {"kind": "input", "id": 1, "name": "media", "shape": ["T", 2], "dtype": "i32", "default": -1},
                {"kind": "input", "id": 2, "name": "oi.cache.kv.block_table", "shape": ["B", 8], "dtype": "i32"},
                {"kind": "input", "id": 3, "name": "oi.token_ids", "shape": ["T"], "dtype": "i32"},
            ]},
            }],
            "cache": {"version": 1, "base_block_size": 4, "groups": [
                {"name": "kv", "kind": "paged", "block_size": 4,
                 "entries": [{"name": "k", "parts": [{"name": "k", "shape": [4, 64], "dtype": "i32"}]}]},
            ]},
            "manifest": {"version": 1, "ops": [], "targets": []},
            "checkpoint": checkpoint(name),
        },
        "engine": {"memory": memory, "max_seq_len": 32, "max_tokens": 6, "max_rows": 4,
                   "executor": {"component": "serial", "buckets": [1, 2, 4]}},
    })
}

fn two_entries(name: &str, memory: u64) -> Value {
    let mut a = archive(name, memory);
    let entries = a["model"]["entries"].as_array_mut().unwrap();
    // A placed sampler reads the requested count on the follower. Only the
    // leader exports the logprob tensors to the engine.
    let graph = &mut entries[0]["graph"];
    let inputs = graph["tensors"].as_array_mut().unwrap();
    inputs.push(json!({"kind":"input", "id":4, "name":"oi.sample.top_logprobs", "shape":["B"], "dtype":"i32"}));
    if name == "leader" {
        inputs.extend([
            json!({"kind":"input","id":5,"name":"prob","shape":["B"],"dtype":"f32","default":0}),
            json!({"kind":"input","id":6,"name":"ids","shape":["B",1],"dtype":"i32","default":0}),
            json!({"kind":"input","id":7,"name":"scores","shape":["B",1],"dtype":"f32","default":0}),
        ]);
        graph["outputs"]["oi.logprobs"] = json!(5);
        graph["outputs"]["oi.top_logprobs.ids"] = json!(6);
        graph["outputs"]["oi.top_logprobs.values"] = json!(7);
    }
    let mut next = entries[0].clone();
    next["name"] = json!("another");
    next["graph"]["outputs"]["which"] = json!(3);
    entries.push(next);
    a
}

fn resolved(archive: &Value) -> Resolved {
    resolve(&archive.to_string()).unwrap()
}

fn job(rendezvous: Rendezvous) -> Job {
    Job { rendezvous, groups: GroupTable::new(2, BTreeMap::new()).unwrap() }
}

fn config(rank: u32) -> Config {
    let timeout = Duration::from_secs(20);
    Config { rank, world_size: 2, token: "test".into(), name: format!("rank {rank}"), timeout }
}

#[test]
fn the_others_run_what_the_first_decides() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let (tell, steps) = mpsc::channel::<Lowered>();
    let (ran_tx, ran) = mpsc::channel();
    let follower = std::thread::spawn(move || {
        let rank = Rank::new(0);
        let mut job = job(Rendezvous::join(&addr, config(1)).unwrap());
        // this one has room for fewer units
        let (mut follower, report) =
            build_follower_on(&rank, resolved(&two_entries("follower", 40 << 10)), &mut job).unwrap();
        for step in steps {
            follower.run(&step).unwrap();
            ran_tx.send(follower.device().last_outputs().clone()).unwrap();
        }
        report.cache_groups[0].2
    });

    let rank = Rank::new(0);
    let mut job = job(Rendezvous::host(listener, config(0)).unwrap());
    let (mut engine, report) =
        build_engine_on(&rank, resolved(&two_entries("leader", 1 << 20)), Some(&mut job)).unwrap();
    engine.device_mut().lead(Box::new(move |step| {
        tell.send(step.clone()).unwrap();
        Ok(())
    }));

    // a value in the first rank's device memory, which the second cannot see
    let stage = json!({
        "version": 1,
        "model": {
            "graph": {"version": 2, "ops": [], "nodes": [], "outputs": {"out": 0}, "tensors": [
                {"kind": "input", "id": 0, "name": "x", "shape": ["P", 2], "dtype": "i32"},
            ]},
            "manifest": {"version": 1, "ops": [], "targets": []},
            "checkpoint": checkpoint("stage"),
        },
        "stage": {"memory": 1 << 20, "max_items": 8, "max_calls": 1},
    });
    let stage = rank.add_stage(build_stage(&rank, resolve_stage(&stage.to_string()).unwrap()).unwrap().0);
    let i32s = |shape: &[i64], values: Vec<i32>| HostTensor {
        shape: shape.to_vec(),
        dtype: DType::I32,
        bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    let value = rank.call(stage, [("x".to_owned(), i32s(&[3, 2], (10..16).collect()))].into()).unwrap()[0].1;
    rank.run_stages().unwrap();

    let rows = vec![PlacedRows { value, token: 2, row: 0, len: 3 }];
    for (i, (prompt, given)) in [
        ((0..9).collect(), Some(InputValue::Rows(rows))), // over two steps, the value cut in between
        (vec![7, 8], None),
        (vec![5; 4], Some(InputValue::Host(i32s(&[4, 2], (100..108).collect())))),
        ((0..9).collect(), None),
    ]
    .into_iter()
    .enumerate()
    {
        let request = NewRequest {
            prompt,
            max_new_tokens: 3 + i as u32,
            stop_tokens: Vec::new(),
            priority: 0,
            sampling: Sampling { top_logprobs: Some((i % 2) as u32), ..Sampling::default() },
            inputs: given.map(|v| ("media".to_owned(), v)).into_iter().collect(),
            trace_id: None,
        };
        let ops = vec![
            Operation { entry: 0, op: Op::Scan, start: 0, end: request.prompt.len() as u32, source: None },
            Operation { entry: 1, op: Op::Loop, start: 0, end: 0, source: Some(0) },
        ];
        engine.submit_plan(request, vec![], i as u64, Some(ops)).unwrap();
    }
    let mut saw_second = false;
    let (mut now, mut seen, mut media) = (10, 0, Vec::new());
    while engine.pending() > 0 {
        now += 1;
        assert!(now < 100, "no progress");
        engine.step(now).unwrap();
        // what the step ran on is the same on both, to the byte
        let stats = engine.device().stats();
        while seen < stats.graph_steps + stats.eager_steps {
            seen += 1;
            let theirs = ran.recv_timeout(Duration::from_secs(5)).unwrap();
            saw_second |= theirs.contains_key("which");
            assert_eq!(engine.device().last_outputs(), &theirs);
            media.extend(theirs["media"].bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)));
        }
    }
    assert!(saw_second);
    assert!(seen > 6 && ran.try_recv().is_err());
    // the value was among it
    assert!((10..16).chain(100..108).all(|v| media.contains(&v)), "{media:?}");
    drop(engine);
    let units = follower.join().unwrap();
    assert_eq!(units, report.cache_groups[0].2);
    assert!((9..60).contains(&units), "{units}");
}

#[test]
fn ranks_that_do_not_fit_together_are_refused() {
    let table = GroupTable::new(2, BTreeMap::new()).unwrap();
    let with = |change: &dyn Fn(&mut Value)| {
        let mut other = archive("check", 1 << 20);
        change(&mut other);
        check_ranks(&[&resolved(&archive("check", 1 << 20)), &resolved(&other)], &table)
    };
    with(&|_| {}).unwrap();
    // a rank's share of the cache can be smaller
    with(&|a| a["model"]["cache"]["groups"][0]["entries"][0]["parts"][0]["shape"] = json!([4, 32])).unwrap();
    let e = with(&|a| {
        a["model"]["cache"]["groups"][0]["block_size"] = json!(8);
        a["model"]["cache"]["groups"][0]["entries"][0]["parts"][0]["shape"] = json!([8, 64]);
    });
    assert!(e.unwrap_err().contains("cache group"));
    let e = with(&|a| a["model"]["entries"][0]["graph"]["tensors"][1]["shape"] = json!(["T", 3]));
    assert!(e.unwrap_err().contains("\"media\""));
    let e = with(&|a| a["model"]["entries"][0]["graph"]["tensors"][3]["name"] = json!("oi.positions"));
    assert!(e.unwrap_err().contains("\"oi.positions\""));
}

#[test]
fn multi_rank_mismatched_buckets_fail_before_capture() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let follower = std::thread::spawn(move || {
        let rank = Rank::new(0);
        let mut job = job(Rendezvous::join(&addr, config(1)).unwrap());
        let mut a = archive("mismatch-follower", 1 << 20);
        a["engine"]["executor"]["buckets"] = json!([1, 2]);
        build_follower_on(&rank, resolved(&a), &mut job).err().unwrap().to_string()
    });
    let rank = Rank::new(0);
    let mut job = job(Rendezvous::host(listener, config(0)).unwrap());
    let mut a = archive("mismatch-leader", 1 << 20);
    a["engine"]["executor"]["buckets"] = json!([1, 2, 4]);
    let leader_err = build_engine_on(&rank, resolved(&a), Some(&mut job)).err().unwrap().to_string();
    let follower_err = follower.join().unwrap();
    assert!(leader_err.contains("capture plan"), "{leader_err}");
    assert!(follower_err.contains("capture plan"), "{follower_err}");
}

#[test]
fn multi_rank_same_capture_plan_with_op_detail_succeeds_and_arms() {
    use openinfer_core::trace::GpuDetail;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("sr-trace-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let trace_f = dir.join("f.json");
    let trace_l = dir.join("l.json");

    let follower = std::thread::spawn(move || {
        let rank = Rank::new(0);
        let mut job = job(Rendezvous::join(&addr, config(1)).unwrap());
        let mut a = archive("op-follower", 1 << 20);
        a["trace"] = json!({"path": trace_f, "steps": [0, 1], "gpu": "op"});
        let (follower, _) = build_follower_on(&rank, resolved(&a), &mut job).unwrap();
        follower.device().gpu_timing()
    });
    let rank = Rank::new(0);
    let mut job = job(Rendezvous::host(listener, config(0)).unwrap());
    let mut a = archive("op-leader", 1 << 20);
    a["trace"] = json!({"path": trace_l, "steps": [0, 1], "gpu": "op"});
    let res = resolved(&a);
    let trace = res.trace.clone().unwrap();
    let (mut engine, _) = build_engine_on(&rank, res, Some(&mut job)).unwrap();
    assert_eq!(engine.device().gpu_timing(), GpuDetail::Op);
    let id = engine.arm(&trace).unwrap();
    engine.disarm(id).unwrap();
    assert_eq!(follower.join().unwrap(), GpuDetail::Op);
    let _ = std::fs::remove_dir_all(&dir);
}
