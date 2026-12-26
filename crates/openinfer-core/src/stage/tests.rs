use super::*;
use serde_json::json;

/// A stage without ops, whose outputs are its inputs: `items [P, 2]`, `call [B]` (both i32).
fn archive(memory: u64, max_items: u32, max_calls: u32) -> Value {
    json!({
        "version": 1,
        "model": {
            "graph": {"version": 2, "ops": [], "nodes": [], "outputs": {"items": 0, "call": 1}, "tensors": [
                {"kind": "input", "id": 0, "name": "x", "shape": ["P", 2], "dtype": "i32"},
                {"kind": "input", "id": 1, "name": "tag", "shape": ["B"], "dtype": "i32"},
                {"kind": "input", "id": 2, "name": CU_ITEMS, "shape": ["B + 1"], "dtype": "i32"},
            ]},
            "manifest": {"version": 1, "ops": [], "targets": []},
            "checkpoint": checkpoint(),
        },
        "stage": {"memory": memory, "max_items": max_items, "max_calls": max_calls},
    })
}

/// An empty checkpoint, shared by the tests.
fn checkpoint() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("openinfer-stage-tests-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("model.safetensors");
    if !file.exists() {
        // renamed into place: tests run in parallel
        let tmp = dir.join(format!("{:?}", std::thread::current().id()));
        std::fs::write(&tmp, [&2u64.to_le_bytes()[..], b"{}"].concat()).unwrap();
        std::fs::rename(tmp, file).unwrap();
    }
    dir
}

fn stage(rank: &Rank, memory: u64, max_items: u32, max_calls: u32) -> usize {
    let resolved = resolve_stage(&archive(memory, max_items, max_calls).to_string()).unwrap();
    rank.add_stage(build_stage(rank, resolved).unwrap().0)
}

fn i32s(shape: &[i64], values: &[i32]) -> HostTensor {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    HostTensor { shape: shape.to_vec(), dtype: DType::I32, bytes }
}

/// The two outputs of a call with items `first..first + 2 * n`.
fn call(rank: &Rank, stage: usize, first: i32, n: i64, tag: i32) -> [ValueId; 2] {
    let x: Vec<i32> = (first..first + 2 * n as i32).collect();
    let inputs = [("x".to_owned(), i32s(&[n, 2], &x)), ("tag".to_owned(), i32s(&[], &[tag]))];
    let out = rank.call(stage, inputs.into()).unwrap();
    // by name
    assert_eq!(out.iter().map(|o| o.0.as_str()).collect::<Vec<_>>(), ["call", "items"]);
    [out[1].1, out[0].1]
}

#[test]
fn a_batch_gives_each_call_its_share() {
    let rank = Rank::new(0);
    let s = stage(&rank, 16 * UNIT, 8, 3);
    let calls =
        [call(&rank, s, 0, 3, 7), call(&rank, s, 100, 1, 8), call(&rank, s, 200, 4, 9), call(&rank, s, 300, 2, 6)];
    // known before anything ran
    assert_eq!(rank.values().borrow().info(calls[0][0]).unwrap().shape, [3, 2]);
    assert_eq!(rank.values().borrow().info(calls[0][1]).unwrap().shape, [1]);
    assert_eq!(rank.read(calls[0][0]).unwrap(), None);
    // three calls and eight items fit, the fourth has to wait
    assert!(rank.run_stages().unwrap());
    assert_eq!(rank.waiting_calls(), 1);
    assert_eq!(rank.read(calls[3][0]).unwrap(), None);
    assert!(rank.run_stages().unwrap());
    assert!(!rank.run_stages().unwrap());
    for ([items, tag], (first, n, want)) in calls.into_iter().zip([(0, 3, 7), (100, 1, 8), (200, 4, 9), (300, 2, 6)]) {
        let x: Vec<i32> = (first..first + 2 * n).collect();
        assert_eq!(rank.read(items).unwrap(), Some(i32s(&[n as i64, 2], &x)));
        assert_eq!(rank.read(tag).unwrap(), Some(i32s(&[1], &[want])));
    }
}

#[test]
fn equal_calls_run_once() {
    let rank = Rank::new(0);
    let s = stage(&rank, 16 * UNIT, 8, 8);
    let a = call(&rank, s, 0, 2, 1);
    assert_eq!(call(&rank, s, 0, 2, 1), a);
    assert_eq!(rank.waiting_calls(), 1);
    rank.run_stages().unwrap();
    // also once it is done, and after its holders are gone
    assert_eq!(call(&rank, s, 0, 2, 1), a);
    for _ in 0..3 {
        a.iter().for_each(|&id| rank.values().borrow_mut().release(id).unwrap());
    }
    assert_eq!(call(&rank, s, 0, 2, 1), a);
    assert_eq!(rank.waiting_calls(), 0);
    // any other input makes another call, and so does another stage
    let other = call(&rank, s, 0, 2, 2);
    assert!(other[0] != a[0] && other[1] != a[1]);
    let t = stage(&rank, 16 * UNIT, 7, 8);
    assert!(call(&rank, t, 0, 2, 1)[0] != a[0]);
}

#[test]
fn a_full_stage_waits_for_its_outputs_to_be_released() {
    let rank = Rank::new(0);
    // room for the outputs of two calls (two units each), after the input area
    let s = stage(&rank, 5 * UNIT, 4, 1);
    let calls = [0, 100, 200, 300].map(|first| call(&rank, s, first, 2, first));
    assert!(rank.run_stages().unwrap() && rank.run_stages().unwrap());
    assert!(!rank.run_stages().unwrap(), "no memory is free");
    assert_eq!(rank.waiting_calls(), 2);
    let release = |ids: [ValueId; 2]| ids.iter().for_each(|&id| rank.values().borrow_mut().release(id).unwrap());
    // a call nobody waits for is dropped without running
    release(calls[2]);
    release(calls[0]);
    assert!(rank.run_stages().unwrap());
    assert_eq!(rank.waiting_calls(), 0);
    assert_eq!(rank.read(calls[3][1]).unwrap(), Some(i32s(&[1], &[300])));
    assert_eq!(rank.read(calls[1][1]).unwrap(), Some(i32s(&[1], &[100])));
    assert!(rank.read(calls[0][0]).is_err() && rank.read(calls[2][0]).is_err());
    assert_eq!(rank.values().borrow().stats().computed, 6);
}

#[test]
fn wrong_calls_are_refused_and_leave_nothing_behind() {
    let rank = Rank::new(0);
    let s = stage(&rank, 16 * UNIT, 4, 1);
    let good = || i32s(&[2, 2], &[0; 4]);
    let tag = || i32s(&[], &[0]);
    for (inputs, want) in [
        (vec![("x", good())], "input \"tag\" is missing"),
        (vec![("x", good()), ("tag", tag()), ("y", tag())], "no input \"y\" (its inputs: [\"x\", \"tag\"])"),
        (vec![("x", i32s(&[2, 3], &[0; 6])), ("tag", tag())], "input \"x\" is i32 [items, 2], got i32 [2, 3]"),
        (vec![("x", good()), ("tag", i32s(&[1], &[0]))], "input \"tag\" is i32 [], got i32 [1]"),
        (vec![("x", HostTensor { dtype: DType::F32, ..good() }), ("tag", tag())], "got f32"),
        (vec![("x", i32s(&[5, 2], &[0; 10])), ("tag", tag())], "1..=4 items (max_items), got 5"),
        (vec![("x", i32s(&[0, 2], &[])), ("tag", tag())], "got 0"),
        (vec![("x", i32s(&[2, 2], &[0; 3])), ("tag", tag())], "12 bytes do not make"),
    ] {
        let inputs = inputs.into_iter().map(|(n, t)| (n.to_owned(), t)).collect();
        let e = rank.call(s, inputs).unwrap_err().to_string();
        assert!(e.contains(want), "expected {want:?} in: {e}");
    }
    assert_eq!(rank.waiting_calls(), 0);
    assert_eq!(rank.values().borrow().usage().0, 0);
}

#[test]
fn archives_are_checked() {
    let error = |change: &dyn Fn(&mut Value)| {
        let mut v = archive(1 << 20, 4, 1);
        change(&mut v);
        resolve_stage(&v.to_string()).unwrap_err().to_string()
    };
    fn tensors(v: &mut Value) -> &mut Value {
        &mut v["model"]["graph"]["tensors"]
    }
    for (change, want) in [
        (&(|v: &mut Value| v["version"] = json!(9)) as &dyn Fn(&mut Value), "stage version 9"),
        (&|v| v["stage"]["max_items"] = json!(0), "stage.max_items: must be positive"),
        (&|v| v["stage"]["more"] = json!(0), "unknown field `more`"),
        (&|v| tensors(v)[0]["shape"] = json!(["T", 2]), "a stage has no tokens"),
        (&|v| tensors(v)[0]["shape"] = json!([2, "P"]), "the first dimension must be P or B"),
        (&|v| tensors(v)[0]["shape"] = json!(["B", 2]), "no input has a first dimension of P"),
        (&|v| tensors(v)[1]["name"] = json!("oi.positions"), "belongs to an engine's step"),
        (&|v| tensors(v)[2]["dtype"] = json!("i64"), "must be i32 of shape [B + 1]"),
        // offsets have one more than there are calls, so no call has a share of its own
        (&|v| v["model"]["graph"]["outputs"]["cu"] = json!(2), "output \"cu\": the first dimension must be a multiple"),
        (
            &|v| {
                let view = json!({"kind": "view", "id": 3, "of": 0, "offset": 0, "shape": ["P//2", 4], "strides": [4, 1], "dtype": "i32"});
                tensors(v).as_array_mut().unwrap().push(view);
                v["model"]["graph"]["outputs"]["half"] = json!(3);
            },
            "output \"half\": the first dimension must be a multiple",
        ),
        (
            &|v| {
                let view = json!({"kind": "view", "id": 3, "of": 0, "offset": 0, "shape": ["P", 1], "strides": [2, 1], "dtype": "i32"});
                tensors(v).as_array_mut().unwrap().push(view);
                v["model"]["graph"]["outputs"]["column"] = json!(3);
            },
            "output \"column\" is a strided view",
        ),
    ] {
        let e = error(change);
        assert!(e.contains(want), "expected {want:?} in: {e}");
    }
    // the outputs of the largest call must fit
    let resolved = resolve_stage(&archive(3 * UNIT, 1 << 20, 1).to_string()).unwrap();
    let e = build_stage(&Rank::new(0), resolved).err().unwrap().to_string();
    assert!(e.contains("memory") || e.contains("bytes"), "{e}");
}

#[test]
fn values_cross_from_rank_to_rank() {
    let (a, b) = (Rank::new(0), Rank::new(0));
    let s = stage(&a, 16 * UNIT, 8, 8);
    let ids = [0, 100, 200].map(|first| call(&a, s, first, 2, first)[0]);
    while a.run_stages().unwrap() {}
    let info = |i: usize| a.values().borrow().info(ids[i]).unwrap().clone();
    assert_eq!(b.open_import(info(0)), None, "it takes no imports yet");
    // room for two of them
    b.accept_imports(2 * UNIT).unwrap();
    let there: Vec<ValueId> = (0..3)
        .map(|i| {
            let (id, new) = b.open_import(info(i)).unwrap();
            assert!(new && b.open_import(info(i)) == Some((id, false)));
            id
        })
        .collect();
    let release = |id| (0..2).for_each(|_| b.values().borrow_mut().release(id).unwrap());
    for (i, &id) in there.iter().enumerate() {
        b.import(id, a.read(ids[i]).unwrap().unwrap().bytes);
    }
    assert!(b.run_imports().unwrap() && !b.run_imports().unwrap());
    assert_eq!(b.read(there[1]).unwrap(), a.read(ids[1]).unwrap());
    assert!(!b.values().borrow().is_ready(there[2]).unwrap(), "no room");
    release(there[0]);
    assert!(b.run_imports().unwrap());
    assert_eq!(b.read(there[2]).unwrap(), a.read(ids[2]).unwrap());
    // one that nobody waits for any more
    let (gone, _) = b.open_import(info(0)).unwrap();
    b.values().borrow_mut().release(gone).unwrap();
    b.import(gone, vec![0; 16]);
    assert!(!b.run_imports().unwrap() && b.read(gone).is_err());
}

/// Turns of a rank whose waiters (what each needs, and what they do once they have it) get one after
/// another what they need. Panics if they do not.
fn serve(rank: &Rank, mut waiters: Vec<Vec<ValueId>>) {
    for turn in 0..100 {
        rank.run_imports().unwrap();
        rank.run_stages().unwrap();
        // those who have everything are done with it at once
        waiters.retain(|ids| {
            let mut values = rank.values().borrow_mut();
            let done = ids.iter().all(|&id| values.is_ready(id).unwrap());
            if done {
                ids.iter().for_each(|&id| values.release(id).unwrap());
            }
            !done
        });
        if waiters.is_empty() {
            return;
        }
        rank.unstick(&waiters).unwrap();
        assert!(turn < 99, "stuck with {waiters:?}");
    }
}

#[test]
fn waiters_that_hold_parts_of_what_each_other_need_all_get_it() {
    // four units: two calls' outputs, and every waiter needs two calls
    let rank = Rank::new(0);
    let s = stage(&rank, 5 * UNIT, 4, 1);
    let n = 5;
    let first: Vec<[ValueId; 2]> = (0..n).map(|i| call(&rank, s, 1000 * i, 2, i)).collect();
    let second: Vec<[ValueId; 2]> = (0..n).map(|i| call(&rank, s, 1000 * i + 500, 2, 100 + i)).collect();
    let checked = first[4][0];
    rank.values().borrow_mut().hold(checked).unwrap();
    serve(&rank, first.iter().zip(&second).map(|(a, b)| [*a, *b].concat()).collect());
    // whatever was moved came back as it was
    serve(&rank, vec![vec![checked]]);
    rank.values().borrow_mut().hold(checked).ok();

    // the same for values from another rank
    let to = Rank::new(0);
    to.accept_imports(2 * UNIT).unwrap();
    let bytes = |i: u8| vec![i; 16];
    let open = |i: u8| {
        let info = ValueInfo { digest: [i; 32], shape: vec![2, 2], dtype: DType::I32, bytes: 16 };
        let (id, new) = to.open_import(info).unwrap();
        assert!(new);
        to.import(id, bytes(i));
        id
    };
    let ids: Vec<ValueId> = (0..8).map(open).collect();
    // 0 and 4, 1 and 5, ... arrive apart
    let last = ids[7];
    to.values().borrow_mut().hold(last).unwrap();
    serve(&to, (0..4).map(|i| vec![ids[i], ids[i + 4]]).collect());
    while to.read(last).unwrap().is_none() {
        assert!(to.run_imports().unwrap());
    }
    assert_eq!(to.read(last).unwrap().unwrap().bytes, bytes(7));
}

/// A stage that gives back its two inputs `x` and `y`, both `[P, 2]`, or only the first; with room for `units`.
fn echo(rank: &Rank, units: u64, both: bool) -> usize {
    let mut v = archive(units * UNIT + UNIT / 2, 4, 1);
    let graph = &mut v["model"]["graph"];
    graph["tensors"][1] = json!({"kind": "input", "id": 1, "name": "y", "shape": ["P", 2], "dtype": "i32"});
    graph["outputs"] = if both { json!({"a": 0, "b": 1}) } else { json!({"a": 0}) };
    rank.add_stage(build_stage(rank, resolve_stage(&v.to_string()).unwrap()).unwrap().0)
}

#[test]
fn whatever_can_run_does_in_the_end() {
    // Requests that call a few small stages, on what they computed before and on what others did, and hold it.
    // Every call and every request fits when it is alone.
    for seed in 0..50u64 {
        let mut state = seed + 1;
        let mut random = |n: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        let rank = Rank::new(0);
        let stages: Vec<usize> =
            (0..1 + random(3)).map(|_| (random(3) + 2, random(2) == 0)).map(|(u, b)| echo(&rank, u, b)).collect();
        let mut made: Vec<(ValueId, i32)> = Vec::new(); // and the number its rows hold
        let mut waiters = Vec::new();
        for _ in 0..2 + random(5) {
            let mut own: Vec<(ValueId, i32)> = Vec::new();
            for _ in 0..1 + random(6) {
                let mut inputs = BTreeMap::new();
                let mut numbers = Vec::new();
                for name in ["x", "y"] {
                    let from = if random(4) == 0 { &made } else { &own };
                    let (input, number) = if from.is_empty() || random(3) == 0 {
                        let number = random(1 << 30) as i32;
                        (CallValue::Host(i32s(&[1, 2], &[number; 2])), number)
                    } else {
                        let (id, number) = from[random(from.len() as u64) as usize];
                        (rank.rows(id, 0, 1).unwrap(), number)
                    };
                    inputs.insert(name.to_owned(), input);
                    numbers.push(number);
                }
                // one that reads more than there is ever room for is refused
                let Ok(out) = rank.call(stages[random(stages.len() as u64) as usize], inputs) else { continue };
                own.extend(out.into_iter().map(|(_, id)| id).zip(numbers));
            }
            made.extend(&own);
            let mut wants: Vec<ValueId> = Vec::new();
            for _ in 0..random(3).min(own.len() as u64) {
                let id = own[random(own.len() as u64) as usize].0;
                if rank.values().borrow().fit_together(&[&wants[..], &[id]].concat(), &[]).is_ok() {
                    rank.values().borrow_mut().hold(id).unwrap();
                    wants.push(id);
                }
            }
            waiters.push(wants);
            // some of what it has is let go of before anything is computed
            made.retain(|&(id, _)| {
                let keep = random(4) > 0;
                if !keep {
                    rank.values().borrow_mut().release(id).unwrap();
                }
                keep
            });
        }
        let mut left = waiters.clone();
        for turn in 0.. {
            assert!(turn < 1000, "seed {seed}: stuck with {left:?}");
            rank.run_imports().unwrap();
            rank.run_stages().unwrap();
            left.retain(|ids| {
                let mut values = rank.values().borrow_mut();
                let done = ids.iter().all(|&id| values.is_ready(id).unwrap());
                if done {
                    ids.iter().for_each(|&id| values.release(id).unwrap());
                }
                !done
            });
            if left.is_empty() {
                break;
            }
            rank.unstick(&left).unwrap();
        }
        // and nothing was lost or mixed up
        for (id, number) in made {
            for turn in 0.. {
                if let Some(data) = rank.read(id).unwrap() {
                    assert_eq!(data, i32s(&[1, 2], &[number; 2]), "seed {seed}");
                    break;
                }
                assert!(turn < 1000, "seed {seed}: {id:?} never comes");
                rank.run_imports().unwrap();
                rank.run_stages().unwrap();
                rank.unstick(&[vec![id]]).unwrap();
            }
        }
    }
}

#[test]
fn calls_that_never_fit_are_refused() {
    let rank = Rank::new(0);
    let (small, other) = (echo(&rank, 2, false), echo(&rank, 2, true));
    let host = |n: i32| CallValue::Host(i32s(&[1, 2], &[n; 2]));
    let make = |stage, x, y| rank.call(stage, [("x".to_owned(), x), ("y".to_owned(), y)].into()).map(|o| o[0].1);
    let [a, b, c] = [1, 2, 3].map(|n| make(small, host(n), host(0)).unwrap());
    let rows = |id| rank.rows(id, 0, 1).unwrap();
    // two of them at a time are fine for another stage, but there is no room for a third in their own
    let both = make(other, rows(a), rows(b)).unwrap();
    make(small, rows(a), rows(a)).unwrap();
    let e = make(small, rows(b), rows(c)).unwrap_err().to_string();
    assert!(e.contains("take 786432 bytes, but the memory they are in has room for 524288"), "{e}");
    rank.values().borrow_mut().hold(both).unwrap();
    serve(&rank, vec![vec![both]]);
}

#[test]
fn a_pool_that_a_request_reads_is_left_alone() {
    let rank = Rank::new(0);
    let s = stage(&rank, 5 * UNIT, 4, 1);
    let calls = [0, 100, 200].map(|first| call(&rank, s, first, 2, first));
    while rank.run_stages().unwrap() {}
    let waiter = vec![calls[2].to_vec()];
    rank.values().borrow_mut().pin(calls[0][0]);
    assert!(!rank.unstick(&waiter).unwrap(), "it will be free when that request ends");
    rank.values().borrow_mut().unpin(calls[0][0]);
    assert!(!rank.run_stages().unwrap());
    assert!(rank.unstick(&waiter).unwrap() && rank.run_stages().unwrap());
    // moved, not lost: it can be read where it is, and is back as soon as there is room
    let ready = |id| rank.values().borrow().is_ready(id).unwrap();
    assert!(!ready(calls[1][0]) && !rank.run_imports().unwrap());
    assert_eq!(rank.read(calls[1][0]).unwrap(), Some(i32s(&[2, 2], &[100, 101, 102, 103])));
    calls[2].iter().for_each(|&id| rank.values().borrow_mut().release(id).unwrap());
    assert!(rank.run_imports().unwrap() && ready(calls[1][0]));
    assert_eq!(rank.read(calls[1][0]).unwrap(), Some(i32s(&[2, 2], &[100, 101, 102, 103])));
}

#[test]
fn calls_the_graph_cannot_take_are_refused() {
    let mut v = archive(16 * UNIT, 8, 8);
    // the first four items, of every call or batch
    let view =
        json!({"kind": "view", "id": 3, "of": 0, "offset": 0, "shape": [4, 2], "strides": [2, 1], "dtype": "i32"});
    v["model"]["graph"]["tensors"].as_array_mut().unwrap().push(view);
    let rank = Rank::new(0);
    let s = rank.add_stage(build_stage(&rank, resolve_stage(&v.to_string()).unwrap()).unwrap().0);
    let inputs =
        |n: i64| [("x".to_owned(), i32s(&[n, 2], &vec![0; 2 * n as usize])), ("tag".to_owned(), i32s(&[], &[0]))];
    let e = rank.call(s, inputs(3).into()).unwrap_err().to_string();
    assert!(e.contains("a call with 3 items") && e.contains("reaches past"), "{e}");
    rank.call(s, inputs(4).into()).unwrap();
    assert!(rank.run_stages().unwrap());
}
