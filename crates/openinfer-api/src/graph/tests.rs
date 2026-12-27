use super::*;
use serde_json::{json, Value};

/// embedding -> rmsnorm -> argmax over a view of the normed rows, with a QKV-like strided view.
fn tiny() -> Value {
    json!({
        "version": 2,
        "ops": [
            {"name": "embedding_bf16", "source": "/ops/k.cu", "inputs": ["i32", "bf16"], "outputs": ["bf16"], "attrs": []},
            {"name": "rmsnorm_bf16", "source": "/ops/k.cu", "inputs": ["bf16", "bf16"], "outputs": ["bf16"],
             "attrs": [["eps", "f32"], ["weight_offset_one", "i32"]]},
            {"name": "argmax_bf16", "source": "/ops/k.cu", "inputs": ["bf16"], "outputs": ["i32"], "attrs": []}
        ],
        "tensors": [
            {"kind": "input", "id": 0, "name": "ids", "shape": ["T"], "dtype": "i32"},
            {"kind": "weight", "id": 1, "name": "embed.weight", "shape": [1000, 64], "dtype": "bf16"},
            {"kind": "weight", "id": 2, "name": "norm.weight", "shape": [64], "dtype": "bf16"},
            {"kind": "activation", "id": 3, "shape": ["T", 64], "dtype": "bf16"},
            {"kind": "activation", "id": 4, "shape": ["T", 64], "dtype": "bf16"},
            {"kind": "view", "id": 5, "of": 4, "offset": 32, "shape": ["T", 32], "strides": [64, 1], "dtype": "bf16"},
            {"kind": "activation", "id": 6, "shape": ["T"], "dtype": "i32"}
        ],
        "nodes": [
            {"op": 0, "inputs": [0, 1], "outputs": [3]},
            {"op": 1, "inputs": [3, 2], "outputs": [4], "attrs": {"eps": 1e-6, "weight_offset_one": 1}},
            {"op": 2, "inputs": [5], "outputs": [6]}
        ],
        "outputs": {"next_ids": 6}
    })
}

fn parse(v: &Value) -> Result<Graph, GraphError> {
    Graph::from_json(&v.to_string())
}

fn err_of(v: &Value) -> String {
    parse(v).unwrap_err().to_string()
}

#[test]
fn valid_graph() {
    let g = parse(&tiny()).unwrap();
    assert_eq!(g.ops().len(), 3);
    assert_eq!(g.ops()[1].attrs.size(), 8);
    assert_eq!(g.nodes()[1].attrs.len(), 2);
    assert_eq!(g.tensors()[4].kind, TensorKind::Activation { producer: 1 });
    assert_eq!(g.inputs().collect::<Vec<_>>(), vec![("ids", 0)]);
    assert_eq!(g.weights().collect::<Vec<_>>(), vec![("embed.weight", 1), ("norm.weight", 2)]);
    assert_eq!(g.outputs()["next_ids"], 6);
    assert_eq!(g.symbols(), vec![Sym::T]);
    assert_eq!(g.root(5), 4);
    assert_eq!(g.root(4), 4);
    assert!(g.ops()[1].inplace.is_empty());

    let mut v = tiny();
    v["ops"][1]["inplace"] = json!([[0, 0]]);
    assert_eq!(parse(&v).unwrap().ops()[1].inplace, vec![(0, 0)]);
    assert!(parse(&v).unwrap().ops()[1].link.is_empty());
    v["ops"][1]["link"] = json!(["cublasLt"]);
    assert_eq!(parse(&v).unwrap().ops()[1].link, ["cublasLt"]);
}

#[test]
fn shapes_bind_symbols() {
    let g = parse(&tiny()).unwrap();
    let s = g.shapes(&Bindings { t: Some(5), ..Default::default() }).unwrap();
    assert_eq!(s[0], vec![5]);
    assert_eq!(s[5], vec![5, 32]);
    assert!(g.shapes(&Bindings::default()).unwrap_err().to_string().contains("symbol T is not bound"));
}

#[test]
fn max_shapes_bound_every_step() {
    let mut v = tiny();
    v["tensors"][6]["shape"] = json!(["T-1"]);
    let g = parse(&v).unwrap();
    let max = Bindings { t: Some(100), ..Default::default() };
    let m = g.max_shapes(&max).unwrap();
    assert_eq!(m[1], vec![1000, 64]);
    assert_eq!(m[3], vec![100, 64]);
    assert_eq!(m[6], vec![99]);
    assert!(g.max_shapes(&Bindings::default()).unwrap_err().to_string().contains("symbol T is not bound"));

    v["tensors"][6]["shape"] = json!(["0-T"]);
    let e = parse(&v).unwrap().max_shapes(&max).unwrap_err().to_string();
    assert!(e.contains("negative for every step"), "{e}");
}

#[test]
fn view_bounds_are_checked_on_bind() {
    let mut v = tiny();
    v["tensors"][5]["offset"] = json!(33); // last row reaches one element past the end
    let g = parse(&v).unwrap();
    let e = g.shapes(&Bindings { t: Some(2), ..Default::default() }).unwrap_err().to_string();
    assert!(e.contains("reaches past tensor 4"), "{e}");
    // with no rows there is nothing to read
    assert!(g.shapes(&Bindings { t: Some(0), ..Default::default() }).is_ok());
}

/// Edits a valid graph into an invalid one.
type Mutation = Box<dyn Fn(&mut Value)>;

#[test]
fn structural_errors() {
    let cases: Vec<(Mutation, &str)> = vec![
        (Box::new(|v| v["version"] = json!(4)), "version 4"),
        (Box::new(|v| v["tensors"][3]["id"] = json!(9)), "in order"),
        (Box::new(|v| v["tensors"][0]["shape"] = json!(["X"])), "unknown symbol \"X\""),
        (Box::new(|v| v["tensors"][2]["name"] = json!("embed.weight")), "used twice"),
        (Box::new(|v| v["tensors"][3]["dtype"] = json!("f16")), "dtype f16, the op declares bf16"),
        (Box::new(|v| v["nodes"][1]["inputs"] = json!([3])), "1 inputs, the op declares 2"),
        (Box::new(|v| v["nodes"][0]["inputs"] = json!([0, 4])), "used before any node writes it"),
        (Box::new(|v| v["nodes"][1]["outputs"] = json!([3])), "already written by node 0"),
        (Box::new(|v| v["nodes"][2]["outputs"] = json!([5])), "dtype"),
        (Box::new(|v| v["nodes"][1]["attrs"] = json!({"eps": 1e-6})), "has no value"),
        (Box::new(|v| v["nodes"][1]["attrs"]["weight_offset_one"] = json!("yes")), "not a number"),
        (Box::new(|v| v["nodes"][2]["op"] = json!(7)), "out of range"),
        (Box::new(|v| v["outputs"]["x"] = json!(70)), "does not exist"),
        (
            Box::new(|v| {
                v["nodes"].as_array_mut().unwrap().pop();
            }),
            "never written",
        ),
        (Box::new(|v| v["tensors"][5]["of"] = json!(6)), "not defined before it"),
        (Box::new(|v| v["tensors"][5]["strides"] = json!([1])), "1 strides for 2 dimensions"),
        (Box::new(|v| v["ops"][1]["attrs"][0][1] = json!("f16")), "unknown type"),
        (Box::new(|v| v["ops"][1]["inplace"] = json!([[0, 2]])), "out of range"),
        (Box::new(|v| v["ops"][1]["inplace"] = json!([[0, 0], [0, 1]])), "reuses an output"),
        (Box::new(|v| v["ops"][1]["link"] = json!(["-Wl,evil"])), "not a library name"),
        (Box::new(|v| v["tensors"][0]["extra"] = json!(1)), "invalid graph JSON"),
    ];
    for (mutate, want) in cases {
        let mut v = tiny();
        mutate(&mut v);
        let e = err_of(&v);
        assert!(e.contains(want), "expected {want:?} in: {e}");
    }
}

#[test]
fn views_cannot_be_written() {
    // make node 2 write into the view instead of reading it
    let mut v = tiny();
    v["tensors"][5]["dtype"] = json!("bf16");
    v["ops"][2]["outputs"] = json!(["bf16"]);
    v["nodes"][2]["outputs"] = json!([5]);
    v["nodes"][2]["inputs"] = json!([4]);
    v["tensors"].as_array_mut().unwrap().pop(); // tensor 6 is no longer used
    v["outputs"] = json!({"y": 5});
    assert!(err_of(&v).contains("not an activation"));
}

/// x -> kv_write(x) into a KV cache part -> attend(x, cache) -> y. Tensor 3 is the cache.
fn with_cache() -> Value {
    json!({
        "version": 2,
        "ops": [
            {"name": "kv_write", "source": "/k/w.cu", "inputs": ["bf16"], "outputs": ["bf16"], "attrs": []},
            {"name": "attend", "source": "/k/a.cu", "inputs": ["bf16", "bf16"], "outputs": ["bf16"], "attrs": []}
        ],
        "tensors": [
            {"kind": "input", "id": 0, "name": "x", "shape": ["T", 8], "dtype": "bf16"},
            {"kind": "activation", "id": 1, "shape": ["T", 8], "dtype": "bf16"},
            {"kind": "activation", "id": 2, "shape": ["T", 8], "dtype": "bf16"},
            {"kind": "cache", "id": 3, "group": "kv", "entry": "layers.0", "part": "k", "shape": [16, 8], "dtype": "bf16"}
        ],
        "nodes": [
            {"op": 0, "inputs": [0], "outputs": [3]},
            {"op": 1, "inputs": [0, 3], "outputs": [1]},
            {"op": 0, "inputs": [1], "outputs": [3]},
            {"op": 1, "inputs": [1, 3], "outputs": [2]}
        ],
        "outputs": {"y": 2}
    })
}

fn kv_spec(shape: Value, dtype: &str) -> crate::cache::CacheSpec {
    let s = json!({"version": 1, "base_block_size": 16, "groups": [
        {"name": "kv", "kind": "paged", "block_size": 16, "entries": [
            {"name": "layers.0", "parts": [{"name": "v", "shape": [16, 8], "dtype": "bf16"},
                                           {"name": "k", "shape": shape, "dtype": dtype}]}]}]});
    crate::cache::CacheSpec::from_json(&s.to_string()).unwrap()
}

#[test]
fn cache_tensors_are_read_and_written_by_many_nodes() {
    let g = parse(&with_cache()).unwrap();
    assert_eq!(
        g.tensors()[3].kind,
        TensorKind::Cache { group: "kv".into(), entry: "layers.0".into(), part: "k".into() }
    );
    assert_eq!(g.caches().map(|(id, _)| id).collect::<Vec<_>>(), vec![3]);
    assert_eq!(g.root(3), 3);
    assert_eq!(g.shapes(&Bindings { t: Some(2), ..Default::default() }).unwrap()[3], vec![16, 8]);

    let refs = g.resolve_caches(&kv_spec(json!([16, 8]), "bf16")).unwrap();
    assert_eq!(refs, vec![(3, crate::cache::CacheRef { group: 0, entry: 0, part: 1 })]);
}

#[test]
fn cache_tensors_must_match_the_spec() {
    let g = parse(&with_cache()).unwrap();
    let e = g.resolve_caches(&kv_spec(json!([16, 4]), "bf16")).unwrap_err().to_string();
    assert!(e.contains("bf16 [16, 8] in the graph but bf16 [16, 4] in the cache spec"), "{e}");
    let e = g.resolve_caches(&kv_spec(json!([16, 8]), "f16")).unwrap_err().to_string();
    assert!(e.contains("but f16"), "{e}");

    let mut v = with_cache();
    v["tensors"][3]["part"] = json!("q");
    let e = parse(&v).unwrap().resolve_caches(&kv_spec(json!([16, 8]), "bf16")).unwrap_err().to_string();
    assert!(e.contains("kv/layers.0/q is not declared"), "{e}");
}

#[test]
fn cache_structural_errors() {
    let cases: Vec<(Mutation, &str)> = vec![
        (Box::new(|v| v["tensors"][3]["shape"] = json!(["T", 8])), "cannot use step symbols"),
        (Box::new(|v| v["outputs"]["c"] = json!(3)), "is a cache tensor"),
        (Box::new(|v| v["nodes"][2]["inputs"] = json!([3])), "both an input and an output"),
        (
            Box::new(|v| {
                v["tensors"].as_array_mut().unwrap().push(json!(
                    {"kind": "cache", "id": 4, "group": "kv", "entry": "layers.0", "part": "k", "shape": [16, 8], "dtype": "bf16"}
                ));
            }),
            "has two tensors",
        ),
        (
            Box::new(|v| {
                v["tensors"].as_array_mut().unwrap().push(json!(
                    {"kind": "view", "id": 4, "of": 3, "offset": 0, "shape": [8], "strides": [1], "dtype": "bf16"}
                ));
            }),
            "view of cache tensor 3",
        ),
        (
            Box::new(|v| {
                v["ops"][0]["outputs"] = json!(["bf16", "bf16"]);
                for n in [0, 2] {
                    v["nodes"][n]["outputs"] = json!([3, 3]);
                }
            }),
            "passed twice",
        ),
        (Box::new(|v| v["tensors"][3]["layer"] = json!(0)), "invalid graph JSON"),
    ];
    for (mutate, want) in cases {
        let mut v = with_cache();
        mutate(&mut v);
        let e = err_of(&v);
        assert!(e.contains(want), "expected {want:?} in: {e}");
    }
}

#[test]
fn nodes_carry_scope_and_stage() {
    let mut v = tiny();
    v["nodes"][1]["scope"] = json!("layers.0.norm");
    v["nodes"][1]["stage"] = json!("layers.0");
    let g = Graph::from_json(&v.to_string()).unwrap();
    // optional: a node without them is at the root
    assert_eq!((g.nodes()[0].scope.as_str(), g.nodes()[0].stage.as_str()), ("", ""));
    assert_eq!((g.nodes()[1].scope.as_str(), g.nodes()[1].stage.as_str()), ("layers.0.norm", "layers.0"));
    let op = |n: usize| g.ops()[g.nodes()[n].op].name.clone();
    assert_eq!(g.describe_node(1), format!("node 1 ({} at layers.0.norm)", op(1)));
    assert_eq!(g.describe_node(0), format!("node 0 ({})", op(0)));
    // validation errors name the scope too
    v["nodes"][1]["inputs"] = json!([3]);
    let e = Graph::from_json(&v.to_string()).unwrap_err().to_string();
    assert!(e.contains("at layers.0.norm): 1 inputs"), "{e}");
}

#[test]
fn other_versions_are_reported_before_their_fields() {
    // a version-1 graph whose nodes would also fail to parse as version 2
    let mut v = tiny();
    v["version"] = json!(1);
    v["nodes"][0]["legacy"] = json!(true);
    let e = Graph::from_json(&v.to_string()).unwrap_err().to_string();
    assert!(e.contains("version 1 is not supported") && e.contains("trace the model again"), "{e}");
}

#[test]
fn comm_ops_and_nodes() {
    let g = parse(&tiny()).unwrap();
    assert!(g.ops().iter().all(|o| !o.comm));
    assert!(g.nodes().iter().all(|n| n.comm.is_none()));

    let mut v = tiny();
    v["ops"][1]["comm"] = json!(true);
    v["nodes"][1]["comm"] = json!("tp");
    let g = parse(&v).unwrap();
    assert!(g.ops()[1].comm);
    assert_eq!(g.nodes()[1].comm.as_deref(), Some("tp"));
    assert_eq!(g.nodes()[0].comm, None);

    let mut missing = v.clone();
    missing["nodes"][1].as_object_mut().unwrap().remove("comm");
    assert!(err_of(&missing).contains("op declares comm, but node has no comm group"));

    let mut empty = v.clone();
    empty["nodes"][1]["comm"] = json!("");
    assert!(err_of(&empty).contains("comm group name must not be empty"));

    let mut extra = tiny();
    extra["nodes"][1]["comm"] = json!("tp");
    let e = err_of(&extra);
    assert!(e.contains("node sets comm group \"tp\", but op does not declare comm"), "{e}");
}

#[test]
fn transfer_nodes_are_parsed_and_validated() {
    let base = || {
        json!({
            "version": 2,
            "ops": [
                {"name": "user_send", "source": "/ops/send.cu", "inputs": ["bf16"], "outputs": ["bf16"],
                 "attrs": [["peer", "i32"]], "comm": true},
                {"name": "user_recv", "source": "/ops/recv.cu", "inputs": [], "outputs": ["bf16"],
                 "attrs": [["peer", "i32"]], "comm": true},
            ],
            "tensors": [
                {"kind": "input", "id": 0, "name": "x", "shape": ["T", 8], "dtype": "bf16"},
                {"kind": "activation", "id": 1, "shape": [1], "dtype": "bf16"},
                {"kind": "activation", "id": 2, "shape": ["T", 8], "dtype": "bf16"},
            ],
            "nodes": [
                {"op": 0, "inputs": [0], "outputs": [1], "attrs": {"peer": 1}, "comm": "oi.ranks",
                 "transfer": {"pair": 0, "direction": "send"}},
                {"op": 1, "inputs": [], "outputs": [2], "attrs": {"peer": 1}, "comm": "oi.ranks",
                 "transfer": {"pair": 1, "direction": "recv"}},
            ],
            "outputs": {"y": 2}
        })
    };
    let g = parse(&base()).unwrap();
    assert_eq!(g.nodes()[0].transfer, Some(Transfer { pair: 0, direction: TransferDirection::Send }));
    assert_eq!(g.nodes()[1].transfer, Some(Transfer { pair: 1, direction: TransferDirection::Recv }));

    // no comm declared
    let mut no_comm = tiny();
    no_comm["nodes"][0]["transfer"] = json!({"pair": 0, "direction": "send"});
    assert!(err_of(&no_comm).contains("transfer node must declare comm"));

    // negative peer
    let mut neg_peer = base();
    neg_peer["nodes"][0]["attrs"]["peer"] = json!(-1);
    assert!(err_of(&neg_peer).contains("non-negative integer attribute \"peer\""));

    // duplicate pair in one graph
    let mut dup = base();
    dup["nodes"][1]["transfer"]["pair"] = json!(0);
    assert!(err_of(&dup).contains("transfer pair 0 appears more than once"));

    // recv with an input
    let mut bad_recv = base();
    bad_recv["ops"][1]["inputs"] = json!(["bf16"]);
    bad_recv["nodes"][1]["inputs"] = json!([0]);
    assert!(err_of(&bad_recv).contains("transfer recv node must have 0 inputs"));
}

#[test]
fn inputs_of_the_models_own() {
    let with = |input: serde_json::Value| {
        let mut v = json!({"version": 2, "ops": [], "nodes": [], "outputs": {"y": 0},
            "tensors": [{"kind": "input", "id": 0, "name": "x", "shape": ["T"], "dtype": "i32"}]});
        for (k, x) in input.as_object().unwrap() {
            v["tensors"][0][k] = x.clone();
        }
        v
    };
    let fill = |input| match &parse(&with(input)).unwrap().tensors()[0].kind {
        TensorKind::Input { fill, .. } => fill.clone(),
        other => panic!("{other:?}"),
    };
    // without a default it is one of the framework's
    assert_eq!(fill(json!({})), None);
    assert_eq!(
        fill(json!({"shape": [3, "T"], "default": -2, "after": "last"})),
        Some(InputFill { axis: 1, per: Sym::T, default: (-2i32).to_le_bytes().to_vec(), repeat_last: true })
    );
    assert_eq!(
        fill(json!({"shape": ["B", 4], "dtype": "bf16", "default": 1})),
        Some(InputFill { axis: 0, per: Sym::B, default: vec![0x80, 0x3f], repeat_last: false })
    );
    for (dtype, default, bytes) in [
        ("f32", json!(0.5), vec![0, 0, 0, 0x3f]),
        ("f16", json!(0.5), vec![0, 0x38]),
        ("i64", json!(-1), vec![0xff; 8]),
        ("i8", json!(-1), vec![0xff]),
        ("u8", json!(255), vec![0xff]),
        ("bool", json!(true), vec![1]),
    ] {
        assert_eq!(fill(json!({"dtype": dtype, "default": default})).unwrap().default, bytes, "{dtype}");
    }

    for (input, want) in [
        (json!({"after": "last"}), "no default"),
        (json!({"default": 0, "after": "zero"}), "can only be \"last\""),
        (json!({"default": 0, "after": "last", "shape": ["B"]}), "value per token"),
        (json!({"default": 0, "name": "oi.x"}), "are the framework's"),
        (json!({"default": 0.5}), "0.5 is not a i32 value"),
        (json!({"default": 256, "dtype": "u8"}), "256 is not a u8 value"),
        (json!({"default": 0, "dtype": "i4"}), "0 is not a i4 value"),
        (json!({"default": 0, "shape": [3]}), "exactly one dimension"),
        (json!({"default": 0, "shape": ["T", "B"]}), "exactly one dimension"),
        (json!({"default": 0, "shape": ["T*2"]}), "exactly one dimension"),
        (json!({"default": 0, "shape": ["T", "T+1"]}), "must be a positive constant"),
        (json!({"default": 0, "shape": ["T", 0]}), "must be a positive constant"),
    ] {
        let e = err_of(&with(input.clone()));
        assert!(e.contains(want), "{input}: expected {want:?} in: {e}");
    }
}

#[test]
fn stream_and_after_fields_and_v2_defaults() {
    // v2 graphs default to stream="main" and after=[]
    let v2 = parse(&tiny()).unwrap();
    for node in v2.nodes() {
        assert_eq!(node.stream, MAIN_STREAM);
        assert!(node.after.is_empty());
    }

    // v3 graphs accept stream and after (deduplicated and sorted)
    let mut v3 = tiny();
    v3["version"] = json!(3);
    v3["nodes"][1]["stream"] = json!("link");
    v3["nodes"][1]["after"] = json!([0]);
    v3["nodes"][2]["after"] = json!([1, 0, 1]);
    let g = parse(&v3).unwrap();
    assert_eq!(g.nodes()[0].stream, "main");
    assert_eq!(g.nodes()[0].after, Vec::<usize>::new());
    assert_eq!(g.nodes()[1].stream, "link");
    assert_eq!(g.nodes()[1].after, vec![0]);
    assert_eq!(g.nodes()[2].stream, "main");
    assert_eq!(g.nodes()[2].after, vec![0, 1]);

    // empty stream name is rejected
    let mut empty_stream = v3.clone();
    empty_stream["nodes"][1]["stream"] = json!("");
    assert!(err_of(&empty_stream).contains("stream name must not be empty"));

    // self-edge is rejected
    let mut self_after = v3.clone();
    self_after["nodes"][1]["after"] = json!([1]);
    assert!(err_of(&self_after).contains("after predecessor 1 must be earlier than node 1"));

    // forward-edge is rejected
    let mut forward_after = v3.clone();
    forward_after["nodes"][0]["after"] = json!([2]);
    assert!(err_of(&forward_after).contains("after predecessor 2 must be earlier than node 0"));
}
