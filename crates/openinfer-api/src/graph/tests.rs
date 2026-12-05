use super::*;
use serde_json::{json, Value};

/// embedding -> rmsnorm -> argmax over a view of the normed rows, with a QKV-like strided view.
fn tiny() -> Value {
    json!({
        "version": 1,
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
        (Box::new(|v| v["version"] = json!(2)), "version 2"),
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
