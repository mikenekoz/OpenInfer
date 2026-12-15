use serde_json::{json, Value};

use super::*;

// ops of the test graphs
const NORM: usize = 0; // (x, w) -> y
const ADD: usize = 1; // (a, b) -> a + b, may write over a
const ARGMAX: usize = 2; // x [n, v] -> ids [n] (i32)
const ADD_COPY: usize = 3; // like ADD, no inplace

const H: i64 = 64; // hidden size; a [T, H] bf16 block is 128 * T bytes

/// Builds graph JSON one tensor / node at a time.
#[derive(Default)]
struct G {
    tensors: Vec<Value>,
    nodes: Vec<Value>,
    outputs: serde_json::Map<String, Value>,
}

impl G {
    fn tensor(&mut self, mut t: Value) -> usize {
        let id = self.tensors.len();
        t["id"] = json!(id);
        self.tensors.push(t);
        id
    }
    fn input(&mut self, name: &str, shape: Value) -> usize {
        self.tensor(json!({"kind": "input", "name": name, "shape": shape, "dtype": "bf16"}))
    }
    fn weight(&mut self, name: &str) -> usize {
        self.tensor(json!({"kind": "weight", "name": name, "shape": [H], "dtype": "bf16"}))
    }
    fn view(&mut self, of: usize, offset: Value, shape: Value, strides: Value) -> usize {
        self.tensor(
            json!({"kind": "view", "of": of, "offset": offset, "shape": shape, "strides": strides, "dtype": "bf16"}),
        )
    }
    /// A node writing one new activation.
    fn call(&mut self, op: usize, inputs: &[usize], shape: Value) -> usize {
        let dtype = if op == ARGMAX { "i32" } else { "bf16" };
        let out = self.tensor(json!({"kind": "activation", "shape": shape, "dtype": dtype}));
        self.nodes.push(json!({"op": op, "inputs": inputs, "outputs": [out]}));
        out
    }
    fn output(&mut self, name: &str, id: usize) {
        self.outputs.insert(name.into(), json!(id));
    }
    fn build(&self) -> Graph {
        let ops = json!([
            {"name": "norm", "source": "/k/norm.cu", "inputs": ["bf16", "bf16"], "outputs": ["bf16"], "attrs": []},
            {"name": "add", "source": "/k/add.cu", "inputs": ["bf16", "bf16"], "outputs": ["bf16"], "attrs": [], "inplace": [[0, 0]]},
            {"name": "argmax", "source": "/k/argmax.cu", "inputs": ["bf16"], "outputs": ["i32"], "attrs": []},
            {"name": "add_copy", "source": "/k/add.cu", "inputs": ["bf16", "bf16"], "outputs": ["bf16"], "attrs": []},
        ]);
        let g =
            json!({"version": 2, "ops": ops, "tensors": self.tensors, "nodes": self.nodes, "outputs": self.outputs});
        Graph::from_json(&g.to_string()).unwrap()
    }
}

fn t_max(t: i64) -> Bindings {
    Bindings { t: Some(t), ..Default::default() }
}

/// Activations alive at the same time, `(id, first, last)` as the test states them, never
/// share bytes.
fn assert_disjoint(plan: &ActivationPlan, alive: &[(usize, usize, usize)]) {
    for (i, &(a, a0, a1)) in alive.iter().enumerate() {
        for &(b, b0, b1) in &alive[i + 1..] {
            if a0 > b1 || b0 > a1 {
                continue;
            }
            let (sa, sb) = (plan.tensors[a].unwrap(), plan.tensors[b].unwrap());
            assert!(
                sa.offset + sa.capacity <= sb.offset || sb.offset + sb.capacity <= sa.offset,
                "tensors {a} and {b} overlap: {sa:?} {sb:?}"
            );
        }
    }
}

#[test]
fn chain_reuses_memory() {
    // x -> n1 -> n2 -> n3 -> argmax
    let mut g = G::default();
    let x = g.input("x", json!(["T", H]));
    let w = g.weight("w");
    let n1 = g.call(NORM, &[x, w], json!(["T", H]));
    let n2 = g.call(NORM, &[n1, w], json!(["T", H]));
    let n3 = g.call(NORM, &[n2, w], json!(["T", H]));
    let ids = g.call(ARGMAX, &[n3], json!(["T"]));
    g.output("ids", ids);
    let graph = g.build();

    let plan = plan_activations(&graph, &t_max(100), &[]).unwrap();
    let block = 128 * 100; // [100, 64] bf16
    assert_eq!(plan.tensors[x], None);
    assert_eq!(plan.tensors[w], None);
    assert_eq!(plan.tensors[n1].unwrap().capacity, block);
    assert_eq!(plan.tensors[ids].unwrap().capacity, 400);
    // never more than two blocks alive: n3 reuses n1's bytes
    assert_eq!(plan.size, 2 * block);
    assert_eq!(plan.lower_bound, 2 * block);
    assert_eq!(plan.tensors[n1].unwrap().offset, plan.tensors[n3].unwrap().offset);
    assert_disjoint(&plan, &[(n1, 1, 2), (n2, 2, 3), (n3, 3, 4), (ids, 4, 5)]);
    assert!(plan.inplace.is_empty());
    assert!(plan.workspaces.iter().all(Option::is_none));
}

#[test]
fn views_and_outputs_extend_lifetimes() {
    let mut g = G::default();
    let x = g.input("x", json!(["T", H]));
    let w = g.weight("w");
    let n1 = g.call(NORM, &[x, w], json!(["T", H]));
    let n2 = g.call(NORM, &[n1, w], json!(["T", H]));
    let n3 = g.call(NORM, &[n2, w], json!(["T", H]));
    let last_row = g.view(n1, json!("(T-1)*64"), json!([1, H]), json!([H, 1]));
    let ids = g.call(ARGMAX, &[last_row], json!([1]));
    g.output("ids", ids);
    g.output("hidden", n3);
    let graph = g.build();

    let plan = plan_activations(&graph, &t_max(100), &[]).unwrap();
    assert_eq!(plan.tensors[last_row], None); // views use their root's slot
                                              // n1 is read (through the view) by the last node and n3 is a graph output, so n1, n2 and
                                              // n3 are all alive at time 3
    assert_disjoint(&plan, &[(n1, 1, 4), (n2, 2, 3), (n3, 3, 5), (ids, 4, 5)]);
    assert_eq!(plan.size, 3 * 128 * 100); // ids fits where n2 was
}

#[test]
fn inplace_shares_slots_only_when_allowed() {
    // a residual stream: each add may write over the running sum
    let mut g = G::default();
    let x = g.input("x", json!(["T", H]));
    let w = g.weight("w");
    let h0 = g.call(NORM, &[x, w], json!(["T", H]));
    let a = g.call(NORM, &[h0, w], json!(["T", H]));
    let h1 = g.call(ADD, &[h0, a], json!(["T", H])); // h0 not read afterwards: shares
    let b = g.call(NORM, &[h1, w], json!(["T", H]));
    let h2 = g.call(ADD, &[h1, b], json!(["T", H])); // shares too: h0, h1, h2 one slot
    let keep = g.call(ADD, &[h2, b], json!(["T", H])); // h2 is read again below: no
    let twice = g.call(ADD, &[b, b], json!(["T", H])); // b is also the other input: no
    let from_input = g.call(ADD, &[x, keep], json!(["T", H])); // x is a graph input: no
    let copy = g.call(ADD_COPY, &[twice, keep], json!(["T", H])); // op without inplace: no
    let fin = g.call(ADD, &[h2, copy], json!(["T", H])); // the last read of h2: shares
    let sum = g.call(ADD, &[from_input, fin], json!(["T", H])); // shares
    g.output("out", sum);
    let graph = g.build();

    let plan = plan_activations(&graph, &t_max(10), &[]).unwrap();
    let pairs: Vec<(usize, usize)> = plan.inplace.iter().map(|p| (p.output, p.input)).collect();
    assert_eq!(pairs, vec![(h1, h0), (h2, h1), (fin, h2), (sum, from_input)]);
    let off = |id: usize| plan.tensors[id].unwrap().offset;
    assert!(off(h0) == off(h1) && off(h1) == off(h2) && off(h2) == off(fin));
    assert_ne!(off(keep), off(h2));
    assert_ne!(off(twice), off(b));
    assert_ne!(off(copy), off(twice));
    assert_eq!(off(sum), off(from_input));
}

#[test]
fn cache_outputs_never_take_an_activation_slot() {
    // ADD may write over its first input, but here its output is a cache part: the input
    // keeps its own slot and the cache gets none
    let mut g = G::default();
    let x = g.input("x", json!(["T", H]));
    let w = g.weight("w");
    let h = g.call(NORM, &[x, w], json!(["T", H]));
    let cache =
        g.tensor(json!({"kind": "cache", "group": "kv", "entry": "e", "part": "p", "shape": [4, H], "dtype": "bf16"}));
    g.nodes.push(json!({"op": ADD, "inputs": [h, w], "outputs": [cache]}));
    let y = g.call(NORM, &[x, w], json!(["T", H]));
    g.output("y", y);
    let plan = plan_activations(&g.build(), &t_max(10), &[]).unwrap();
    assert!(plan.inplace.is_empty());
    assert!(plan.tensors[cache].is_none());
    assert!(plan.tensors[h].is_some());
}

#[test]
fn workspaces_live_only_during_their_node() {
    let mut g = G::default();
    let x = g.input("x", json!(["T", H]));
    let w = g.weight("w");
    let n1 = g.call(NORM, &[x, w], json!(["T", H]));
    let n2 = g.call(NORM, &[n1, w], json!(["T", H]));
    g.output("y", n2);
    let graph = g.build();

    let plan = plan_activations(&graph, &t_max(10), &[4096, 0]).unwrap();
    let ws = plan.workspaces[0].unwrap();
    assert_eq!(ws.capacity, 4096);
    assert_eq!(plan.workspaces[1], None);
    let n1s = plan.tensors[n1].unwrap();
    assert!(ws.offset + ws.capacity <= n1s.offset || n1s.offset + n1s.capacity <= ws.offset);
    // the workspace is dead by node 1, so n2 takes its place
    assert_eq!(plan.size, 4096 + 1280);
    assert_eq!(plan.tensors[n2].unwrap().offset, ws.offset);

    let err = plan_activations(&graph, &t_max(10), &[1]).unwrap_err();
    assert_eq!(err, PlanError::Workspaces { expected: 2, got: 1 });
}

#[test]
fn bounds_hold_for_non_monotonic_shapes() {
    // T - B rows: T = 10, B = 4 plugged in gives 6, but T = 10, B = 1 needs 9
    let mut g = G::default();
    let x = g.input("x", json!(["T", H]));
    let w = g.weight("w");
    let n1 = g.call(NORM, &[x, w], json!(["T-B", H]));
    g.output("y", n1);
    let graph = g.build();

    let max = Bindings { t: Some(10), b: Some(4), p: None };
    let plan = plan_activations(&graph, &max, &[]).unwrap();
    assert_eq!(plan.tensors[n1].unwrap().capacity, 9 * 128);
    for b in 1..=4 {
        let step = Bindings { t: Some(10), b: Some(b), p: None };
        plan.check(&graph, &graph.shapes(&step).unwrap()).unwrap();
    }
    // a step outside the planned range is caught
    let big = Bindings { t: Some(20), b: Some(1), p: None };
    let err = plan.check(&graph, &graph.shapes(&big).unwrap()).unwrap_err();
    assert_eq!(err, PlanError::DoesNotFit { id: n1, bytes: 19 * 128, capacity: 9 * 128 });

    let err = plan_activations(&graph, &t_max(10), &[]).unwrap_err();
    assert!(err.to_string().contains("symbol B is not bound"), "{err}");
}

#[test]
fn graphs_share_one_region() {
    let make = |rows: i64| {
        let mut g = G::default();
        let x = g.input("x", json!([rows, H]));
        let w = g.weight("w");
        let n1 = g.call(NORM, &[x, w], json!([rows, H]));
        g.output("y", n1);
        plan_activations(&g.build(), &Bindings::default(), &[]).unwrap()
    };
    let (text, vision) = (make(100), make(300));
    assert_eq!(shared_size(&[text, vision.clone()]), vision.size);
    assert_eq!(shared_size(&[]), 0);
}
