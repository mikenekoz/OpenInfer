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

/// Multi-stream graph builder for schedule + activation planner tests.
#[derive(Default)]
struct MG {
    tensors: Vec<Value>,
    nodes: Vec<Value>,
    outputs: serde_json::Map<String, Value>,
}

impl MG {
    const NORM: usize = 0; // (x, w) -> y
    const ADD_INPLACE: usize = 1; // (a, b) -> a + b, inplace [[0, 0]]
    const COPY: usize = 2; // (x) -> y
    const COMM: usize = 3; // (x) -> y, comm: true
    const CACHE_WRITE: usize = 4; // (x) -> cache
    const CACHE_READ: usize = 5; // (x, cache) -> y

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
    fn cache(&mut self, name: &str) -> usize {
        self.tensor(
            json!({"kind": "cache", "group": "kv", "entry": name, "part": "k", "shape": [4, H], "dtype": "bf16"}),
        )
    }
    fn view(&mut self, of: usize, offset: Value, shape: Value, strides: Value) -> usize {
        self.tensor(
            json!({"kind": "view", "of": of, "offset": offset, "shape": shape, "strides": strides, "dtype": "bf16"}),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn node(
        &mut self,
        op: usize,
        inputs: &[usize],
        shape: Option<Value>,
        cache_out: Option<usize>,
        stream: &str,
        after: &[usize],
        comm: Option<&str>,
    ) -> (usize, Option<usize>) {
        let mut outs = Vec::new();
        let act = shape.map(|s| {
            let id = self.tensor(json!({"kind": "activation", "shape": s, "dtype": "bf16"}));
            outs.push(id);
            id
        });
        if let Some(c) = cache_out {
            outs.push(c);
        }
        let mut n = json!({"op": op, "inputs": inputs, "outputs": outs});
        if stream != "main" {
            n["stream"] = json!(stream);
        }
        if !after.is_empty() {
            n["after"] = json!(after);
        }
        if let Some(g) = comm {
            n["comm"] = json!(g);
        }
        let idx = self.nodes.len();
        self.nodes.push(n);
        (idx, act)
    }
    fn output(&mut self, name: &str, id: usize) {
        self.outputs.insert(name.into(), json!(id));
    }
    fn build(&self) -> Graph {
        let ops = json!([
            {"name": "norm", "source": "/k/norm.cu", "inputs": ["bf16", "bf16"], "outputs": ["bf16"], "attrs": []},
            {"name": "add", "source": "/k/add.cu", "inputs": ["bf16", "bf16"], "outputs": ["bf16"], "attrs": [], "inplace": [[0, 0]]},
            {"name": "copy", "source": "/k/copy.cu", "inputs": ["bf16"], "outputs": ["bf16"], "attrs": []},
            {"name": "comm", "source": "/k/comm.cu", "inputs": ["bf16"], "outputs": ["bf16"], "attrs": [], "comm": true},
            {"name": "kv_write", "source": "/k/kvw.cu", "inputs": ["bf16"], "outputs": ["bf16"], "attrs": []},
            {"name": "kv_read", "source": "/k/kvr.cu", "inputs": ["bf16", "bf16"], "outputs": ["bf16"], "attrs": []},
        ]);
        let g =
            json!({"version": 3, "ops": ops, "tensors": self.tensors, "nodes": self.nodes, "outputs": self.outputs});
        Graph::from_json(&g.to_string()).unwrap()
    }
}

/// Exact transitive reachability oracle of a graph's dependency DAG: `reach[u][v]` is true iff
/// there is a non-empty directed dependency path from node `u` to node `v`.
fn exact_reachability(graph: &Graph) -> Vec<Vec<bool>> {
    use std::collections::HashMap;
    let nodes = graph.nodes();
    let tensors = graph.tensors();
    let n = nodes.len();
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut tail: HashMap<&str, usize> = HashMap::new();
    let mut last_comm: Option<usize> = None;
    let mut writer: HashMap<usize, usize> = HashMap::new();
    let mut readers: HashMap<usize, HashMap<&str, usize>> = HashMap::new();

    for (i, node) in nodes.iter().enumerate() {
        let s = node.stream.as_str();
        for &p in &node.after {
            edges[p].push(i);
        }
        if let Some(&t) = tail.get(s) {
            edges[t].push(i);
        }
        let mut r_caches = Vec::new();
        for &id in &node.inputs {
            let r = graph.root(id);
            match tensors[r].kind {
                TensorKind::Activation { producer } => edges[producer].push(i),
                TensorKind::Cache { .. } => r_caches.push(r),
                _ => {}
            }
        }
        let mut w_caches = Vec::new();
        for &id in &node.outputs {
            if matches!(tensors[id].kind, TensorKind::Cache { .. }) {
                w_caches.push(id);
            }
        }
        for &c in r_caches.iter().chain(&w_caches) {
            if let Some(&w) = writer.get(&c) {
                edges[w].push(i);
            }
        }
        for &c in &w_caches {
            if let Some(by_s) = readers.get(&c) {
                for &r in by_s.values() {
                    edges[r].push(i);
                }
            }
        }
        if node.comm.is_some() {
            if let Some(lc) = last_comm {
                edges[lc].push(i);
            }
        }
        tail.insert(s, i);
        if node.comm.is_some() {
            last_comm = Some(i);
        }
        for &c in &w_caches {
            writer.insert(c, i);
            readers.remove(&c);
        }
        for &c in &r_caches {
            if !w_caches.contains(&c) {
                readers.entry(c).or_default().insert(s, i);
            }
        }
    }

    let mut reach = vec![vec![false; n]; n];
    for u in (0..n).rev() {
        for &v in &edges[u] {
            reach[u][v] = true;
            let (before, after) = reach.split_at_mut(v);
            for (edge, follows) in before[u].iter_mut().zip(&after[0]) {
                *edge |= follows;
            }
        }
    }
    reach
}

/// Reachability reconstructed ONLY from same-stream order + `Schedule::waits`.
fn waits_reachability(schedule: &Schedule) -> Vec<Vec<bool>> {
    let n = schedule.node_stream.len();
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut prev: Vec<Option<usize>> = vec![None; schedule.stream_count()];
    for i in 0..n {
        let s = schedule.node_stream[i];
        if let Some(p) = prev[s] {
            edges[p].push(i);
        }
        for &w in &schedule.waits[i] {
            edges[w].push(i);
        }
        prev[s] = Some(i);
    }
    let mut reach = vec![vec![false; n]; n];
    for u in (0..n).rev() {
        for &v in &edges[u] {
            reach[u][v] = true;
            let (before, after) = reach.split_at_mut(v);
            for (edge, follows) in before[u].iter_mut().zip(&after[0]) {
                *edge |= follows;
            }
        }
    }
    reach
}

#[test]
fn pass_q_double_buffering_criterion() {
    // Minimal 4-hop Pass-Q graph from docs/plan.md §8:
    // Node 0 (main): produce Q0
    // Hop 0: Node 1 (link): exchange(Q0)->Q1; Node 2 (main): attn(Q0)->out0
    // Hop 1: Node 3 (link, after=[2]?): exchange(Q1)->Q2; Node 4 (main): attn(Q1)->out1
    // Hop 2: Node 5 (link, after=[4]?): exchange(Q2)->Q3; Node 6 (main): attn(Q2)->out2
    // Hop 3: Node 7 (main): attn(Q3)->out3
    let build_pass_q = |with_after: bool| {
        let mut g = MG::default();
        let x = g.input("x", json!(["T", H]));
        let (_, q0) = g.node(MG::COPY, &[x], Some(json!(["T", H])), None, "main", &[], None);
        let q0 = q0.unwrap();

        let mut qs = vec![q0];
        let mut prev_attn_node: Option<usize> = None;
        let mut outs = Vec::new();
        for hop in 0..4 {
            let cur_q = *qs.last().unwrap();
            if hop + 1 < 4 {
                let after = if with_after { prev_attn_node.into_iter().collect::<Vec<_>>() } else { vec![] };
                let (_, next_q) = g.node(MG::COMM, &[cur_q], Some(json!(["T", H])), None, "link", &after, Some("cp"));
                qs.push(next_q.unwrap());
            }
            let (attn_node, out) = g.node(MG::COPY, &[cur_q], Some(json!(["T", 1])), None, "main", &[], None);
            prev_attn_node = Some(attn_node);
            outs.push(out.unwrap());
        }
        for (i, &o) in outs.iter().enumerate() {
            g.output(&format!("out{i}"), o);
        }
        (g.build(), qs)
    };

    let (g_after, qs_after) = build_pass_q(true);
    let sched_after = Schedule::new(&g_after);
    assert_eq!(sched_after.streams, ["main", "link"]);
    // Q0 producer = 0, readers = 1 (done=[1,1]) and 2 (done=[2,0]) -> end = [2,1]
    // Q2 producer = 3 -> begin = [2,1]
    assert_eq!(sched_after.done[1], vec![1, 1]);
    assert_eq!(sched_after.done[2], vec![2, 0]);
    assert_eq!(sched_after.begin[3], vec![2, 1]);
    // Q2 exchange (node 3) and Attention_1 (node 4) can run in parallel
    assert!(!clock_le(&sched_after.done[3], &sched_after.begin[4]));
    assert!(!clock_le(&sched_after.done[4], &sched_after.begin[3]));
    // Q3 producer = 5 -> begin = [3,2]
    assert_eq!(sched_after.begin[5], vec![3, 2]);
    let plan_after = plan_activations_with_schedule(&g_after, &t_max(16), &[], &sched_after).unwrap();
    let off_after: Vec<u64> = qs_after.iter().map(|&id| plan_after.tensors[id].unwrap().offset).collect();
    assert_eq!(off_after[0], off_after[2], "Q2 should reuse Q0's slot: {off_after:?}");
    assert_eq!(off_after[1], off_after[3], "Q3 should reuse Q1's slot: {off_after:?}");
    assert_ne!(off_after[0], off_after[1], "Q0 and Q1 are alive together");

    let (g_no, qs_no) = build_pass_q(false);
    let sched_no = Schedule::new(&g_no);
    assert_eq!(sched_no.begin[3], vec![1, 1]);
    assert_eq!(sched_no.begin[5], vec![1, 2]);
    let plan_no = plan_activations_with_schedule(&g_no, &t_max(16), &[], &sched_no).unwrap();
    let off_no: Vec<u64> = qs_no.iter().map(|&id| plan_no.tensors[id].unwrap().offset).collect();
    let distinct: std::collections::HashSet<u64> = off_no.iter().copied().collect();
    assert_eq!(distinct.len(), 4, "without after, none of Q0..Q3 may be reused early: {off_no:?}");
}

#[test]
fn multi_stream_hazards_views_outputs_inplace_and_workspaces() {
    // Read-only parallelism + cache RAW/WAR/WAW + cross-stream view + output protection + parallel workspaces.
    let mut g = MG::default();
    let x = g.input("x", json!(["T", H]));
    let w = g.weight("w");
    let c = g.cache("l0");

    // 0 (main): h0 = norm(x, w)
    let (n0, h0) = g.node(MG::NORM, &[x, w], Some(json!(["T", H])), None, "main", &[], None);
    let h0 = h0.unwrap();
    let h0_view = g.view(h0, json!(0), json!(["T", H]), json!([H, 1]));
    // 1 (main): write cache c
    let (n1, _) = g.node(MG::CACHE_WRITE, &[h0], None, Some(c), "main", &[], None);
    // 2 (link): read cache c and read h0 via view (parallel with node 3!)
    let (n2, a) = g.node(MG::CACHE_READ, &[h0_view, c], Some(json!(["T", H])), None, "link", &[], None);
    let a = a.unwrap();
    // 3 (aux): read cache c and read h0 directly (parallel with node 2!)
    let (n3, b) = g.node(MG::CACHE_READ, &[h0, c], Some(json!(["T", H])), None, "aux", &[], None);
    let b = b.unwrap();
    // 4 (main): try inplace add(h0, h0_view) — MUST NOT be inplace (both concurrent readers n2/n3 AND same-node alias!)
    let (n4, bad_ip) = g.node(MG::ADD_INPLACE, &[h0, h0_view], Some(json!(["T", H])), None, "main", &[], None);
    let bad_ip = bad_ip.unwrap();
    // 5 (main): write cache c again — WAR must wait for BOTH n2 (link) and n3 (aux)!
    let (n5, _) = g.node(MG::CACHE_WRITE, &[bad_ip], None, Some(c), "main", &[], None);
    // 6 (main): inplace add(a, b) — both a and b are finished on link/aux before n5->n6!
    // Wait: a is output of n2, b is output of n3, n5 waited on n2 and n3 -> n6 sees a & b done!
    let (n6, out) = g.node(MG::ADD_INPLACE, &[a, b], Some(json!(["T", H])), None, "main", &[], None);
    let out = out.unwrap();
    // 7 (link): inplace add(out, x) — out is a graph output (via view), MUST NOT be overwritten!
    let out_view = g.view(out, json!(0), json!(["T", H]), json!([H, 1]));
    let (n7, after_out) = g.node(MG::ADD_INPLACE, &[out, x], Some(json!(["T", H])), None, "link", &[], None);
    let after_out = after_out.unwrap();

    g.output("out_view", out_view);
    g.output("after_out", after_out);
    let graph = g.build();
    let sched = Schedule::new(&graph);

    // Check read-only parallelism: n2 and n3 both wait on n1 (not on each other)
    assert_eq!(sched.waits[n2], vec![n1]);
    assert_eq!(sched.waits[n3], vec![n1]);
    assert!(!clock_le(&sched.done[n2], &sched.begin[n3]));
    assert!(!clock_le(&sched.done[n3], &sched.begin[n2]));
    // Check WAR: n5 waits on BOTH n2 and n3
    assert_eq!(sched.waits[n5], vec![n2, n3]);
    // Node 0 had no cross-stream wait needed because n1 on main is after n0 and n2/n3 wait on n1!
    assert_eq!(sched.record_event[n0], None);
    assert!(sched.record_event[n1].is_some());
    assert!(sched.record_event[n2].is_some());
    assert!(sched.record_event[n3].is_some());

    // Exact reachability matches vector clocks AND reconstructed wait DAG
    let reach = exact_reachability(&graph);
    assert_eq!(waits_reachability(&sched), reach);
    for (u, row) in reach.iter().enumerate() {
        for (v, &reached) in row.iter().enumerate() {
            assert_eq!(clock_le(&sched.done[u], &sched.begin[v]), reached, "pair ({u}, {v})");
        }
    }

    // Workspaces on parallel nodes n2 and n3 must not overlap; sequential nodes n5 and n6 can reuse
    let mut ws = vec![0u64; graph.nodes().len()];
    ws[n2] = 4096;
    ws[n3] = 4096;
    ws[n5] = 4096;
    ws[n6] = 4096;
    let plan = plan_activations_with_schedule(&graph, &t_max(16), &ws, &sched).unwrap();

    // Only n6 (out over a) is a legal inplace! n4 (alias + concurrent readers) and n7 (graph output) are NOT!
    assert_eq!(plan.inplace, vec![InplacePair { node: n6, output: out, input: a }]);
    assert_ne!(plan.tensors[bad_ip].unwrap().offset, plan.tensors[h0].unwrap().offset);
    assert_ne!(plan.tensors[after_out].unwrap().offset, plan.tensors[out].unwrap().offset);

    let ws2 = plan.workspaces[n2].unwrap();
    let ws3 = plan.workspaces[n3].unwrap();
    assert!(
        ws2.offset + ws2.capacity <= ws3.offset || ws3.offset + ws3.capacity <= ws2.offset,
        "parallel workspaces overlap: {ws2:?} vs {ws3:?}"
    );
    // n5 happens strictly after both n2 and n3, so ws[n5] can reuse memory; ws[n6] can reuse ws[n5]
    let ws5 = plan.workspaces[n5].unwrap();
    let ws6 = plan.workspaces[n6].unwrap();
    assert!(plan.size >= plan.lower_bound);
    let _ = (ws5, ws6, n4, n7);
}

#[test]
fn random_multi_stream_graphs_match_exact_reachability_oracle() {
    let mut state = 0x517cc1b727220a95u64;
    let mut next = |bound: u64| -> usize {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % bound) as usize
    };
    let stream_names = ["main", "link", "aux", "io"];

    for _case in 0..120 {
        let mut g = MG::default();
        let x = g.input("x", json!(["T", H]));
        let w = g.weight("w");
        let c0 = g.cache("c0");
        let c1 = g.cache("c1");
        let caches = [c0, c1];
        let mut avail: Vec<usize> = vec![x]; // activations + views + x
        let mut acts: Vec<usize> = Vec::new();
        let num_nodes = 4 + next(10);
        let num_streams = 2 + next(3); // 2..=4 streams
        let mut ws = Vec::with_capacity(num_nodes);

        for idx in 0..num_nodes {
            let stream = stream_names[next(num_streams as u64)];
            let mut after = Vec::new();
            if idx > 0 && next(3) == 0 {
                after.push(next(idx as u64));
            }
            if idx > 1 && next(5) == 0 {
                after.push(next(idx as u64));
            }
            let a = avail[next(avail.len() as u64)];
            let b = avail[next(avail.len() as u64)];
            let kind = next(6);
            let (_, made) = match kind {
                0 => g.node(MG::NORM, &[a, w], Some(json!(["T", H])), None, stream, &after, None),
                1 => g.node(MG::ADD_INPLACE, &[a, b], Some(json!(["T", H])), None, stream, &after, None),
                2 => g.node(MG::COPY, &[a], Some(json!(["T", H])), None, stream, &after, None),
                3 => g.node(MG::COMM, &[a], Some(json!(["T", H])), None, stream, &after, Some("tp")),
                4 => g.node(MG::CACHE_WRITE, &[a], None, Some(caches[next(2)]), stream, &after, None),
                _ => g.node(MG::CACHE_READ, &[a, caches[next(2)]], Some(json!(["T", H])), None, stream, &after, None),
            };
            if let Some(id) = made {
                acts.push(id);
                avail.push(id);
                if next(3) == 0 {
                    let v = g.view(id, json!(0), json!(["T", H]), json!([H, 1]));
                    avail.push(v);
                }
            }
            ws.push(if next(3) == 0 { ((1 + next(4)) as u64) * 512 } else { 0 });
        }
        if let Some(&last_act) = acts.last() {
            g.output("out0", last_act);
            if acts.len() > 2 {
                let pick = acts[next(acts.len() as u64)];
                let v = g.view(pick, json!(0), json!(["T", H]), json!([H, 1]));
                g.output("out_view", v);
            }
        }
        let graph = g.build();
        let sched = Schedule::new(&graph);
        let reach = exact_reachability(&graph);

        // 1. Vector clocks match exact transitive closure for every node pair
        for (u, row) in reach.iter().enumerate() {
            for (v, &reached) in row.iter().enumerate() {
                assert_eq!(clock_le(&sched.done[u], &sched.begin[v]), reached, "clock vs reach ({u}, {v})");
            }
        }
        // 2. Minimal waits + stream order reproduce the exact same transitive closure
        assert_eq!(waits_reachability(&sched), reach);

        let plan = plan_activations_with_schedule(&graph, &t_max(8), &ws, &sched).unwrap();
        assert!(plan.size >= plan.lower_bound);

        // 3. Verify every inplace pair is safe under exact reachability
        let output_roots: std::collections::HashSet<usize> =
            graph.outputs().values().map(|&id| graph.root(id)).collect();
        for pair in &plan.inplace {
            assert!(!output_roots.contains(&pair.input), "inplace overwrote graph output {pair:?}");
            let node = &graph.nodes()[pair.node];
            let uses_of_root = node.inputs.iter().filter(|&&id| graph.root(id) == pair.input).count();
            assert_eq!(uses_of_root, 1, "inplace aliased input in same node {pair:?}");
            for (u, other) in graph.nodes().iter().enumerate() {
                if u != pair.node && other.inputs.iter().any(|&id| graph.root(id) == pair.input) {
                    assert!(reach[u][pair.node], "inplace at {} races concurrent reader {u}", pair.node);
                }
            }
        }

        // 4. Verify no two buffers (activation groups or workspaces) that may execute concurrently share bytes
        // Collect (slot, producer_node, reader_nodes, is_graph_output) per activation tensor
        let mut act_users: Vec<Vec<usize>> = vec![Vec::new(); graph.tensors().len()];
        for (id, t) in graph.tensors().iter().enumerate() {
            if let TensorKind::Activation { producer } = t.kind {
                act_users[id].push(producer);
            }
        }
        for (i, node) in graph.nodes().iter().enumerate() {
            for &id in &node.inputs {
                let r = graph.root(id);
                if matches!(graph.tensors()[r].kind, TensorKind::Activation { .. }) {
                    act_users[r].push(i);
                }
            }
        }
        // Build union-find of explicitly merged inplace chains (sharing memory on purpose)
        let mut chain: Vec<usize> = (0..graph.tensors().len()).collect();
        for p in &plan.inplace {
            chain[p.output] = find(&mut chain, p.input);
        }
        let mut items = Vec::new();
        for (id, t) in graph.tensors().iter().enumerate() {
            if let TensorKind::Activation { producer } = t.kind {
                let s = plan.tensors[id].unwrap();
                items.push((
                    s,
                    producer,
                    act_users[id].clone(),
                    output_roots.contains(&id),
                    Some(find(&mut chain, id)),
                ));
            }
        }
        for (i, s) in plan.workspaces.iter().enumerate() {
            if let Some(s) = *s {
                items.push((s, i, vec![i], false, None));
            }
        }
        let strictly_before = |users_a: &[usize], is_out_a: bool, prod_b: usize| -> bool {
            !is_out_a && users_a.iter().all(|&u| reach[u][prod_b])
        };
        for i in 0..items.len() {
            for j in i + 1..items.len() {
                let (sa, pa, ref ua, oa, ca) = items[i];
                let (sb, pb, ref ub, ob, cb) = items[j];
                if ca.is_some() && ca == cb {
                    continue; // intentionally merged inplace chain (already verified above)
                }
                let bytes_overlap = sa.offset < sb.offset + sb.capacity && sb.offset < sa.offset + sa.capacity;
                if bytes_overlap {
                    assert!(
                        strictly_before(ua, oa, pb) || strictly_before(ub, ob, pa),
                        "concurrent buffers share memory: ({sa:?} prod={pa} users={ua:?} out={oa}) vs ({sb:?} prod={pb} users={ub:?} out={ob})"
                    );
                }
            }
        }
    }
}
