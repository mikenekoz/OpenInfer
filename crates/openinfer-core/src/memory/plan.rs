//! Planning one graph's activations.

use openinfer_api::graph::{Bindings, Graph, GraphError, TensorId, TensorKind};
use openinfer_api::memory::DEFAULT_ALIGN;

use super::layout::{layout, Buffer};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    #[error(transparent)]
    Graph(#[from] GraphError),
    #[error("{got} workspace sizes for {expected} nodes")]
    Workspaces { expected: usize, got: usize },
    #[error("tensor {id} is too large ({numel} elements)")]
    TooLarge { id: TensorId, numel: i64 },
    #[error("tensor {id} needs {bytes} bytes in this step but its slot holds {capacity}")]
    DoesNotFit { id: TensorId, bytes: u64, capacity: u64 },
}

/// A piece of the activation region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub offset: u64,
    /// Bytes: the largest the tensor (or every tensor sharing the slot) can be.
    pub capacity: u64,
}

/// An output that shares its input's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InplacePair {
    pub node: usize,
    pub output: TensorId,
    pub input: TensorId,
}

/// Where a graph's activations and workspaces live in the activation region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivationPlan {
    /// Bytes of activation region the graph needs.
    pub size: u64,
    /// The most bytes alive at any one time; `size` is never below it.
    pub lower_bound: u64,
    /// By tensor id: a slot for every activation, `None` for other tensors (a view uses its
    /// root tensor's slot).
    pub tensors: Vec<Option<Slot>>,
    /// By node: its workspace, `None` if it needs none.
    pub workspaces: Vec<Option<Slot>>,
    /// Outputs written over an input, as the op allows and the graph permits.
    pub inplace: Vec<InplacePair>,
}

/// Region size for graphs that share one activation region.
pub fn shared_size(plans: &[ActivationPlan]) -> u64 {
    plans.iter().map(|p| p.size).max().unwrap_or(0)
}

/// Plan `graph` for every step with `1 <= symbol <= max`.
///
/// `workspace_bytes`: each node's workspace for the largest inputs (from the op's
/// `oi_workspace`), or empty when no node needs one.
///
/// Time runs in steps of one node: 0 is before the first node, node `i` runs at `i + 1`,
/// `n + 1` is after the last. An activation is alive from its node to its last reader (a view
/// reading counts as reading it); graph outputs stay alive to `n + 1`. A workspace is alive
/// only while its node runs.
pub fn plan_activations(graph: &Graph, max: &Bindings, workspace_bytes: &[u64]) -> Result<ActivationPlan, PlanError> {
    let (tensors, nodes) = (graph.tensors(), graph.nodes());
    let n = nodes.len();
    if !workspace_bytes.is_empty() && workspace_bytes.len() != n {
        return Err(PlanError::Workspaces { expected: n, got: workspace_bytes.len() });
    }

    // the largest each activation can be
    let max_shapes = graph.max_shapes(max)?;
    let mut bytes = vec![0u64; tensors.len()];
    for (id, t) in tensors.iter().enumerate() {
        if matches!(t.kind, TensorKind::Activation { .. }) {
            let numel: i64 = max_shapes[id].iter().product(); // max_shapes checked it fits
            bytes[id] = t.dtype.storage_bytes(numel as u64).ok_or(PlanError::TooLarge { id, numel })?;
        }
    }

    // lifetimes
    let is_activation = |id: TensorId| matches!(tensors[id].kind, TensorKind::Activation { .. });
    let mut first = vec![0usize; tensors.len()];
    let mut last = vec![0usize; tensors.len()];
    for (id, t) in tensors.iter().enumerate() {
        if let TensorKind::Activation { producer } = t.kind {
            first[id] = producer + 1;
            last[id] = producer + 1;
        }
    }
    for (i, node) in nodes.iter().enumerate() {
        for &id in &node.inputs {
            let r = graph.root(id);
            if is_activation(r) {
                last[r] = last[r].max(i + 1);
            }
        }
    }
    for &id in graph.outputs().values() {
        let r = graph.root(id);
        if is_activation(r) {
            last[r] = n + 1;
        }
    }

    // in-place: an output takes its input's slot when nothing reads the input afterwards
    let mut group: Vec<TensorId> = (0..tensors.len()).collect();
    let mut inplace = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        for &(o, k) in &graph.ops()[node.op].inplace {
            let (output, input) = (node.outputs[o], node.inputs[k]);
            let only_reader = last[input] == i + 1
                && node.inputs.iter().enumerate().all(|(j, &other)| j == k || graph.root(other) != input);
            if is_activation(input) && is_activation(output) && only_reader {
                group[output] = find(&mut group, input);
                inplace.push(InplacePair { node: i, output, input });
            }
        }
    }

    // one buffer per group of activations, one per workspace
    let mut buffers: Vec<Buffer> = Vec::new();
    let mut buffer_of = vec![usize::MAX; tensors.len()];
    for id in (0..tensors.len()).filter(|&id| is_activation(id)) {
        let g = find(&mut group, id);
        if buffer_of[g] == usize::MAX {
            buffer_of[g] = buffers.len();
            buffers.push(Buffer { size: 0, align: DEFAULT_ALIGN, first: first[id], last: last[id] });
        }
        let b = &mut buffers[buffer_of[g]];
        b.size = b.size.max(bytes[id]);
        b.first = b.first.min(first[id]);
        b.last = b.last.max(last[id]);
        buffer_of[id] = buffer_of[g];
    }
    let workspace_base = buffers.len();
    for (i, &ws) in workspace_bytes.iter().enumerate() {
        buffers.push(Buffer { size: ws, align: DEFAULT_ALIGN, first: i + 1, last: i + 1 });
    }

    let l = layout(&buffers);
    let slot = |b: usize| Slot { offset: l.offsets[b], capacity: buffers[b].size };
    let tensor_slots = (0..tensors.len()).map(|id| is_activation(id).then(|| slot(buffer_of[id]))).collect();
    let mut workspaces = vec![None; n];
    for (i, &ws) in workspace_bytes.iter().enumerate() {
        if ws > 0 {
            workspaces[i] = Some(slot(workspace_base + i));
        }
    }
    Ok(ActivationPlan { size: l.size, lower_bound: l.lower_bound, tensors: tensor_slots, workspaces, inplace })
}

impl ActivationPlan {
    /// Check that every activation of one step (`shapes` from [`Graph::shapes`]) fits its
    /// slot. The planner's bounds guarantee it; this catches a graph and plan that do not
    /// belong together.
    pub fn check(&self, graph: &Graph, shapes: &[Vec<i64>]) -> Result<(), PlanError> {
        for (id, slot) in self.tensors.iter().enumerate() {
            let Some(slot) = slot else { continue };
            let numel: i64 = shapes[id].iter().product();
            let bytes =
                graph.tensors()[id].dtype.storage_bytes(numel as u64).ok_or(PlanError::TooLarge { id, numel })?;
            if bytes > slot.capacity {
                return Err(PlanError::DoesNotFit { id, bytes, capacity: slot.capacity });
            }
        }
        Ok(())
    }
}

/// Union-find root, with path halving.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[cfg(test)]
mod tests;
