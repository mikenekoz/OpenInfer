//! Graphs: what Python tracing hands to Rust.
//!
//! A graph is pure data: the op declarations it uses, a tensor table and a linear node
//! sequence. Shapes are expressions over the framework's step symbols (`T`, `B`, `P`), bound
//! to concrete values per step, for memory planning, or per CUDA Graph bucket.
//!
//! Tensors come in five kinds:
//! - `input`: fed by the executor every step (token ids, positions, ...). The framework's are named
//!   `oi.*`; one with an [`InputFill`] is the model's own, its values given with each request
//! - `weight`: model parameters, filled by the weight loader by name
//! - `activation`: written by exactly one node (SSA), memory assigned by the planner
//! - `view`: a strided window into a non-view tensor; no kernel, no memory of its own.
//!   Views are read-only in this version: they can be node inputs, not node outputs.
//! - `cache`: one part of one entry of a cache group ([`crate::cache`]), kept across steps.
//!   Its shape is one unit's; the kernel sees the whole pool, `[units, *shape]`. Any number of
//!   nodes may read or write it, in node order: as a node input it is read-only, as a node
//!   output it may be read and written. It is never a view's base nor a graph output.
//!
//! Each node carries its `scope` (the module path it was traced in, e.g. `layers.3.mlp.experts`)
//! and its `stage` (the layer group, e.g. `layers.3`), filled by the Python tracer: nodes are
//! named by scope in errors and traces, and consecutive nodes with equal stage form one group for
//! layer-level GPU timing. Neither string is ever parsed here.
//!
//! The JSON format (version 3; version 2 is also accepted with default stream and control edges)
//! is produced by `openinfer.trace` and can be saved to a file to reproduce an experiment.

mod expr;

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::cache::{CacheRef, CacheSpec};
use crate::dtype::DType;
use crate::ops::{AttrScalar, AttrSchema, AttrType, AttrValue, OpDecl};

pub use expr::{BinOp, Bindings, Expr, ExprError, Sym};

pub const GRAPH_VERSION: u32 = 3;
pub const MAIN_STREAM: &str = "main";

pub type TensorId = usize;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    #[error("invalid graph JSON: {0}")]
    Json(String),
    #[error("graph version {0} is not supported (this OpenInfer reads version {GRAPH_VERSION}): trace the model again with this version")]
    Version(u32),
    #[error("op {index}: {message}")]
    Op { index: usize, message: String },
    #[error("tensor {id}: {message}")]
    Tensor { id: TensorId, message: String },
    #[error("node {index} ({op}): {message}")]
    Node { index: usize, op: String, message: String },
    #[error("graph output {name:?}: {message}")]
    Output { name: String, message: String },
}

/// One tensor of the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub kind: TensorKind,
    pub shape: Vec<Expr>,
    pub dtype: DType,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorKind {
    Input {
        name: String,
        /// Set for the inputs the model defines itself.
        fill: Option<InputFill>,
    },
    Weight {
        name: String,
    },
    /// Written by node `producer`.
    Activation {
        producer: usize,
    },
    /// Elements `offset + sum(i_k * strides[k])` of tensor `of` (in elements).
    View {
        of: TensorId,
        offset: Expr,
        strides: Vec<Expr>,
    },
    /// Part `part` of entry `entry` of cache group `group`, by name.
    Cache {
        group: String,
        entry: String,
        part: String,
    },
}

/// An input the model defines: requests give its values, along with their prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputFill {
    /// The dimension that is `per`. The others are positive constants.
    pub axis: usize,
    /// [`Sym::T`]: a value for every token. [`Sym::B`]: a value for every request.
    pub per: Sym,
    /// What it holds where no value was given: one element, in the input's dtype.
    pub default: Vec<u8>,
    /// Generated tokens repeat the last value given instead (with [`Sym::T`]).
    pub repeat_last: bool,
}

/// Direction of a placement-generated point-to-point tensor transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferDirection {
    Send,
    Recv,
}

/// Placement-generated point-to-point transfer metadata on a [`Node`].
/// The peer position within the node's communication group is read from `attrs["peer"]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transfer {
    pub pair: u32,
    pub direction: TransferDirection,
}

/// One kernel call.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// Index into [`Graph::ops`].
    pub op: usize,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub attrs: Vec<(String, AttrValue)>,
    /// The module path the node was traced in; empty at the model's root.
    pub scope: String,
    /// The layer group; consecutive nodes with equal stage are one group.
    pub stage: String,
    /// The communication group the call runs in: given exactly when the op declares `comm`.
    pub comm: Option<String>,
    /// Placement-generated point-to-point transfer metadata, if any.
    pub transfer: Option<Transfer>,
    /// Logical stream name (`"main"` by default).
    pub stream: String,
    /// Control-dependency predecessor node indices, strictly less than this node's index.
    pub after: Vec<usize>,
}

/// A validated graph.
#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    ops: Vec<OpDecl>,
    tensors: Vec<TensorInfo>,
    nodes: Vec<Node>,
    outputs: BTreeMap<String, TensorId>,
}

impl Graph {
    /// Parse and validate a graph of the current version. The version is read first, so a graph
    /// from another version is reported as such rather than as missing or unknown fields.
    pub fn from_json(text: &str) -> Result<Graph, GraphError> {
        #[derive(Deserialize)]
        struct Version {
            version: u32,
        }
        let Version { version } = serde_json::from_str(text).map_err(|e| GraphError::Json(e.to_string()))?;
        if !(2..=GRAPH_VERSION).contains(&version) {
            return Err(GraphError::Version(version));
        }
        let raw: RawGraph = serde_json::from_str(text).map_err(|e| GraphError::Json(e.to_string()))?;
        build(raw)
    }

    /// `node 12 (linear_bf16 at layers.3.mlp.experts)`, for messages about node `n`.
    pub fn describe_node(&self, n: usize) -> String {
        let node = &self.nodes[n];
        format!("node {n} ({})", node_label(&self.ops[node.op].name, &node.scope))
    }

    pub fn ops(&self) -> &[OpDecl] {
        &self.ops
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn outputs(&self) -> &BTreeMap<String, TensorId> {
        &self.outputs
    }

    /// Input tensors by name.
    pub fn inputs(&self) -> impl Iterator<Item = (&str, TensorId)> {
        self.named(|k| matches!(k, TensorKind::Input { .. }))
    }

    /// Weight tensors by name.
    pub fn weights(&self) -> impl Iterator<Item = (&str, TensorId)> {
        self.named(|k| matches!(k, TensorKind::Weight { .. }))
    }

    fn named(&self, pick: impl Fn(&TensorKind) -> bool) -> impl Iterator<Item = (&str, TensorId)> {
        self.tensors.iter().enumerate().filter(move |(_, t)| pick(&t.kind)).map(|(id, t)| match &t.kind {
            TensorKind::Input { name, .. } | TensorKind::Weight { name } => (name.as_str(), id),
            _ => unreachable!(),
        })
    }

    /// Cache tensors in id order.
    pub fn caches(&self) -> impl Iterator<Item = (TensorId, &TensorInfo)> {
        self.tensors.iter().enumerate().filter(|(_, t)| matches!(t.kind, TensorKind::Cache { .. }))
    }

    /// Resolve every cache tensor against `spec`, checking its dtype and unit shape.
    pub fn resolve_caches(&self, spec: &CacheSpec) -> Result<Vec<(TensorId, CacheRef)>, GraphError> {
        self.caches()
            .map(|(id, t)| {
                let TensorKind::Cache { group, entry, part } = &t.kind else { unreachable!() };
                let err = |message: String| GraphError::Tensor { id, message };
                let r = spec.find(group, entry, part).ok_or_else(|| {
                    err(format!("cache part {group}/{entry}/{part} is not declared in the cache spec"))
                })?;
                let p = spec.part(r);
                let shape: Vec<i64> = t
                    .shape
                    .iter()
                    .map(|d| d.eval(&Bindings::default()))
                    .collect::<Result<_, _>>()
                    .map_err(|e| err(e.to_string()))?;
                if t.dtype != p.dtype || shape != p.shape {
                    return Err(err(format!(
                        "cache part {group}/{entry}/{part} is {} {:?} in the graph but {} {:?} in the cache spec",
                        t.dtype, shape, p.dtype, p.shape
                    )));
                }
                Ok((id, r))
            })
            .collect()
    }

    /// The tensor whose memory `id` uses: itself, or the tensor a view looks into.
    pub fn root(&self, id: TensorId) -> TensorId {
        match self.tensors[id].kind {
            TensorKind::View { of, .. } => of,
            _ => id,
        }
    }

    /// Symbols any shape uses.
    pub fn symbols(&self) -> Vec<Sym> {
        let mut out: Vec<Sym> = self
            .tensors
            .iter()
            .flat_map(|t| {
                let view = match &t.kind {
                    TensorKind::View { offset, strides, .. } => std::iter::once(offset).chain(strides).collect(),
                    _ => Vec::new(),
                };
                t.shape.iter().chain(view).flat_map(Expr::symbols).collect::<Vec<_>>()
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Concrete shapes of every tensor under `b`. Also checks that dimensions are not negative
    /// and that every view stays inside the tensor it looks into.
    pub fn shapes(&self, b: &Bindings) -> Result<Vec<Vec<i64>>, GraphError> {
        let mut shapes = Vec::with_capacity(self.tensors.len());
        for (id, t) in self.tensors.iter().enumerate() {
            let err = |message: String| GraphError::Tensor { id, message };
            let eval = |e: &Expr| e.eval(b).map_err(|x| err(x.to_string()));
            let shape: Vec<i64> = t.shape.iter().map(eval).collect::<Result<_, _>>()?;
            if let Some(d) = shape.iter().find(|&&d| d < 0) {
                return Err(err(format!("dimension {d} is negative in shape {shape:?}")));
            }
            numel(&shape).ok_or_else(|| err(format!("shape {shape:?} is too large")))?;
            if let TensorKind::View { of, offset, strides } = &t.kind {
                let base: &Vec<i64> = &shapes[*of]; // `of` < id, checked at build
                let base_numel = numel(base).expect("checked above");
                let offset = eval(offset)?;
                let strides: Vec<i64> = strides.iter().map(eval).collect::<Result<_, _>>()?;
                if offset < 0 || strides.iter().any(|&s| s < 0) {
                    return Err(err(format!("negative offset {offset} or strides {strides:?}")));
                }
                if !shape.contains(&0) {
                    let last = shape
                        .iter()
                        .zip(&strides)
                        .try_fold(offset, |acc, (&d, &s)| (d - 1).checked_mul(s).and_then(|x| acc.checked_add(x)));
                    match last {
                        Some(last) if last < base_numel => {}
                        _ => {
                            return Err(err(format!(
                                "view (offset {offset}, shape {shape:?}, strides {strides:?}) reaches past \
                                 tensor {of} of shape {base:?}"
                            )))
                        }
                    }
                }
            }
            shapes.push(shape);
        }
        Ok(shapes)
    }
}

impl Graph {
    /// An upper bound of every tensor's shape over all steps with `1 <= symbol <= max` (a
    /// step has at least one token and one sequence; a vision graph runs on at least one
    /// patch). Computed per dimension with interval arithmetic, so it holds for shapes like
    /// `T - B` too, where putting in the maximum of every symbol would come out too small.
    pub fn max_shapes(&self, max: &Bindings) -> Result<Vec<Vec<i64>>, GraphError> {
        let min = Bindings { t: max.t.map(|_| 1), b: max.b.map(|_| 1), p: max.p.map(|_| 1) };
        self.tensors
            .iter()
            .enumerate()
            .map(|(id, t)| {
                let err = |message: String| GraphError::Tensor { id, message };
                let shape: Vec<i64> = t
                    .shape
                    .iter()
                    .map(|d| {
                        let (_, hi) = d.range(&min, max).map_err(|e| err(e.to_string()))?;
                        if hi < 0 {
                            return Err(err(format!("dimension {d} is negative for every step")));
                        }
                        Ok(hi)
                    })
                    .collect::<Result<_, _>>()?;
                numel(&shape).ok_or_else(|| err(format!("shape {shape:?} is too large")))?;
                Ok(shape)
            })
            .collect()
    }
}

fn numel(shape: &[i64]) -> Option<i64> {
    shape.iter().try_fold(1i64, |acc, &d| acc.checked_mul(d))
}

// ---------------------------------------------------------------------------
// JSON format

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGraph {
    #[allow(dead_code)] // checked before parsing, by Graph::from_json
    version: u32,
    ops: Vec<RawOp>,
    tensors: Vec<RawTensor>,
    nodes: Vec<RawNode>,
    outputs: BTreeMap<String, TensorId>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawOp {
    name: String,
    source: PathBuf,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: Vec<(String, RawAttrType)>,
    /// `[[output, input], ...]`
    #[serde(default)]
    inplace: Vec<(usize, usize)>,
    #[serde(default)]
    link: Vec<String>,
    #[serde(default)]
    comm: bool,
    /// What the source declared when the model was traced. Python compares it when a graph is loaded.
    #[allow(dead_code)]
    #[serde(default)]
    declared: Option<String>,
}

/// `"f32"` or `["i32", 3]`
#[derive(Deserialize)]
#[serde(untagged)]
enum RawAttrType {
    Scalar(String),
    Array(String, usize),
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum RawTensor {
    /// `default` (and `after`, which only `"last"` can be) make it an input of the model's own.
    Input {
        id: TensorId,
        name: String,
        shape: Vec<RawDim>,
        dtype: String,
        #[serde(default)]
        default: Option<serde_json::Value>,
        #[serde(default)]
        after: Option<String>,
    },
    Weight {
        id: TensorId,
        name: String,
        shape: Vec<RawDim>,
        dtype: String,
    },
    Activation {
        id: TensorId,
        shape: Vec<RawDim>,
        dtype: String,
    },
    View {
        id: TensorId,
        of: TensorId,
        offset: RawDim,
        shape: Vec<RawDim>,
        strides: Vec<RawDim>,
        dtype: String,
    },
    Cache {
        id: TensorId,
        group: String,
        entry: String,
        part: String,
        shape: Vec<RawDim>,
        dtype: String,
    },
}

/// `2560` or `"T*2"`
#[derive(Deserialize)]
#[serde(untagged)]
enum RawDim {
    Int(i64),
    Text(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawNode {
    op: usize,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
    #[serde(default)]
    attrs: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    scope: String,
    #[serde(default)]
    stage: String,
    #[serde(default)]
    comm: Option<String>,
    #[serde(default)]
    transfer: Option<Transfer>,
    #[serde(default = "default_stream")]
    stream: String,
    #[serde(default)]
    after: Vec<usize>,
}

fn default_stream() -> String {
    MAIN_STREAM.to_owned()
}

/// An op name and where it was traced: `linear_bf16 at layers.3.mlp.experts` (just the op name
/// at the root).
fn node_label(op: &str, scope: &str) -> String {
    if scope.is_empty() {
        op.to_owned()
    } else {
        format!("{op} at {scope}")
    }
}

fn parse_dim(d: &RawDim) -> Result<Expr, ExprError> {
    match d {
        RawDim::Int(v) => Ok(Expr::Int(*v)),
        RawDim::Text(s) => Expr::parse(s),
    }
}

fn parse_scalar(s: &str) -> Option<AttrScalar> {
    Some(match s {
        "i32" => AttrScalar::I32,
        "i64" => AttrScalar::I64,
        "u32" => AttrScalar::U32,
        "f32" => AttrScalar::F32,
        "f64" => AttrScalar::F64,
        "bool" => AttrScalar::Bool,
        _ => return None,
    })
}

fn attr_value(v: &serde_json::Value) -> Option<AttrValue> {
    use serde_json::Value;
    Some(match v {
        Value::Bool(b) => AttrValue::Bool(*b),
        Value::Number(n) => match n.as_i64() {
            Some(i) => AttrValue::Int(i),
            None => AttrValue::Float(n.as_f64()?),
        },
        Value::Array(items) => AttrValue::List(items.iter().map(attr_value).collect::<Option<_>>()?),
        _ => return None,
    })
}

/// `value` as one element of `dtype`; `None` if it is not one (4-bit and FP8 types have none).
fn element(dtype: DType, value: &serde_json::Value) -> Option<Vec<u8>> {
    let int = || value.as_i64();
    let float = || value.as_f64().map(|v| v as f32).filter(|v| v.is_finite());
    Some(match dtype {
        DType::F32 => float()?.to_le_bytes().to_vec(),
        DType::F16 => half::f16::from_f32(float()?).to_le_bytes().to_vec(),
        DType::BF16 => half::bf16::from_f32(float()?).to_le_bytes().to_vec(),
        DType::I64 => int()?.to_le_bytes().to_vec(),
        DType::I32 => i32::try_from(int()?).ok()?.to_le_bytes().to_vec(),
        DType::I8 => i8::try_from(int()?).ok()?.to_le_bytes().to_vec(),
        DType::U8 => u8::try_from(int()?).ok()?.to_le_bytes().to_vec(),
        DType::Bool => vec![u8::from(value.as_bool()?)],
        _ => return None,
    })
}

fn input_fill(
    name: &str,
    shape: &[Expr],
    dtype: DType,
    default: Option<serde_json::Value>,
    after: Option<String>,
) -> Result<Option<InputFill>, String> {
    let Some(default) = default else {
        return if after.is_some() { Err(format!("input {name:?} has \"after\" but no default")) } else { Ok(None) };
    };
    if name.starts_with("oi.") {
        return Err(format!("input {name:?}: names starting with \"oi.\" are the framework's, which have no default"));
    }
    let bytes = element(dtype, &default).ok_or_else(|| format!("input {name:?}: {default} is not a {dtype} value"))?;
    let mut axes = shape.iter().enumerate().filter_map(|(i, d)| match d {
        Expr::Sym(s @ (Sym::T | Sym::B)) => Some((i, *s)),
        _ => None,
    });
    let constant = |d: &Expr| d.eval(&Bindings::default()).is_ok_and(|v| v > 0);
    let (Some((axis, per)), None) = (axes.next(), axes.next()) else {
        return Err(format!("input {name:?}: exactly one dimension must be T (a value per token) or B (per request)"));
    };
    if let Some(d) = shape.iter().enumerate().find_map(|(i, d)| (i != axis && !constant(d)).then_some(d)) {
        return Err(format!("input {name:?}: dimension {d} must be a positive constant"));
    }
    let repeat_last = match after.as_deref() {
        None => false,
        Some("last") if per == Sym::T => true,
        Some("last") => return Err(format!("input {name:?}: \"after\" is for inputs with a value per token")),
        Some(other) => return Err(format!("input {name:?}: \"after\" can only be \"last\", got {other:?}")),
    };
    Ok(Some(InputFill { axis, per, default: bytes, repeat_last }))
}

fn build(raw: RawGraph) -> Result<Graph, GraphError> {
    // ops
    let mut ops = Vec::with_capacity(raw.ops.len());
    for (index, op) in raw.ops.into_iter().enumerate() {
        let err = |message: String| GraphError::Op { index, message };
        let dtypes = |names: &[String]| -> Result<Vec<DType>, GraphError> {
            names.iter().map(|n| n.parse::<DType>().map_err(|e| err(e.to_string()))).collect()
        };
        let mut fields = Vec::with_capacity(op.attrs.len());
        for (name, ty) in &op.attrs {
            let ty = match ty {
                RawAttrType::Scalar(s) => parse_scalar(s).map(AttrType::Scalar),
                RawAttrType::Array(s, n) => parse_scalar(s).map(|s| AttrType::Array(s, *n)),
            }
            .ok_or_else(|| err(format!("attrs field {name:?} has an unknown type")))?;
            fields.push((name.clone(), ty));
        }
        let (mut outs, mut ins) = (HashSet::new(), HashSet::new());
        for &(o, i) in &op.inplace {
            if o >= op.outputs.len() || i >= op.inputs.len() {
                return Err(err(format!(
                    "inplace pair (output {o}, input {i}) is out of range ({} outputs, {} inputs)",
                    op.outputs.len(),
                    op.inputs.len()
                )));
            }
            if !outs.insert(o) || !ins.insert(i) {
                return Err(err(format!(
                    "inplace pair (output {o}, input {i}) reuses an output or input of another pair"
                )));
            }
        }
        if let Some(bad) = op.link.iter().find(|l| !crate::ops::valid_link_name(l)) {
            return Err(err(format!("link library {bad:?} is not a library name")));
        }
        ops.push(OpDecl {
            inputs: dtypes(&op.inputs)?,
            outputs: dtypes(&op.outputs)?,
            attrs: AttrSchema::new(fields).map_err(|e| err(e.to_string()))?,
            name: op.name,
            source: op.source,
            inplace: op.inplace,
            link: op.link,
            comm: op.comm,
        });
    }

    // tensors (activation producers are filled in while walking the nodes)
    const UNPRODUCED: usize = usize::MAX;
    let mut tensors = Vec::with_capacity(raw.tensors.len());
    let mut names = HashSet::new();
    let mut caches = HashSet::new();
    for (index, t) in raw.tensors.into_iter().enumerate() {
        let mut own = (None, None);
        let (id, kind, shape, dtype) = match t {
            RawTensor::Input { id, name, shape, dtype, default, after } => {
                own = (default, after);
                (id, Ok(TensorKind::Input { name, fill: None }), shape, dtype)
            }
            RawTensor::Weight { id, name, shape, dtype } => (id, Ok(TensorKind::Weight { name }), shape, dtype),
            RawTensor::Activation { id, shape, dtype } => {
                (id, Ok(TensorKind::Activation { producer: UNPRODUCED }), shape, dtype)
            }
            RawTensor::View { id, of, offset, shape, strides, dtype } => {
                let kind = (|| {
                    let offset = parse_dim(&offset)?;
                    let strides = strides.iter().map(parse_dim).collect::<Result<_, _>>()?;
                    Ok::<_, ExprError>(TensorKind::View { of, offset, strides })
                })();
                (id, kind, shape, dtype)
            }
            RawTensor::Cache { id, group, entry, part, shape, dtype } => {
                (id, Ok(TensorKind::Cache { group, entry, part }), shape, dtype)
            }
        };
        let err = |message: String| GraphError::Tensor { id, message };
        if id != index {
            return Err(err(format!("tensor ids must be 0, 1, 2, ... in order; found {id} at position {index}")));
        }
        let mut kind = kind.map_err(|e| err(e.to_string()))?;
        let shape: Vec<Expr> = shape.iter().map(parse_dim).collect::<Result<_, _>>().map_err(|e| err(e.to_string()))?;
        let dtype: DType = dtype.parse().map_err(|e: crate::dtype::UnknownDType| err(e.to_string()))?;
        if let TensorKind::Input { name, fill } = &mut kind {
            *fill = input_fill(name, &shape, dtype, own.0, own.1).map_err(err)?;
        }
        match &kind {
            TensorKind::Input { name, .. } | TensorKind::Weight { name } => {
                let what = if matches!(kind, TensorKind::Input { .. }) { "input" } else { "weight" };
                if !names.insert((what, name.clone())) {
                    return Err(err(format!("{what} name {name:?} is used twice")));
                }
            }
            TensorKind::View { of, strides, .. } => {
                if *of >= id {
                    return Err(err(format!("view of tensor {of}, which is not defined before it")));
                }
                let base: &TensorInfo = &tensors[*of];
                if matches!(base.kind, TensorKind::View { .. }) {
                    return Err(err(format!("view of view {of}; views must point at the underlying tensor")));
                }
                if matches!(base.kind, TensorKind::Cache { .. }) {
                    return Err(err(format!("view of cache tensor {of}; pass the cache tensor itself")));
                }
                if base.dtype != dtype {
                    return Err(err(format!("view has dtype {dtype} but tensor {of} is {}", base.dtype)));
                }
                if strides.len() != shape.len() {
                    return Err(err(format!("{} strides for {} dimensions", strides.len(), shape.len())));
                }
            }
            TensorKind::Cache { group, entry, part } => {
                if !caches.insert((group.clone(), entry.clone(), part.clone())) {
                    return Err(err(format!("cache part {group}/{entry}/{part} has two tensors")));
                }
                if shape.iter().any(|d| !d.symbols().is_empty()) {
                    return Err(err("a cache tensor's shape is one unit's and cannot use step symbols".into()));
                }
            }
            TensorKind::Activation { .. } => {}
        }
        tensors.push(TensorInfo { kind, shape, dtype });
    }

    // nodes, in order: every input must be available, every output is produced exactly once
    let root = |tensors: &[TensorInfo], id: TensorId| match tensors[id].kind {
        TensorKind::View { of, .. } => of,
        _ => id,
    };
    let available = |tensors: &[TensorInfo], id: TensorId| match tensors[root(tensors, id)].kind {
        TensorKind::Activation { producer } => producer != UNPRODUCED,
        _ => true,
    };
    let mut nodes = Vec::with_capacity(raw.nodes.len());
    let mut transfer_pairs = HashSet::new();
    for (index, n) in raw.nodes.into_iter().enumerate() {
        let decl = ops.get(n.op).ok_or_else(|| GraphError::Node {
            index,
            op: format!("#{}", n.op),
            message: format!("op index {} out of range ({} ops)", n.op, ops.len()),
        })?;
        let err = |message: String| GraphError::Node { index, op: node_label(&decl.name, &n.scope), message };
        for (what, ids, declared) in [("input", &n.inputs, &decl.inputs), ("output", &n.outputs, &decl.outputs)] {
            if ids.len() != declared.len() {
                return Err(err(format!("{} {what}s, the op declares {}", ids.len(), declared.len())));
            }
            for (i, (&id, &want)) in ids.iter().zip(declared.iter()).enumerate() {
                let t =
                    tensors.get(id).ok_or_else(|| err(format!("{what} {i} is tensor {id}, which does not exist")))?;
                if t.dtype != want {
                    return Err(err(format!("{what} {i} is tensor {id} of dtype {}, the op declares {want}", t.dtype)));
                }
            }
        }
        for &id in &n.inputs {
            if !available(&tensors, id) {
                return Err(err(format!("input tensor {id} is used before any node writes it")));
            }
        }
        for (i, &id) in n.outputs.iter().enumerate() {
            if n.outputs[..i].contains(&id) {
                return Err(err(format!("output tensor {id} is passed twice")));
            }
            match &mut tensors[id].kind {
                TensorKind::Activation { producer } if *producer == UNPRODUCED => *producer = index,
                TensorKind::Activation { producer } => {
                    return Err(err(format!("output tensor {id} is already written by node {producer}")));
                }
                TensorKind::Cache { .. } => {
                    if n.inputs.contains(&id) {
                        return Err(err(format!(
                            "cache tensor {id} is both an input and an output; as an output it may also be read"
                        )));
                    }
                }
                _ => return Err(err(format!("output tensor {id} is not an activation or a cache tensor"))),
            }
        }
        let attrs: Vec<(String, AttrValue)> = n
            .attrs
            .iter()
            .map(|(k, v)| {
                attr_value(v)
                    .map(|v| (k.clone(), v))
                    .ok_or_else(|| err(format!("attrs value {k:?} is not a number, bool or list")))
            })
            .collect::<Result<_, _>>()?;
        decl.attrs.pack(attrs.iter().cloned()).map_err(|e| err(e.to_string()))?;
        let comm = match (decl.comm, n.comm) {
            (true, Some(g)) if !g.is_empty() => Some(g),
            (true, Some(_)) => return Err(err("comm group name must not be empty".into())),
            (true, None) => return Err(err("op declares comm, but node has no comm group".into())),
            (false, Some(g)) => return Err(err(format!("node sets comm group {g:?}, but op does not declare comm"))),
            (false, None) => None,
        };
        if let Some(tr) = n.transfer {
            if comm.is_none() {
                return Err(err("transfer node must declare comm".into()));
            }
            match attrs.iter().find(|(k, _)| k == "peer") {
                Some((_, AttrValue::Int(p))) if *p >= 0 => {}
                _ => return Err(err("transfer node requires non-negative integer attribute \"peer\"".into())),
            }
            match tr.direction {
                TransferDirection::Send if n.inputs.len() != 1 || n.outputs.len() != 1 => {
                    return Err(err("transfer send node must have 1 input and 1 output".into()));
                }
                TransferDirection::Recv if !n.inputs.is_empty() || n.outputs.len() != 1 => {
                    return Err(err("transfer recv node must have 0 inputs and 1 output".into()));
                }
                _ => {}
            }
            if !transfer_pairs.insert(tr.pair) {
                return Err(err(format!("transfer pair {} appears more than once in this graph", tr.pair)));
            }
        }
        if n.stream.is_empty() {
            return Err(err("stream name must not be empty".into()));
        }
        let mut after = n.after;
        for &pred in &after {
            if pred >= index {
                return Err(err(format!("after predecessor {pred} must be earlier than node {index}")));
            }
        }
        after.sort_unstable();
        after.dedup();
        nodes.push(Node {
            op: n.op,
            inputs: n.inputs,
            outputs: n.outputs,
            attrs,
            scope: n.scope,
            stage: n.stage,
            comm,
            transfer: n.transfer,
            stream: n.stream,
            after,
        });
    }

    for (id, t) in tensors.iter().enumerate() {
        if let TensorKind::Activation { producer: UNPRODUCED } = t.kind {
            return Err(GraphError::Tensor { id, message: "activation is never written by any node".into() });
        }
    }
    for (name, &id) in &raw.outputs {
        if id >= tensors.len() {
            return Err(GraphError::Output { name: name.clone(), message: format!("tensor {id} does not exist") });
        }
        if matches!(tensors[id].kind, TensorKind::Cache { .. }) {
            return Err(GraphError::Output { name: name.clone(), message: format!("tensor {id} is a cache tensor") });
        }
    }

    Ok(Graph { ops, tensors, nodes, outputs: raw.outputs })
}

#[cfg(test)]
mod tests;
