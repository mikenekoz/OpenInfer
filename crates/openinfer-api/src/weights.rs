//! Weight manifests: how each graph weight is made from checkpoint tensors (docs/design.md 7.2.1).
//!
//! The model author declares a recipe next to each `oi.Parameter`; the controller compiles it
//! per rank into this data and ships it beside the graphs. A manifest is a flat list of
//! operations; an operation's inputs are outputs of earlier operations, named by
//! [`Value`] `(op, out)`. Every operation has one output except `Repack`. `targets` bind weight
//! names (as in the graphs' `TensorKind::Weight`) to values.
//!
//! The JSON format (version 1):
//! ```json
//! {"version": 1,
//!  "ops": [{"op": "source", "key": "model.layers.0.mlp.gate_proj.weight"},
//!          {"op": "slice", "x": [0, 0], "axis": 0, "start": 0, "end": 4608},
//!          {"op": "concat", "xs": [[1, 0], [3, 0]], "axis": 0},
//!          {"op": "reshape", "x": [4, 0], "shape": [8192, 4]},
//!          {"op": "permute", "x": [5, 0], "axes": [1, 0]},
//!          {"op": "cast", "x": [6, 0], "to": "f32"},
//!          {"op": "repack", "component": "...", "params": {}, "inputs": [[0, 0]], "outputs": 2}],
//!  "targets": [{"name": "layers.0.mlp.gate_up", "shape": [9216, 2560], "dtype": "bf16", "value": [2, 0]}]}
//! ```
//!
//! Only structural operations and casts: no arithmetic (a kernel applies things like `1 + w`
//! itself), so a manifest stays data that can be checked and hashed. Anything else is a
//! `repack` by a registered component (not available in M0).

use std::collections::HashSet;

use serde::Deserialize;

use crate::dtype::{DType, UnknownDType};

pub const WEIGHT_MANIFEST_VERSION: u32 = 1;

/// Output `out` of operation `op`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Deserialize)]
#[serde(from = "(u32, u16)")]
pub struct Value {
    pub op: u32,
    pub out: u16,
}

impl From<(u32, u16)> for Value {
    fn from((op, out): (u32, u16)) -> Self {
        Value { op, out }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LoadOp {
    /// A checkpoint tensor, by its name in the checkpoint.
    Source {
        key: String,
    },
    /// Elements `start..end` along `axis`.
    Slice {
        x: Value,
        axis: u32,
        start: i64,
        end: i64,
    },
    /// Joined along `axis`; every other dimension and the dtype agree.
    Concat {
        xs: Vec<Value>,
        axis: u32,
    },
    /// The same elements in row-major order, another shape.
    Reshape {
        x: Value,
        shape: Vec<i64>,
    },
    /// Output dimension `i` is input dimension `axes[i]`.
    Permute {
        x: Value,
        axes: Vec<u32>,
    },
    Cast {
        x: Value,
        to: DType,
    },
    /// A registered component makes `outputs` tensors from `inputs`.
    Repack {
        component: String,
        params: serde_json::Value,
        inputs: Vec<Value>,
        outputs: u16,
    },
}

/// A graph weight and the value that fills it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub name: String,
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub value: Value,
}

/// Shape and dtype of a value.
pub type Spec = (Vec<i64>, DType);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ManifestError {
    #[error("invalid weight manifest JSON: {0}")]
    Json(String),
    #[error("weight manifest version {0} is not supported (expected {WEIGHT_MANIFEST_VERSION})")]
    Version(u32),
    #[error("op {index}: {message}")]
    Op { index: usize, message: String },
    #[error("target {name:?}: {message}")]
    Target { name: String, message: String },
}

/// A structurally valid manifest: every reference points to an earlier op and an existing
/// output, target names are unique, repacks have at least one output.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightManifest {
    ops: Vec<LoadOp>,
    targets: Vec<Target>,
}

impl WeightManifest {
    pub fn from_json(text: &str) -> Result<Self, ManifestError> {
        let raw: RawManifest = serde_json::from_str(text).map_err(|e| ManifestError::Json(e.to_string()))?;
        if raw.version != WEIGHT_MANIFEST_VERSION {
            return Err(ManifestError::Version(raw.version));
        }

        let mut ops = Vec::with_capacity(raw.ops.len());
        for (index, op) in raw.ops.into_iter().enumerate() {
            let op = op.build(&ops).map_err(|message| ManifestError::Op { index, message })?;
            ops.push(op);
        }

        let mut targets = Vec::with_capacity(raw.targets.len());
        let mut names = HashSet::new();
        for t in raw.targets {
            let err = |message| ManifestError::Target { name: t.name.clone(), message };
            if t.name.is_empty() {
                return Err(err("target name is empty".into()));
            }
            if !names.insert(t.name.clone()) {
                return Err(err("duplicate target name".into()));
            }
            t.value.check(&ops).map_err(err)?;
            let dtype = t.dtype.parse().map_err(|e: UnknownDType| err(e.to_string()))?;
            targets.push(Target { name: t.name, shape: t.shape, dtype, value: t.value });
        }
        Ok(Self { ops, targets })
    }

    pub fn ops(&self) -> &[LoadOp] {
        &self.ops
    }

    pub fn targets(&self) -> &[Target] {
        &self.targets
    }

    pub fn target(&self, name: &str) -> Option<&Target> {
        self.targets.iter().find(|t| t.name == name)
    }

    /// Checkpoint keys the manifest reads, each once, in op order.
    pub fn sources(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        self.ops
            .iter()
            .filter_map(|op| match op {
                LoadOp::Source { key } if seen.insert(key.as_str()) => Some(key.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The spec of every op's outputs (`[op][out]`), given the checkpoint's tensors. Checks
    /// every op (sources exist, slice bounds, concat agreement, reshape element counts, permute
    /// axes, casts between float types or to the same type) and that every target's value has
    /// the target's shape and dtype. `Repack` is an error until components exist.
    pub fn infer(&self, source: &dyn Fn(&str) -> Option<Spec>) -> Result<Vec<Vec<Spec>>, ManifestError> {
        let mut specs = Vec::with_capacity(self.ops.len());
        for (index, op) in self.ops.iter().enumerate() {
            let spec = op.infer(&specs, source).map_err(|message| ManifestError::Op { index, message })?;
            specs.push(vec![spec]);
        }
        for t in &self.targets {
            let (shape, dtype) = t.value.spec(&specs);
            if t.shape != *shape || t.dtype != *dtype {
                return Err(ManifestError::Target {
                    name: t.name.clone(),
                    message: format!("expected {:?} {}, got {shape:?} {dtype}", t.shape, t.dtype),
                });
            }
        }
        Ok(specs)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawManifest {
    version: u32,
    ops: Vec<RawOp>,
    targets: Vec<RawTarget>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum RawOp {
    Source { key: String },
    Slice { x: Value, axis: u32, start: i64, end: i64 },
    Concat { xs: Vec<Value>, axis: u32 },
    Reshape { x: Value, shape: Vec<i64> },
    Permute { x: Value, axes: Vec<u32> },
    Cast { x: Value, to: String },
    Repack { component: String, params: serde_json::Value, inputs: Vec<Value>, outputs: u16 },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTarget {
    name: String,
    shape: Vec<i64>,
    dtype: String,
    value: Value,
}

impl RawOp {
    fn build(self, previous: &[LoadOp]) -> Result<LoadOp, String> {
        Ok(match self {
            Self::Source { key } => LoadOp::Source { key },
            Self::Slice { x, axis, start, end } => LoadOp::Slice { x: x.check(previous)?, axis, start, end },
            Self::Concat { xs, axis } => {
                for x in &xs {
                    x.check(previous)?;
                }
                LoadOp::Concat { xs, axis }
            }
            Self::Reshape { x, shape } => LoadOp::Reshape { x: x.check(previous)?, shape },
            Self::Permute { x, axes } => LoadOp::Permute { x: x.check(previous)?, axes },
            Self::Cast { x, to } => {
                let to = to.parse().map_err(|e: UnknownDType| e.to_string())?;
                LoadOp::Cast { x: x.check(previous)?, to }
            }
            Self::Repack { component, params, inputs, outputs } => {
                if outputs == 0 {
                    return Err("repack must have at least one output".into());
                }
                for x in &inputs {
                    x.check(previous)?;
                }
                LoadOp::Repack { component, params, inputs, outputs }
            }
        })
    }
}

impl Value {
    fn check(self, ops: &[LoadOp]) -> Result<Self, String> {
        let op = ops.get(self.op as usize).ok_or_else(|| format!("op {} is not available", self.op))?;
        let outputs = match op {
            LoadOp::Repack { outputs, .. } => *outputs,
            _ => 1,
        };
        if self.out >= outputs {
            return Err(format!("output {} is out of range for op {} with {outputs} outputs", self.out, self.op));
        }
        Ok(self)
    }

    fn spec(self, specs: &[Vec<Spec>]) -> &Spec {
        &specs[self.op as usize][self.out as usize]
    }
}

impl LoadOp {
    fn infer(&self, specs: &[Vec<Spec>], source: &dyn Fn(&str) -> Option<Spec>) -> Result<Spec, String> {
        match self {
            Self::Source { key } => source(key).ok_or_else(|| format!("source {key:?} is missing")),
            Self::Slice { x, axis, start, end } => {
                let (shape, dtype) = x.spec(specs);
                let axis = axis_index(*axis, shape)?;
                if *start < 0 || start >= end || *end > shape[axis] {
                    return Err(format!("slice {start}..{end} is invalid for axis {axis} of shape {shape:?}"));
                }
                if dtype.is_packed() {
                    // in elements: the slice starts on a byte, and so does every row of it; it
                    // ends on one unless it ends where the tensor does (the last byte is padded)
                    let per = 8 / dtype.bits() as i64;
                    let inner: i64 = shape[axis + 1..].iter().product();
                    let multiple_rows = shape[..axis].iter().product::<i64>() > 1;
                    let at_the_end = !multiple_rows && *end == shape[axis];
                    if (start * inner) % per != 0
                        || (!at_the_end && (end * inner) % per != 0)
                        || (multiple_rows && (shape[axis] * inner) % per != 0)
                    {
                        return Err(format!("packed slice {start}..{end} of {shape:?} is not byte-aligned"));
                    }
                }
                let mut shape = shape.clone();
                shape[axis] = end - start;
                Ok((shape, *dtype))
            }
            Self::Concat { xs, axis } => concat(xs, *axis, specs),
            Self::Reshape { x, shape } => {
                let (input, dtype) = x.spec(specs);
                if element_count(shape)? != element_count(input)? {
                    return Err(format!("reshape from {input:?} to {shape:?} changes the element count"));
                }
                Ok((shape.clone(), *dtype))
            }
            Self::Permute { x, axes } => permute(x.spec(specs), axes),
            Self::Cast { x, to } => {
                let (shape, dtype) = x.spec(specs);
                let float = |d: &DType| matches!(d, DType::F32 | DType::F16 | DType::BF16);
                if dtype != to && !(float(dtype) && float(to)) {
                    return Err(format!("cannot cast {dtype} to {to}"));
                }
                Ok((shape.clone(), *to))
            }
            Self::Repack { component, .. } => Err(format!("repack component {component} is not available")),
        }
    }
}

fn axis_index(axis: u32, shape: &[i64]) -> Result<usize, String> {
    let axis = axis as usize;
    if axis >= shape.len() {
        return Err(format!("axis {axis} is out of range for shape {shape:?}"));
    }
    Ok(axis)
}

fn element_count(shape: &[i64]) -> Result<u64, String> {
    if shape.iter().any(|&d| d <= 0) {
        return Err(format!("reshape dimensions must be positive, got {shape:?}"));
    }
    shape
        .iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
        .ok_or_else(|| format!("element count overflows for shape {shape:?}"))
}

fn concat(xs: &[Value], axis: u32, specs: &[Vec<Spec>]) -> Result<Spec, String> {
    let first = xs.first().ok_or("concat must have at least one input")?;
    let (shape, dtype) = first.spec(specs);
    let axis = axis_index(axis, shape)?;
    let mut length = 0i64;
    for x in xs {
        let (input, input_dtype) = x.spec(specs);
        if input_dtype != dtype {
            return Err(format!("concat dtypes differ: {dtype} and {input_dtype}"));
        }
        if shape.len() != input.len() || shape[..axis] != input[..axis] || shape[axis + 1..] != input[axis + 1..] {
            return Err(format!("concat shapes {shape:?} and {input:?} differ outside axis {axis}"));
        }
        if dtype.is_packed()
            && (input[axis] * shape[axis + 1..].iter().product::<i64>()) % (8 / dtype.bits() as i64) != 0
        {
            return Err(format!("packed concat input {input:?} is not byte-aligned along axis {axis}"));
        }
        length = length.checked_add(input[axis]).ok_or("concat axis length overflows")?;
    }
    let mut shape = shape.clone();
    shape[axis] = length;
    Ok((shape, *dtype))
}

fn permute((shape, dtype): &Spec, axes: &[u32]) -> Result<Spec, String> {
    if axes.len() != shape.len() {
        return Err(format!("permute needs {} axes, got {axes:?}", shape.len()));
    }
    let mut seen = vec![false; shape.len()];
    let mut output = Vec::with_capacity(shape.len());
    for &axis in axes {
        let i = axis_index(axis, shape)?;
        if seen[i] {
            return Err(format!("permute axis {axis} appears twice"));
        }
        seen[i] = true;
        output.push(shape[i]);
    }
    if dtype.is_packed() && axes.iter().enumerate().any(|(i, &a)| a as usize != i) {
        // whole rows of the last axis move: each must start on a byte, in any chunk of the output
        let last = shape.len() - 1;
        if axes[last] as usize != last {
            return Err(format!("packed permute {axes:?} must keep the last axis last"));
        }
        if shape[last] % (8 / dtype.bits() as i64) != 0 {
            return Err(format!("packed permute {axes:?} of {shape:?} moves rows that are not byte-aligned"));
        }
    }
    Ok((output, *dtype))
}

#[cfg(test)]
mod tests;
