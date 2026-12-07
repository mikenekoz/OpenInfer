//! Evaluating a manifest on the host: any box of any target, reading only what it needs
//! (docs/design.md 7.2.3).
//!
//! `eval(value, region)` maps the wanted box of an op's output back to boxes of its inputs:
//! - `Source`: read that box from the [`Source`].
//! - `Slice`: the same box shifted by `start` along `axis`.
//! - `Concat`: the box split across the inputs it overlaps along `axis`; results joined.
//! - `Cast`: the same box, converted (between f32, f16 and bf16, or to the same dtype).
//! - `Permute`: the box with its ranges permuted back; the result's data permuted.
//! - `Reshape`: when the box is a run of whole rows (only dimension 0 restricted, the rest full),
//!   it is a contiguous range of elements; if that range is whole rows of the input too, it maps
//!   to them. Otherwise the whole input is evaluated and the box is cut from it.
//!
//! Whenever an op evaluates more than the box it was asked for, the bytes it holds at once must
//! stay within the evaluator's budget, or it is an error naming the op.
//!
//! The loader evaluates each target in chunks of whole rows, so even a 1.27 GB embedding table
//! passes through a few MiB at a time.

use std::ops::Range;

use half::{bf16, f16};
use openinfer_api::dtype::DType;
use openinfer_api::weights::{LoadOp, ManifestError, Spec, Value, WeightManifest};

/// Where source tensors come from (a [`super::Checkpoint`], or a test double).
pub trait Source {
    fn spec(&self, key: &str) -> Option<Spec>;
    /// Bytes of box `region` of tensor `key`, row-major and packed.
    fn read(&self, key: &str, region: &[Range<i64>]) -> Result<Vec<u8>, WeightError>;
}

#[derive(Debug, thiserror::Error)]
pub enum WeightError {
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error(transparent)]
    Checkpoint(#[from] super::CheckpointError),
    #[error("op {op}: {message}")]
    Eval { op: usize, message: String },
    #[error("op {op}: evaluating it whole needs {bytes} bytes, over the budget of {budget}")]
    Budget { op: usize, bytes: u64, budget: u64 },
    #[error("weight {name:?}: {message}")]
    Weight { name: String, message: String },
}

/// A host tensor, row-major and packed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostTensor {
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub data: Vec<u8>,
}

pub struct Evaluator<'a> {
    manifest: &'a WeightManifest,
    source: &'a dyn Source,
    specs: Vec<Vec<Spec>>,
    budget: u64,
}

impl<'a> Evaluator<'a> {
    /// Check `manifest` against `source` ([`WeightManifest::infer`]). `budget`: the most bytes an
    /// op may hold beyond what it was asked for.
    pub fn new(manifest: &'a WeightManifest, source: &'a dyn Source, budget: u64) -> Result<Self, WeightError> {
        let specs = manifest.infer(&|key| source.spec(key))?;
        Ok(Self { manifest, source, specs, budget })
    }

    /// Spec of a value.
    pub fn spec(&self, v: Value) -> &Spec {
        &self.specs[v.op as usize][v.out as usize]
    }

    /// Box `region` of value `v`.
    pub fn eval(&self, v: Value, region: &[Range<i64>]) -> Result<HostTensor, WeightError> {
        let (shape, _) = self.spec(v);
        if region.len() != shape.len()
            || region.iter().zip(shape).any(|(r, &dim)| r.start < 0 || r.start > r.end || r.end > dim)
        {
            return Err(WeightError::Eval {
                op: v.op as usize,
                message: format!("box {region:?} does not fit {shape:?}"),
            });
        }
        self.eval_box(v, region)
    }

    /// Rows `rows` (of dimension 0) of target `target`, every other dimension whole.
    pub fn eval_rows(&self, target: usize, rows: Range<i64>) -> Result<HostTensor, WeightError> {
        let target = &self.manifest.targets()[target];
        let mut region = full_region(&target.shape);
        let Some(first) = region.first_mut() else {
            return Err(WeightError::Eval { op: target.value.op as usize, message: "a scalar has no rows".into() });
        };
        *first = rows;
        self.eval(target.value, &region)
    }

    fn eval_box(&self, v: Value, region: &[Range<i64>]) -> Result<HostTensor, WeightError> {
        let op = v.op as usize;
        let dtype = self.spec(v).1;
        let shape: Vec<_> = region.iter().map(|r| r.end - r.start).collect();
        let data = match &self.manifest.ops()[op] {
            LoadOp::Source { key } => self.source.read(key, region)?,
            LoadOp::Slice { x, axis, start, .. } => {
                let mut input = region.to_vec();
                let r = &mut input[*axis as usize];
                *r = r.start + start..r.end + start;
                return self.eval_box(*x, &input);
            }
            LoadOp::Concat { xs, axis } => self.concat(v, xs, *axis as usize, region, &shape)?,
            LoadOp::Cast { x, to } => cast(op, self.eval_box(*x, region)?, *to)?,
            LoadOp::Permute { x, axes } => {
                if dtype.is_packed() && axes.last().is_some_and(|&a| a as usize + 1 != axes.len()) {
                    return Err(WeightError::Eval { op, message: "packed permute must preserve the last axis".into() });
                }
                let mut input = region.to_vec();
                for (&axis, r) in axes.iter().zip(region) {
                    input[axis as usize] = r.clone();
                }
                let tensor = self.eval_box(*x, &input)?;
                if tensor.data.is_empty() {
                    return Ok(HostTensor { shape, ..tensor });
                }
                let strides = strides(&tensor.shape);
                let permuted: Vec<_> = axes.iter().map(|&a| strides[a as usize]).collect();
                gather(&tensor, &shape, &permuted, 0)
            }
            LoadOp::Reshape { x, shape: whole } => self.reshape(v, *x, whole, region, &shape)?,
            LoadOp::Repack { .. } => unreachable!("infer rejects repack"),
        };
        Ok(HostTensor { shape, dtype, data })
    }

    fn concat(
        &self,
        v: Value,
        xs: &[Value],
        axis: usize,
        region: &[Range<i64>],
        shape: &[i64],
    ) -> Result<Vec<u8>, WeightError> {
        if shape.contains(&0) {
            return Ok(Vec::new());
        }
        let dtype = self.spec(v).1;
        let mut data = vec![0; byte_len(v, shape, dtype)?];
        let outer = numel(&shape[..axis]);
        let inner = numel(&shape[axis + 1..]);
        let row = shape[axis] as usize * inner;
        let wanted = &region[axis];
        let mut input = region.to_vec();
        let mut base = 0;
        for &x in xs {
            let end = base + self.spec(x).0[axis];
            let start = wanted.start.max(base);
            let stop = wanted.end.min(end);
            if start < stop {
                input[axis] = start - base..stop - base;
                let part = self.eval_box(x, &input)?;
                let block = (stop - start) as usize * inner;
                let offset = (start - wanted.start) as usize * inner;
                for i in 0..outer {
                    copy_elements(dtype, &part.data, i * block, &mut data, i * row + offset, block);
                }
            }
            base = end;
        }
        Ok(data)
    }

    fn reshape(
        &self,
        v: Value,
        x: Value,
        whole: &[i64],
        region: &[Range<i64>],
        shape: &[i64],
    ) -> Result<Vec<u8>, WeightError> {
        if shape.contains(&0) {
            return Ok(Vec::new());
        }
        let (input_shape, dtype) = self.spec(x);
        let mut input = full_region(input_shape);
        if region.iter().zip(whole).skip(1).all(|(r, &dim)| *r == (0..dim)) {
            // A scalar has one implicit row of one element.
            let rows = region.first().cloned().unwrap_or(0..1);
            let inner = numel(whole.iter().skip(1));
            let input_inner = numel(input_shape.iter().skip(1));
            let start = rows.start as usize * inner;
            let end = rows.end as usize * inner;
            if start.is_multiple_of(input_inner) && end.is_multiple_of(input_inner) {
                if let Some(rows) = input.first_mut() {
                    *rows = (start / input_inner) as i64..(end / input_inner) as i64;
                }
                return Ok(self.eval_box(x, &input)?.data);
            }
        }
        let bytes = byte_len(v, input_shape, *dtype)? as u64;
        if bytes > self.budget {
            return Err(WeightError::Budget { op: v.op as usize, bytes, budget: self.budget });
        }
        let tensor = self.eval_box(x, &input)?;
        let strides = strides(whole);
        let offset = region.iter().zip(&strides).map(|(r, &s)| r.start as usize * s).sum();
        Ok(gather(&tensor, shape, &strides, offset))
    }
}

fn full_region(shape: &[i64]) -> Vec<Range<i64>> {
    shape.iter().map(|&d| 0..d).collect()
}

fn numel<'a>(dims: impl IntoIterator<Item = &'a i64>) -> usize {
    dims.into_iter().map(|&d| d as usize).product()
}

fn byte_len(v: Value, shape: &[i64], dtype: DType) -> Result<usize, WeightError> {
    shape
        .iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
        .and_then(|n| dtype.storage_bytes(n))
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| WeightError::Eval {
            op: v.op as usize,
            message: format!("byte count overflows for {shape:?} {dtype}"),
        })
}

fn strides(shape: &[i64]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    let mut stride = 1;
    for (slot, &dim) in strides.iter_mut().zip(shape).rev() {
        *slot = stride;
        stride *= dim as usize;
    }
    strides
}

// Walk the outer coordinates, copying the contiguous suffix in one block.
fn gather(input: &HostTensor, shape: &[i64], strides: &[usize], base: usize) -> Vec<u8> {
    let count = numel(shape);
    let mut data = vec![0; input.dtype.storage_bytes(count as u64).expect("box fits input") as usize];
    let mut block = 1;
    let mut outer = shape.len();
    while outer > 0 && strides[outer - 1] == block {
        outer -= 1;
        block *= shape[outer] as usize;
    }
    for dest in (0..count).step_by(block) {
        let mut index = dest / block;
        let mut source = base;
        for (&dim, &stride) in shape[..outer].iter().zip(strides).rev() {
            source += index % dim as usize * stride;
            index /= dim as usize;
        }
        copy_elements(input.dtype, &input.data, source, &mut data, dest, block);
    }
    data
}

fn copy_elements(dtype: DType, src: &[u8], mut from: usize, dst: &mut [u8], mut to: usize, mut len: usize) {
    if let Some(width) = dtype.element_bytes() {
        let width = width as usize;
        dst[to * width..(to + len) * width].copy_from_slice(&src[from * width..(from + len) * width]);
        return;
    }
    // Preserve neighboring nibbles at the ends and copy the interior in whole bytes.
    let nibble = |i: usize| (src[i / 2] >> (4 * (i % 2))) & 0xf;
    if to % 2 == 1 {
        dst[to / 2] = (dst[to / 2] & 0xf) | (nibble(from) << 4);
        from += 1;
        to += 1;
        len -= 1;
    }
    let pairs = len / 2;
    let bytes = &mut dst[to / 2..to / 2 + pairs];
    let source = &src[from / 2..];
    if from.is_multiple_of(2) {
        bytes.copy_from_slice(&source[..pairs]);
    } else {
        for (out, pair) in bytes.iter_mut().zip(source.windows(2)) {
            *out = (pair[0] >> 4) | (pair[1] << 4);
        }
    }
    if len % 2 == 1 {
        let last = &mut dst[to / 2 + pairs];
        *last = (*last & 0xf0) | nibble(from + pairs * 2);
    }
}

fn cast(op: usize, input: HostTensor, to: DType) -> Result<Vec<u8>, WeightError> {
    fn convert<const N: usize, const M: usize>(bytes: &[u8], f: impl Fn([u8; N]) -> [u8; M]) -> Vec<u8> {
        bytes.as_chunks::<N>().0.iter().copied().flat_map(f).collect()
    }

    let bytes = &input.data;
    use DType::{BF16, F16, F32};
    Ok(match (input.dtype, to) {
        (from, to) if from == to => input.data,
        (F32, F16) => convert(bytes, |b| f16::from_f32(f32::from_le_bytes(b)).to_le_bytes()),
        (F32, BF16) => convert(bytes, |b| bf16::from_f32(f32::from_le_bytes(b)).to_le_bytes()),
        (F16, F32) => convert(bytes, |b| f16::from_le_bytes(b).to_f32().to_le_bytes()),
        (BF16, F32) => convert(bytes, |b| bf16::from_le_bytes(b).to_f32().to_le_bytes()),
        (F16, BF16) => convert(bytes, |b| bf16::from_f32(f16::from_le_bytes(b).to_f32()).to_le_bytes()),
        (BF16, F16) => convert(bytes, |b| f16::from_f32(bf16::from_le_bytes(b).to_f32()).to_le_bytes()),
        (from, to) => return Err(WeightError::Eval { op, message: format!("unsupported cast from {from} to {to}") }),
    })
}

#[cfg(test)]
mod tests;
