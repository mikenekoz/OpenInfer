// a box of a 1-D tensor is a one-element array of ranges
#![allow(clippy::single_range_in_vec_init)]

use super::*;
use serde_json::{json, Value as Json};
use std::cell::RefCell;
use std::collections::BTreeMap;

struct Tensors {
    tensors: BTreeMap<&'static str, HostTensor>,
    reads: RefCell<Vec<(String, Vec<Range<i64>>)>>,
}

impl Tensors {
    fn new(tensors: impl IntoIterator<Item = (&'static str, HostTensor)>) -> Self {
        Self { tensors: tensors.into_iter().collect(), reads: RefCell::default() }
    }
}

impl Source for Tensors {
    fn spec(&self, key: &str) -> Option<Spec> {
        self.tensors.get(key).map(|t| (t.shape.clone(), t.dtype))
    }

    fn read(&self, key: &str, region: &[Range<i64>]) -> Result<Vec<u8>, WeightError> {
        self.reads.borrow_mut().push((key.to_owned(), region.to_vec()));
        let t = &self.tensors[key];
        assert_eq!(region.len(), t.shape.len());
        let mut data = Vec::new();
        let mut elements = 0;
        for i in 0..t.shape.iter().product::<i64>() as usize {
            let mut index = i;
            let inside = t.shape.iter().zip(region).rev().all(|(&dim, r)| {
                let coordinate = index % dim as usize;
                index /= dim as usize;
                r.contains(&(coordinate as i64))
            });
            if !inside {
                continue;
            }
            if let Some(width) = t.dtype.element_bytes() {
                let width = width as usize;
                data.extend_from_slice(&t.data[i * width..(i + 1) * width]);
            } else {
                let value = (t.data[i / 2] >> (4 * (i % 2))) & 15;
                if elements % 2 == 0 {
                    data.push(value);
                } else {
                    *data.last_mut().unwrap() |= value << 4;
                }
            }
            elements += 1;
        }
        Ok(data)
    }
}

fn manifest(ops: Json, shape: &[i64], dtype: DType) -> WeightManifest {
    let last = ops.as_array().unwrap().len() - 1;
    let target = json!({"name": "weight", "shape": shape, "dtype": dtype.name(), "value": [last, 0]});
    WeightManifest::from_json(&json!({"version": 1, "ops": ops, "targets": [target]}).to_string()).unwrap()
}

fn floats(shape: &[i64], values: impl IntoIterator<Item = i32>) -> HostTensor {
    let data = values.into_iter().flat_map(|n| (n as f32).to_le_bytes()).collect();
    HostTensor { shape: shape.to_vec(), dtype: DType::F32, data }
}

fn bfloats(shape: &[i64], values: impl IntoIterator<Item = i32>) -> HostTensor {
    let data = values.into_iter().flat_map(|n| bf16::from_f32(n as f32).to_le_bytes()).collect();
    HostTensor { shape: shape.to_vec(), dtype: DType::BF16, data }
}

#[test]
fn concat_slice_cast_reads_overlaps_and_streams_rows() {
    let source = Tensors::new([("a", floats(&[4, 3], 0..12)), ("b", floats(&[4, 2], 40..48))]);
    let m = manifest(
        json!([
            {"op": "source", "key": "a"}, {"op": "source", "key": "b"},
            {"op": "concat", "xs": [[0, 0], [1, 0]], "axis": 1},
            {"op": "slice", "x": [2, 0], "axis": 1, "start": 1, "end": 5},
            {"op": "cast", "x": [3, 0], "to": "bf16"}
        ]),
        &[4, 4],
        DType::BF16,
    );
    let eval = Evaluator::new(&m, &source, 0).unwrap();
    let value = m.targets()[0].value;
    assert_eq!(eval.eval(value, &[1..3, 1..3]).unwrap(), bfloats(&[2, 2], [5, 42, 8, 44]));
    assert_eq!(source.reads.take(), [("a".into(), vec![1..3, 2..3]), ("b".into(), vec![1..3, 0..1])]);
    assert_eq!(eval.eval(value, &[2..4, 2..4]).unwrap(), bfloats(&[2, 2], [44, 45, 46, 47]));
    assert_eq!(source.reads.take(), [("b".into(), vec![2..4, 0..2])]);

    let whole = eval.eval_rows(0, 0..4).unwrap();
    assert_eq!(whole, bfloats(&[4, 4], [1, 2, 40, 41, 4, 5, 42, 43, 7, 8, 44, 45, 10, 11, 46, 47]));
    let chunks: Vec<_> =
        [0..1, 1..3, 3..4].into_iter().flat_map(|rows| eval.eval_rows(0, rows).unwrap().data).collect();
    assert_eq!(chunks, whole.data);
}

#[test]
fn casts_between_float_formats_round_ties_to_even() {
    use DType::{BF16, F16, F32};
    let f32s = |values: [f32; 2]| values.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    let words = |values: [u16; 2]| values.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
    for (from, to, data, expected) in [
        (F32, F16, f32s([1.0 + 1.0 / 2048.0, 1.0 + 3.0 / 2048.0]), words([0x3c00, 0x3c02])),
        (F32, BF16, f32s([1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0]), words([0x3f80, 0x3f82])),
        (F16, F32, words([0xbe00, 0x3400]), f32s([-1.5, 0.25])),
        (BF16, F32, words([0xbfc0, 0x3e80]), f32s([-1.5, 0.25])),
        (F16, BF16, words([0xbe00, 0x3400]), words([0xbfc0, 0x3e80])),
        (BF16, F16, words([0xbfc0, 0x3e80]), words([0xbe00, 0x3400])),
        (DType::I8, DType::I8, vec![0xff, 0x03], vec![0xff, 0x03]),
    ] {
        let source = Tensors::new([("a", HostTensor { shape: vec![2], dtype: from, data })]);
        let ops = json!([{"op": "source", "key": "a"}, {"op": "cast", "x": [0, 0], "to": to.name()}]);
        let m = manifest(ops, &[2], to);
        let result = Evaluator::new(&m, &source, 0).unwrap().eval_rows(0, 0..2).unwrap();
        assert_eq!(result, HostTensor { shape: vec![2], dtype: to, data: expected }, "{from} to {to}");
    }
}

#[test]
fn permute_reads_the_inverse_box() {
    let source = Tensors::new([("a", bfloats(&[2, 3, 4], 0..24))]);
    let m = manifest(
        json!([
            {"op": "source", "key": "a"}, {"op": "permute", "x": [0, 0], "axes": [2, 0, 1]}
        ]),
        &[4, 2, 3],
        DType::BF16,
    );
    let result = Evaluator::new(&m, &source, 0).unwrap().eval((1, 0).into(), &[1..3, 0..2, 1..3]).unwrap();
    assert_eq!(result, bfloats(&[2, 2, 2], [5, 9, 17, 21, 6, 10, 18, 22]));
    assert_eq!(source.reads.take(), [("a".into(), vec![0..2, 1..3, 1..3])]);
}

#[test]
fn packed_permute_preserves_the_last_axis() {
    let data = vec![0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe];
    let source = Tensors::new([("a", HostTensor { shape: vec![2, 2, 4], dtype: DType::U4, data })]);
    let m = manifest(
        json!([
            {"op": "source", "key": "a"}, {"op": "permute", "x": [0, 0], "axes": [1, 0, 2]}
        ]),
        &[2, 2, 4],
        DType::U4,
    );
    let eval = Evaluator::new(&m, &source, 0).unwrap();
    let result = eval.eval((1, 0).into(), &[0..2, 0..2, 1..4]).unwrap();
    assert_eq!(result.data, [0x21, 0x93, 0xba, 0x65, 0xd7, 0xfe]);
    // moving the last axis is refused when the manifest is checked, before any read
    let m = manifest(
        json!([
            {"op": "source", "key": "a"}, {"op": "permute", "x": [0, 0], "axes": [2, 0, 1]}
        ]),
        &[4, 2, 2],
        DType::U4,
    );
    assert!(matches!(Evaluator::new(&m, &source, 0), Err(WeightError::Manifest(_))));
}

#[test]
fn packed_concat_and_reshape_copy_across_byte_boundaries() {
    let source =
        Tensors::new([("a", HostTensor { shape: vec![2, 4], dtype: DType::I4, data: vec![0x10, 0x32, 0x54, 0x76] })]);
    let m = manifest(
        json!([
            {"op": "source", "key": "a"}, {"op": "concat", "xs": [[0, 0], [0, 0]], "axis": 1},
            {"op": "reshape", "x": [1, 0], "shape": [4, 4]}
        ]),
        &[4, 4],
        DType::I4,
    );
    let eval = Evaluator::new(&m, &source, 8).unwrap();
    assert_eq!(eval.eval((1, 0).into(), &[0..2, 1..6]).unwrap().data, [0x21, 0x03, 0x51, 0x76, 0x54]);
    assert_eq!(eval.eval((2, 0).into(), &[1..4, 1..4]).unwrap().data, [0x21, 0x53, 0x76, 0x65, 0x07]);
}

#[test]
fn unsupported_float_cast_is_refused_before_reading() {
    let source = Tensors::new([("a", floats(&[2], 0..2))]);
    let m = manifest(
        json!([
            {"op": "source", "key": "a"}, {"op": "cast", "x": [0, 0], "to": "f8e4m3"}
        ]),
        &[2],
        DType::F8E4M3,
    );
    // refused when the manifest is checked: the same casts the evaluator does
    assert!(matches!(Evaluator::new(&m, &source, 0), Err(WeightError::Manifest(_))));
}

#[test]
fn reshape_maps_rows_and_checks_whole_input_budget_before_reading() {
    let source = Tensors::new([("a", floats(&[6, 4], 0..24))]);
    let m = manifest(
        json!([
            {"op": "source", "key": "a"}, {"op": "reshape", "x": [0, 0], "shape": [4, 2, 3]}
        ]),
        &[4, 2, 3],
        DType::F32,
    );
    let eval = Evaluator::new(&m, &source, 0).unwrap();
    assert_eq!(eval.eval_rows(0, 2..4).unwrap(), floats(&[2, 2, 3], 12..24));
    assert_eq!(source.reads.take(), [("a".into(), vec![3..6, 0..4])]);
    assert_eq!(eval.eval_rows(0, 1..1).unwrap(), floats(&[0, 2, 3], []));
    assert!(source.reads.take().is_empty());

    for (region, expected) in [
        ([1..2, 0..2, 0..3], floats(&[1, 2, 3], 6..12)),
        ([1..3, 0..2, 1..3], floats(&[2, 2, 2], [7, 8, 10, 11, 13, 14, 16, 17])),
    ] {
        let value = m.targets()[0].value;
        let over = Evaluator::new(&m, &source, 95).unwrap();
        assert!(matches!(over.eval(value, &region), Err(WeightError::Budget { op: 1, bytes: 96, budget: 95 })));
        assert!(source.reads.take().is_empty());
        let fits = Evaluator::new(&m, &source, 96).unwrap();
        assert_eq!(fits.eval(value, &region).unwrap(), expected);
        assert_eq!(source.reads.take(), [("a".into(), vec![0..6, 0..4])]);
    }
}

#[test]
fn deinterleaves_q_proj_by_head() {
    let source = Tensors::new([("q_proj", floats(&[128, 3], 0..384))]);
    let m = manifest(
        json!([
            {"op": "source", "key": "q_proj"}, {"op": "reshape", "x": [0, 0], "shape": [16, 2, 4, 3]},
            {"op": "permute", "x": [1, 0], "axes": [1, 0, 2, 3]}, {"op": "reshape", "x": [2, 0], "shape": [128, 3]}
        ]),
        &[128, 3],
        DType::F32,
    );
    let mut expected = Vec::new();
    for half in 0..2 {
        for head in 0..16 {
            let first = 24 * head + 12 * half;
            expected.extend(first..first + 12);
        }
    }
    let eval = Evaluator::new(&m, &source, 384 * 4).unwrap();
    assert_eq!(eval.eval_rows(0, 0..128).unwrap(), floats(&[128, 3], expected.iter().copied()));
    assert_eq!(eval.eval_rows(0, 60..68).unwrap(), floats(&[8, 3], expected[180..204].iter().copied()));
}

#[test]
fn scalar_reshape_and_permute_preserve_data_and_eval_rows_errors() {
    let source = Tensors::new([("a", floats(&[], [42]))]);
    let m = manifest(
        json!([
            {"op": "source", "key": "a"}, {"op": "reshape", "x": [0, 0], "shape": [1, 1]},
            {"op": "reshape", "x": [1, 0], "shape": []}, {"op": "permute", "x": [2, 0], "axes": []}
        ]),
        &[],
        DType::F32,
    );
    let eval = Evaluator::new(&m, &source, 0).unwrap();
    assert_eq!(eval.eval((3, 0).into(), &[]).unwrap(), floats(&[], [42]));
    assert!(matches!(eval.eval_rows(0, 0..1), Err(WeightError::Eval { op: 3, .. })));
}

#[test]
fn invalid_regions_error_before_reading() {
    let source = Tensors::new([("a", floats(&[2, 3], 0..6))]);
    let m = manifest(json!([{"op": "source", "key": "a"}]), &[2, 3], DType::F32);
    let eval = Evaluator::new(&m, &source, 0).unwrap();
    for region in
        [vec![], vec![0..1, 0..2, 0..1], vec![-1..1, 0..1], vec![0..2, 0..4], vec![Range { start: 2, end: 1 }, 0..3]]
    {
        assert!(matches!(eval.eval((0, 0).into(), &region), Err(WeightError::Eval { op: 0, .. })));
    }
    assert!(matches!(eval.eval_rows(0, 2..3), Err(WeightError::Eval { op: 0, .. })));
    assert!(source.reads.take().is_empty());
    assert_eq!(eval.eval_rows(0, 2..2).unwrap(), floats(&[0, 3], []));
}
