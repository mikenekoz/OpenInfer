use super::*;
use serde_json::{json, Value as Json};

fn parse(v: &Json) -> Result<WeightManifest, ManifestError> {
    WeightManifest::from_json(&v.to_string())
}

fn qwen() -> Json {
    json!({
        "version": 1,
        "ops": [
            {"op": "source", "key": "gate_proj"},
            {"op": "slice", "x": [0, 0], "axis": 0, "start": 4608, "end": 9216},
            {"op": "source", "key": "up_proj"},
            {"op": "slice", "x": [2, 0], "axis": 0, "start": 4608, "end": 9216},
            {"op": "concat", "xs": [[1, 0], [3, 0]], "axis": 0},
            {"op": "source", "key": "conv1d"},
            {"op": "reshape", "x": [5, 0], "shape": [8192, 4]},
            {"op": "source", "key": "dt_bias"},
            {"op": "cast", "x": [7, 0], "to": "f32"},
            {"op": "source", "key": "q_proj"},
            {"op": "reshape", "x": [9, 0], "shape": [16, 2, 256, 2560]},
            {"op": "permute", "x": [10, 0], "axes": [1, 0, 2, 3]},
            {"op": "reshape", "x": [11, 0], "shape": [8192, 2560]}
        ],
        "targets": [
            {"name": "gate_up", "shape": [9216, 2560], "dtype": "bf16", "value": [4, 0]},
            {"name": "conv1d", "shape": [8192, 4], "dtype": "bf16", "value": [6, 0]},
            {"name": "dt_bias", "shape": [32], "dtype": "f32", "value": [8, 0]},
            {"name": "q_proj", "shape": [8192, 2560], "dtype": "bf16", "value": [12, 0]}
        ]
    })
}

fn checkpoint(key: &str) -> Option<Spec> {
    let shape = match key {
        "gate_proj" | "up_proj" => vec![9216, 2560],
        "conv1d" => vec![8192, 1, 4],
        "dt_bias" => vec![32],
        "q_proj" => vec![16 * 2 * 256, 2560],
        _ => return None,
    };
    Some((shape, DType::BF16))
}

#[test]
fn infers_qwen_weights_in_op_order() {
    let manifest = parse(&qwen()).unwrap();
    let bf16 = |shape: &[i64]| vec![(shape.to_vec(), DType::BF16)];
    assert_eq!(
        manifest.infer(&checkpoint).unwrap(),
        vec![
            bf16(&[9216, 2560]),
            bf16(&[4608, 2560]),
            bf16(&[9216, 2560]),
            bf16(&[4608, 2560]),
            bf16(&[9216, 2560]),
            bf16(&[8192, 1, 4]),
            bf16(&[8192, 4]),
            bf16(&[32]),
            vec![(vec![32], DType::F32)],
            bf16(&[8192, 2560]),
            bf16(&[16, 2, 256, 2560]),
            bf16(&[2, 16, 256, 2560]),
            bf16(&[8192, 2560]),
        ]
    );
}

#[test]
fn parses_multiple_repack_outputs_and_reports_the_unavailable_component() {
    let mut v = qwen();
    let ops = v["ops"].as_array_mut().unwrap();
    let index = ops.len();
    ops.push(json!({
        "op": "repack", "component": "quantize", "params": {"block": 32}, "inputs": [[12, 0]], "outputs": 2
    }));
    ops.push(json!({"op": "cast", "x": [index, 1], "to": "f32"}));
    v["targets"][3]["value"] = json!([index, 1]);
    let m = parse(&v).unwrap();
    assert_eq!(
        m.ops()[index],
        LoadOp::Repack {
            component: "quantize".into(),
            params: json!({"block": 32}),
            inputs: vec![(12, 0).into()],
            outputs: 2,
        }
    );
    assert_eq!(m.target("q_proj").unwrap().value, (index as u32, 1).into());
    assert_eq!(
        m.infer(&checkpoint),
        Err(ManifestError::Op { index, message: "repack component quantize is not available".into() })
    );
}

#[test]
fn sources_are_unique_in_first_use_order() {
    let m = parse(&json!({"version": 1, "ops": [
        {"op": "source", "key": "z"}, {"op": "source", "key": "a"}, {"op": "source", "key": "z"},
        {"op": "cast", "x": [0, 0], "to": "f32"}, {"op": "source", "key": "m"}, {"op": "source", "key": "a"}
    ], "targets": []}))
    .unwrap();
    assert_eq!(m.sources(), ["z", "a", "m"]);
}

fn one_source() -> Json {
    json!({"version": 1, "ops": [{"op": "source", "key": "dt_bias"}],
           "targets": [{"name": "bias", "shape": [32], "dtype": "bf16", "value": [0, 0]}]})
}

#[test]
fn rejects_invalid_json_fields_tags_and_value_encoding() {
    assert!(matches!(WeightManifest::from_json("{"), Err(ManifestError::Json(_))));
    let edits: &[fn(&mut Json)] = &[
        |v| v["extra"] = json!(0),
        |v| v["ops"][0]["axis"] = json!(0),
        |v| v["targets"][0]["extra"] = json!(0),
        |v| v["ops"][0]["op"] = json!("Source"),
        |v| v["ops"][0] = json!({"op": "source"}),
        |v| v["targets"][0]["value"] = json!({"op": 0, "out": 0}),
        |v| v["targets"][0]["value"] = json!([0]),
        |v| v["targets"][0]["value"] = json!([0, 0, 0]),
    ];
    for edit in edits {
        let mut v = one_source();
        edit(&mut v);
        assert!(matches!(parse(&v), Err(ManifestError::Json(_))), "{v}");
    }
}

#[test]
fn rejects_unsupported_version() {
    let mut v = one_source();
    v["version"] = json!(2);
    assert_eq!(parse(&v), Err(ManifestError::Version(2)));
}

#[test]
fn rejects_invalid_ops_at_parse_time() {
    let cases = [
        (json!({"op": "slice", "x": [1, 0], "axis": 0, "start": 0, "end": 1}), "op 1"),
        (json!({"op": "reshape", "x": [2, 0], "shape": [32]}), "op 2"),
        (json!({"op": "permute", "x": [0, 1], "axes": [0]}), "output 1"),
        (json!({"op": "concat", "xs": [[0, 0], [1, 0]], "axis": 0}), "op 1"),
        (json!({"op": "cast", "x": [0, 1], "to": "f32"}), "output 1"),
        (json!({"op": "cast", "x": [0, 0], "to": "f13"}), "f13"),
        (json!({"op": "repack", "component": "p", "params": {}, "inputs": [[0, 0], [0, 1]], "outputs": 2}), "output 1"),
        (json!({"op": "repack", "component": "pack", "params": {}, "inputs": [], "outputs": 0}), "at least one output"),
    ];
    for (op, reason) in cases {
        let mut v = one_source();
        v["ops"].as_array_mut().unwrap().extend([op, json!({"op": "source", "key": "later"})]);
        let error = parse(&v).unwrap_err();
        assert!(matches!(error, ManifestError::Op { index: 1, ref message } if message.contains(reason)), "{error}");
    }
}

#[test]
fn rejects_invalid_targets_at_parse_time() {
    type Case = (fn(&mut Json), &'static str, &'static str);
    let cases: &[Case] = &[
        (|t| t["name"] = json!(""), "", "empty"),
        (|t| t["name"] = json!("bias"), "bias", "duplicate"),
        (|t| t["value"] = json!([2, 0]), "second", "op 2"),
        (|t| t["value"] = json!([1, 2]), "second", "output 2"),
        (|t| t["dtype"] = json!("invalid"), "second", "invalid"),
    ];
    for (edit, name, reason) in cases {
        let mut v = one_source();
        v["ops"].as_array_mut().unwrap().push(json!({
            "op": "repack", "inputs": [[0, 0]], "params": {}, "outputs": 2, "component": "pack"
        }));
        let mut second = json!({"name": "second", "shape": [32], "dtype": "bf16", "value": [1, 1]});
        edit(&mut second);
        v["targets"].as_array_mut().unwrap().push(second);
        let error = parse(&v).unwrap_err();
        assert!(
            matches!(&error, ManifestError::Target { name: n, message } if n == name && message.contains(reason)),
            "{error}"
        );
    }
}

#[test]
fn missing_source_names_the_key() {
    let m = parse(&one_source()).unwrap();
    let error = m.infer(&|_| None).unwrap_err();
    assert!(matches!(error, ManifestError::Op { index: 0, message } if message.contains("dt_bias")));
}

#[test]
fn reports_shape_and_dtype_mismatches_on_the_target() {
    for (field, value) in [("shape", json!([16, 2])), ("dtype", json!("f32"))] {
        let mut v = one_source();
        let mut second = v["targets"][0].clone();
        second["name"] = json!("second");
        second[field] = value;
        v["targets"].as_array_mut().unwrap().push(second);
        let error = parse(&v).unwrap().infer(&checkpoint).unwrap_err();
        assert!(matches!(error, ManifestError::Target { name, .. } if name == "second"));
    }
}

fn infer_op(op: Json, inputs: &[(&[i64], DType)]) -> Result<Vec<Vec<Spec>>, ManifestError> {
    let mut ops: Vec<_> = (0..inputs.len()).map(|i| json!({"op": "source", "key": i.to_string()})).collect();
    ops.push(op);
    parse(&json!({"version": 1, "ops": ops, "targets": []})).unwrap().infer(&|key| {
        let (shape, dtype) = inputs[key.parse::<usize>().unwrap()];
        Some((shape.to_vec(), dtype))
    })
}

#[test]
fn rejects_invalid_slice_reshape_permute_and_cast() {
    let cases = [
        (json!({"op": "slice", "x": [0, 0], "axis": 2, "start": 0, "end": 1}), "axis 2"),
        (json!({"op": "slice", "x": [0, 0], "axis": 1, "start": -1, "end": 1}), "-1..1"),
        (json!({"op": "slice", "x": [0, 0], "axis": 1, "start": 2, "end": 2}), "2..2"),
        (json!({"op": "slice", "x": [0, 0], "axis": 1, "start": 3, "end": 2}), "3..2"),
        (json!({"op": "slice", "x": [0, 0], "axis": 1, "start": 0, "end": 5}), "0..5"),
        (json!({"op": "reshape", "x": [0, 0], "shape": [0, 4]}), "positive"),
        (json!({"op": "reshape", "x": [0, 0], "shape": [-2, -4]}), "positive"),
        (json!({"op": "reshape", "x": [0, 0], "shape": [4]}), "element count"),
        (json!({"op": "reshape", "x": [0, 0], "shape": [i64::MAX, 4]}), "overflows"),
        (json!({"op": "permute", "x": [0, 0], "axes": [0]}), "axes"),
        (json!({"op": "permute", "x": [0, 0], "axes": [1, 1]}), "twice"),
        (json!({"op": "permute", "x": [0, 0], "axes": [0, 2]}), "axis 2"),
        (json!({"op": "cast", "x": [0, 0], "to": "i32"}), "cast"),
    ];
    for (op, reason) in cases {
        let error = infer_op(op, &[(&[2, 4], DType::BF16)]).unwrap_err();
        assert!(matches!(error, ManifestError::Op { index: 1, ref message } if message.contains(reason)), "{error}");
    }
    for to in ["f32", "u8"] {
        let error = infer_op(json!({"op": "cast", "x": [0, 0], "to": to}), &[(&[1], DType::I8)]).unwrap_err();
        assert!(matches!(error, ManifestError::Op { index: 1, .. }), "{error}");
    }
    // only f32 / f16 / bf16 convert: what the evaluator does
    for (from, to) in [(DType::F8E4M3, "bf16"), (DType::BF16, "f8e5m2"), (DType::F4E2M1, "f16")] {
        let error = infer_op(json!({"op": "cast", "x": [0, 0], "to": to}), &[(&[2], from)]).unwrap_err();
        assert!(matches!(error, ManifestError::Op { index: 1, ref message } if message.contains("cast")), "{error}");
    }
    for (from, to) in [(DType::F16, "bf16"), (DType::BF16, "f32"), (DType::F8E4M3, "f8e4m3")] {
        assert!(infer_op(json!({"op": "cast", "x": [0, 0], "to": to}), &[(&[2], from)]).is_ok());
    }
}

#[test]
fn rejects_invalid_concat() {
    let concat = |axis| json!({"op": "concat", "xs": [[0, 0], [1, 0]], "axis": axis});
    let cases: &[(Json, &[i64], DType, &str)] = &[
        (json!({"op": "concat", "xs": [], "axis": 0}), &[2, 4], DType::F32, "at least one input"),
        (concat(2), &[2, 4], DType::F32, "axis 2"),
        (concat(0), &[4], DType::F32, "shapes"),
        (concat(0), &[2, 4], DType::F16, "dtypes"),
        (concat(0), &[2, 3], DType::F32, "shapes"),
        (concat(1), &[1, 4], DType::F32, "shapes"),
        (concat(0), &[i64::MAX, 4], DType::F32, "overflows"),
    ];
    for (op, shape, dtype, reason) in cases {
        let error = infer_op(op.clone(), &[(&[2, 4], DType::F32), (shape, *dtype)]).unwrap_err();
        assert!(matches!(error, ManifestError::Op { index: 2, ref message } if message.contains(reason)), "{error}");
    }
}

#[test]
fn concat_sums_the_lengths_on_its_axis() {
    let inputs: &[(&[i64], DType)] = &[(&[2, 2], DType::I4), (&[2, 4], DType::I4)];
    for (xs, length) in [(json!([[1, 0]]), 4), (json!([[0, 0], [1, 0]]), 6)] {
        let op = json!({"op": "concat", "xs": xs, "axis": 1});
        assert_eq!(infer_op(op, inputs).unwrap()[2], [(vec![2, length], DType::I4)]);
    }
}

#[test]
fn packed_slices_concats_and_permutes_require_byte_alignment() {
    let slice = |axis, start, end| json!({"op": "slice", "x": [0, 0], "axis": axis, "start": start, "end": end});
    let concat = |axis| json!({"op": "concat", "xs": [[0, 0], [0, 0]], "axis": axis});
    let transpose = json!({"op": "permute", "x": [0, 0], "axes": [1, 0]});
    let keep_last = json!({"op": "permute", "x": [0, 0], "axes": [1, 0, 2]});
    for dtype in [DType::F4E2M1, DType::I4, DType::U4] {
        let cases: [(&[i64], Json); 8] = [
            (&[3, 4], slice(1, 1, 3)),
            (&[3, 4], slice(1, 0, 3)),
            (&[2, 5], slice(1, 0, 2)),
            (&[4, 3], concat(1)),
            // a slice of a non-last axis: rows of 3 elements, so row 1 starts mid-byte
            (&[4, 3], slice(0, 1, 3)),
            // whole rows start on a byte, but a 3-element slice of the 2-D rows does not end on one
            (&[2, 2, 3], slice(1, 0, 1)),
            (&[3, 3], concat(0)),
            (&[1, 3, 1], slice(1, 1, 2)),
        ];
        for (shape, op) in cases {
            let error = infer_op(op, &[(shape, dtype)]).unwrap_err();
            assert!(
                matches!(error, ManifestError::Op { index: 1, ref message } if message.contains("byte-aligned")),
                "{error}"
            );
        }
        // the evaluator moves whole bytes: a packed permute keeps the last axis last
        for shape in [[2, 4], [4, 2]] {
            let error = infer_op(transpose.clone(), &[(&shape, dtype)]).unwrap_err();
            assert!(matches!(error, ManifestError::Op { ref message, .. } if message.contains("last axis")), "{error}");
        }
        assert_eq!(infer_op(keep_last.clone(), &[(&[2, 3, 4], dtype)]).unwrap()[1], [(vec![3, 2, 4], dtype)]);
        // rows of the last axis of an odd length start mid-byte once moved
        let error = infer_op(keep_last.clone(), &[(&[2, 4, 3], dtype)]).unwrap_err();
        assert!(matches!(error, ManifestError::Op { ref message, .. } if message.contains("byte-aligned")), "{error}");
        // the identity moves nothing
        let identity = json!({"op": "permute", "x": [0, 0], "axes": [0, 1, 2]});
        assert_eq!(infer_op(identity, &[(&[2, 4, 3], dtype)]).unwrap()[1], [(vec![2, 4, 3], dtype)]);
        for (op, output) in [(slice(1, 2, 4), [2, 2]), (slice(0, 1, 2), [1, 4]), (concat(1), [2, 8])] {
            assert_eq!(infer_op(op, &[(&[2, 4], dtype)]).unwrap()[1], [(output.to_vec(), dtype)]);
        }
        assert_eq!(infer_op(slice(0, 0, 2), &[(&[5], dtype)]).unwrap()[1], [(vec![2], dtype)]);
        // one row of an odd length: only the end of the whole tensor is mid-byte
        assert_eq!(infer_op(slice(0, 0, 1), &[(&[1, 3], dtype)]).unwrap()[1], [(vec![1, 3], dtype)]);
        assert_eq!(infer_op(slice(0, 2, 4), &[(&[4, 3], dtype)]).unwrap()[1], [(vec![2, 3], dtype)]);
    }
}

#[test]
fn scalar_reshape_permute_and_identity_cast() {
    for op in [json!({"op": "permute", "x": [0, 0], "axes": []}), json!({"op": "cast", "x": [0, 0], "to": "i4"})] {
        assert_eq!(infer_op(op, &[(&[], DType::I4)]).unwrap()[1], [(vec![], DType::I4)]);
    }
    let reshape = json!({"op": "reshape", "x": [0, 0], "shape": []});
    assert_eq!(infer_op(reshape, &[(&[1], DType::I32)]).unwrap()[1], [(vec![], DType::I32)]);
}
