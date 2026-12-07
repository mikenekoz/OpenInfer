//! GPU tests for the Qwen3.5 sampling ops (gather_rows).
#![cfg(feature = "cuda")]

use half::bf16;
use openinfer_api::dtype::DType;
use openinfer_api::ops::AttrSchema;
use openinfer_core::ops::OpError;

mod common;

use common::gpu::{no_attrs, values, Float, Gpu};

fn assert_bits_eq<T: Float>(what: &str, got: &[T], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_f32().to_bits(),
            w.to_bits(),
            "{what} ({}): element {i}: got {} want {w}",
            T::DTYPE,
            g.to_f32()
        );
    }
}

fn gather_rows_ref(x: &[f32], indices: &[i32], t_rows: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; indices.len() * h];
    for (b, &idx) in indices.iter().enumerate() {
        if idx >= 0 && (idx as usize) < t_rows {
            let src = (idx as usize) * h;
            let dst = b * h;
            out[dst..dst + h].copy_from_slice(&x[src..src + h]);
        }
    }
    out
}

fn check_gather_rows<T: Float>() {
    let mut gpu = Gpu::new();
    let op = gpu.op("gather_rows.cu", "gather_rows", &[T::DTYPE, DType::I32], &[T::DTYPE], AttrSchema::default());

    const T_ROWS: usize = 7;
    const H: usize = 100;
    const INDICES: [i32; 5] = [6, 0, -1, 3, 3];
    const B: usize = INDICES.len();

    let x_host = values::<T>(T_ROWS * H, 1);
    let want = gather_rows_ref(&x_host, &INDICES, T_ROWS, H);

    let (_dx, x) = gpu.upload::<T>(&x_host, &[T_ROWS as i64, H as i64]);
    let (_di, idx) = gpu.upload_i32(&INDICES, &[B as i64]);
    let (dy, y) = gpu.upload::<T>(&vec![73.0; B * H], &[B as i64, H as i64]);

    gpu.run(&op, no_attrs(), &[x, idx], &[y]);
    let got: Vec<T> = gpu.download(&dy, B * H);
    assert_bits_eq("gather_rows", &got, &want);
}

#[test]
fn gather_rows_f32() {
    check_gather_rows::<f32>();
}

#[test]
fn gather_rows_bf16() {
    check_gather_rows::<bf16>();
}

#[test]
fn gather_rows_invalid_arg() {
    let mut gpu = Gpu::new();
    let op = gpu.op("gather_rows.cu", "gather_rows", &[DType::F32, DType::I32], &[DType::F32], AttrSchema::default());

    let (_dx, x) = gpu.empty(&[7, 100], DType::F32);
    let (_di, idx) = gpu.empty(&[5], DType::I32);
    let (_dy, y) = gpu.empty(&[5, 64], DType::F32);

    let inst = op.instantiate(0, no_attrs()).unwrap();
    let err = unsafe { inst.launch(&[x, idx], &mut [y], None, &gpu.stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "unexpected error: {err:?}");
}
