//! GPU tests for the Qwen3.5 model ops (linear, rope, sigmoid_mul, rmsnorm_gated).
#![cfg(feature = "cuda")]

use std::sync::Arc;

use half::{bf16, f16};
use openinfer_api::dtype::DType;
use openinfer_api::memory::{DeviceRegion, MemTag};
use openinfer_api::ops::{AttrScalar, AttrSchema, AttrType, AttrValue, TensorDesc};
use openinfer_core::ops::{OpDef, OpInstance};

mod common;

use common::gpu::{assert_close, no_attrs, values, Float, Gpu};

const LINEAR_WORKSPACE: u64 = 32 << 20;

fn launch_with_ws(
    gpu: &Gpu,
    op: &Arc<OpDef>,
    inst: &OpInstance,
    inputs: &[TensorDesc],
    outputs: &[TensorDesc],
    ws: &DeviceRegion,
) {
    op.check(inputs, outputs).unwrap();
    let mut outs = outputs.to_vec();
    unsafe { inst.launch(inputs, &mut outs, Some(ws), &gpu.stream).unwrap() };
    gpu.stream.synchronize().unwrap();
}

fn assert_close_f32(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs() / (1.0 + w.abs());
        assert!(err <= tol, "{what}: element {i}: got {g} want {w}");
    }
}

fn assert_passthrough_bits<T: Float>(what: &str, got: &[T], orig: &[f32], rows: usize, d: usize, rotary_dim: usize) {
    for r in 0..rows {
        for c in rotary_dim..d {
            let idx = r * d + c;
            assert_eq!(
                got[idx].to_f32().to_bits(),
                orig[idx].to_bits(),
                "{what} ({}): row {r} dim {c} pass-through mismatch",
                T::DTYPE
            );
        }
    }
}

// ---------- CPU f32 references ----------

fn linear_ref(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for l in 0..k {
                acc += x[i * k + l] * w[j * k + l];
            }
            y[i * n + j] = acc;
        }
    }
    y
}

fn mrope_axis(j: usize, section: [i32; 3], interleaved: bool) -> usize {
    let (s0, s1, s2) = (section[0] as usize, section[1] as usize, section[2] as usize);
    if interleaved {
        if j % 3 == 1 && j < 3 * s1 {
            1
        } else if j % 3 == 2 && j < 3 * s2 {
            2
        } else {
            0
        }
    } else if j < s0 {
        0
    } else if j < s0 + s1 {
        1
    } else {
        2
    }
}

#[allow(clippy::too_many_arguments)]
fn rope_ref(
    x: &[f32],
    pos: &[i32],
    mrope: bool,
    t_len: usize,
    heads: usize,
    d: usize,
    rotary_dim: usize,
    theta: f32,
    section: [i32; 3],
    interleaved: bool,
) -> Vec<f32> {
    let half = rotary_dim / 2;
    let mut y = x.to_vec();
    for t in 0..t_len {
        for h in 0..heads {
            let base = (t * heads + h) * d;
            for j in 0..half {
                let axis = if mrope { mrope_axis(j, section, interleaved) } else { 0 };
                let p = if mrope { pos[axis * t_len + t] } else { pos[t] };
                let inv_freq = (theta as f64).powf(-2.0 * j as f64 / rotary_dim as f64) as f32;
                let (s, c) = ((p as f32) * inv_freq).sin_cos();
                let x0 = x[base + j];
                let x1 = x[base + j + half];
                y[base + j] = x0 * c - x1 * s;
                y[base + j + half] = x1 * c + x0 * s;
            }
        }
    }
    y
}

// ---------- Tests ----------

#[test]
fn linear_matches_reference() {
    let mut gpu = Gpu::new();
    let op_bf16 = gpu.op_linked(
        "linear.cu",
        "linear_bf16",
        &[DType::BF16, DType::BF16],
        &[DType::BF16],
        AttrSchema::empty(),
        &["cublasLt"],
    );
    let op_f32 = gpu.op_linked(
        "linear.cu",
        "linear_bf16_f32",
        &[DType::BF16, DType::BF16],
        &[DType::F32],
        AttrSchema::empty(),
        &["cublasLt"],
    );
    let inst_bf16 = op_bf16.instantiate(0, no_attrs()).unwrap();
    let inst_f32 = op_f32.instantiate(0, no_attrs()).unwrap();
    let ws = gpu.dev.carve(LINEAR_WORKSPACE, MemTag::Workspace).unwrap();

    let (n, k) = (96usize, 256usize);
    let w = values::<bf16>(n * k, 1);
    let (_dw, tw) = gpu.upload::<bf16>(&w, &[n as i64, k as i64]);

    for (idx, &m) in [1usize, 7, 130].iter().enumerate() {
        let x = values::<bf16>(m * k, 10 + idx as u64);
        let (_dx, tx) = gpu.upload::<bf16>(&x, &[m as i64, k as i64]);
        let want = linear_ref(&x, &w, m, n, k);

        let (dy, ty) = gpu.empty(&[m as i64, n as i64], DType::BF16);
        if m == 7 {
            inst_bf16.prepare(&[tx, tw], &[ty], LINEAR_WORKSPACE).unwrap();
        }
        launch_with_ws(&gpu, &op_bf16, &inst_bf16, &[tx, tw], &[ty], &ws);
        assert_close(&format!("linear bf16 M={m}"), &gpu.download::<bf16>(&dy, m * n), &want);

        let (dy_f32, ty_f32) = gpu.empty(&[m as i64, n as i64], DType::F32);
        if m == 7 {
            inst_f32.prepare(&[tx, tw], &[ty_f32], LINEAR_WORKSPACE).unwrap();
        }
        launch_with_ws(&gpu, &op_f32, &inst_f32, &[tx, tw], &[ty_f32], &ws);
        assert_close_f32(&format!("linear f32 M={m}"), &gpu.download::<f32>(&dy_f32, m * n), &want, 1e-3);
    }

    // Row-strided x (column slice with stride K + 64).
    {
        let (m, stride, col_off) = (7usize, k + 64, 32usize);
        let x_wide = values::<bf16>(m * stride, 20);
        let mut x_slice = Vec::with_capacity(m * k);
        for r in 0..m {
            x_slice.extend_from_slice(&x_wide[r * stride + col_off..r * stride + col_off + k]);
        }
        let (dx_wide, _) = gpu.upload::<bf16>(&x_wide, &[m as i64, stride as i64]);
        let tx = unsafe {
            TensorDesc::from_raw_strided(
                dx_wide.ptr() + (col_off * std::mem::size_of::<bf16>()) as u64,
                &[m as i64, k as i64],
                &[stride as i64, 1],
                DType::BF16,
            )
        }
        .unwrap();
        let (dy, ty) = gpu.empty(&[m as i64, n as i64], DType::BF16);
        inst_bf16.prepare(&[tx, tw], &[ty], LINEAR_WORKSPACE).unwrap();
        launch_with_ws(&gpu, &op_bf16, &inst_bf16, &[tx, tw], &[ty], &ws);
        let want = linear_ref(&x_slice, &w, m, n, k);
        assert_close("linear strided x", &gpu.download::<bf16>(&dy, m * n), &want);
    }

    // M = 0 runs and leaves output storage untouched.
    {
        let sentinel = vec![73.0f32; 16];
        let (_dx0, tx0) = gpu.empty(&[0, k as i64], DType::BF16);
        let (dy0, _) = gpu.upload::<bf16>(&sentinel, &[16]);
        let ty0 = TensorDesc::on_device(&dy0, 0, &[0, n as i64], DType::BF16).unwrap();
        inst_bf16.prepare(&[tx0, tw], &[ty0], LINEAR_WORKSPACE).unwrap();
        launch_with_ws(&gpu, &op_bf16, &inst_bf16, &[tx0, tw], &[ty0], &ws);
        let got0 = gpu.download::<bf16>(&dy0, sentinel.len());
        for (i, (&g, &s)) in got0.iter().zip(&sentinel).enumerate() {
            assert_eq!(g.to_f32().to_bits(), bf16::from_f32(s).to_f32().to_bits(), "linear M=0 modified element {i}");
        }
    }
}

fn check_rope<T: Float>(gpu: &mut Gpu) {
    let dt = T::DTYPE;
    // Packs the same 24-byte C struct layout as RopeAttrs (theta, rotary_dim, section[3], interleaved).
    let schema = AttrSchema::new([
        ("theta", AttrType::Scalar(AttrScalar::F32)),
        ("rotary_dim", AttrType::Scalar(AttrScalar::I32)),
        ("mrope_section_0", AttrType::Scalar(AttrScalar::I32)),
        ("mrope_section_1", AttrType::Scalar(AttrScalar::I32)),
        ("mrope_section_2", AttrType::Scalar(AttrScalar::I32)),
        ("mrope_interleaved", AttrType::Scalar(AttrScalar::I32)),
    ])
    .unwrap();
    let op = gpu.op("rope.cu", &format!("rope_{dt}"), &[dt, dt, DType::I32], &[dt, dt], schema);

    let (t_len, hq, hk, d, rotary_dim) = (5usize, 4usize, 2usize, 256usize, 64usize);
    let theta = 1e7f32;
    let section = [11i32, 11, 10];
    let q_shape = [t_len as i64, hq as i64, d as i64];
    let k_shape = [t_len as i64, hk as i64, d as i64];
    let q = values::<T>(t_len * hq * d, 30);
    let k = values::<T>(t_len * hk * d, 31);
    let make_attrs = |interleaved: bool| {
        [
            ("theta", AttrValue::from(theta)),
            ("rotary_dim", AttrValue::from(rotary_dim as i32)),
            ("mrope_section_0", AttrValue::from(section[0])),
            ("mrope_section_1", AttrValue::from(section[1])),
            ("mrope_section_2", AttrValue::from(section[2])),
            ("mrope_interleaved", AttrValue::from(interleaved as i32)),
        ]
    };

    // 1D positions [T]: out of place and in place, checking bit-exact pass-through dims.
    {
        let pos = [0i32, 1, 17, 4096, 100_000];
        let (_dp, tp) = gpu.upload_i32(&pos, &[t_len as i64]);
        let want_q = rope_ref(&q, &pos, false, t_len, hq, d, rotary_dim, theta, section, true);
        let want_k = rope_ref(&k, &pos, false, t_len, hk, d, rotary_dim, theta, section, true);

        let (_dq, tq) = gpu.upload::<T>(&q, &q_shape);
        let (_dk, tk) = gpu.upload::<T>(&k, &k_shape);
        let (dq_out, tq_out) = gpu.empty(&q_shape, dt);
        let (dk_out, tk_out) = gpu.empty(&k_shape, dt);
        gpu.run(&op, make_attrs(true), &[tq, tk, tp], &[tq_out, tk_out]);
        let got_q = gpu.download::<T>(&dq_out, q.len());
        let got_k = gpu.download::<T>(&dk_out, k.len());
        assert_close("rope 1D oop q", &got_q, &want_q);
        assert_close("rope 1D oop k", &got_k, &want_k);
        assert_passthrough_bits("rope 1D oop q", &got_q, &q, t_len * hq, d, rotary_dim);
        assert_passthrough_bits("rope 1D oop k", &got_k, &k, t_len * hk, d, rotary_dim);

        let (dq_ip, tq_ip) = gpu.upload::<T>(&q, &q_shape);
        let (dk_ip, tk_ip) = gpu.upload::<T>(&k, &k_shape);
        gpu.run(&op, make_attrs(true), &[tq_ip, tk_ip, tp], &[tq_ip, tk_ip]);
        let got_q = gpu.download::<T>(&dq_ip, q.len());
        let got_k = gpu.download::<T>(&dk_ip, k.len());
        assert_close("rope 1D inplace q", &got_q, &want_q);
        assert_close("rope 1D inplace k", &got_k, &want_k);
        assert_passthrough_bits("rope 1D inplace q", &got_q, &q, t_len * hq, d, rotary_dim);
        assert_passthrough_bits("rope 1D inplace k", &got_k, &k, t_len * hk, d, rotary_dim);
    }

    // 3-axis mRoPE positions [3, T]: interleaved and non-interleaved.
    {
        let pos3: [i32; 15] = [0, 1, 2, 10, 100_000, 0, 5, 13, 21, 500, 3, 7, 19, 42, 999];
        let (_dp, tp) = gpu.upload_i32(&pos3, &[3, t_len as i64]);
        let (_dq, tq) = gpu.upload::<T>(&q, &q_shape);
        let (_dk, tk) = gpu.upload::<T>(&k, &k_shape);

        for interleaved in [true, false] {
            let (dq_out, tq_out) = gpu.empty(&q_shape, dt);
            let (dk_out, tk_out) = gpu.empty(&k_shape, dt);
            gpu.run(&op, make_attrs(interleaved), &[tq, tk, tp], &[tq_out, tk_out]);
            let want_q = rope_ref(&q, &pos3, true, t_len, hq, d, rotary_dim, theta, section, interleaved);
            let want_k = rope_ref(&k, &pos3, true, t_len, hk, d, rotary_dim, theta, section, interleaved);
            let got_q = gpu.download::<T>(&dq_out, q.len());
            let got_k = gpu.download::<T>(&dk_out, k.len());
            assert_close("rope mrope q", &got_q, &want_q);
            assert_close("rope mrope k", &got_k, &want_k);
            assert_passthrough_bits("rope mrope q", &got_q, &q, t_len * hq, d, rotary_dim);
            assert_passthrough_bits("rope mrope k", &got_k, &k, t_len * hk, d, rotary_dim);
        }
    }
}

fn check_sigmoid_mul<T: Float>(gpu: &mut Gpu) {
    let dt = T::DTYPE;
    let op = gpu.op("sigmoid_mul.cu", &format!("sigmoid_mul_{dt}"), &[dt, dt], &[dt], AttrSchema::empty());
    let (rows, cols) = (5usize, 137usize);
    let shape = [rows as i64, cols as i64];
    let x = values::<T>(rows * cols, 40);
    let gate = values::<T>(rows * cols, 41);
    let want: Vec<f32> = x.iter().zip(&gate).map(|(&xv, &gv)| xv * (1.0 / (1.0 + (-gv).exp()))).collect();

    let (_dx, tx) = gpu.upload::<T>(&x, &shape);
    let (_dg, tg) = gpu.upload::<T>(&gate, &shape);
    let (dy, ty) = gpu.empty(&shape, dt);
    gpu.run(&op, no_attrs(), &[tx, tg], &[ty]);
    assert_close("sigmoid_mul", &gpu.download::<T>(&dy, rows * cols), &want);

    let (dx_ip, tx_ip) = gpu.upload::<T>(&x, &shape);
    gpu.run(&op, no_attrs(), &[tx_ip, tg], &[tx_ip]);
    assert_close("sigmoid_mul inplace", &gpu.download::<T>(&dx_ip, rows * cols), &want);
}

fn check_rmsnorm_gated<T: Float>(gpu: &mut Gpu) {
    let dt = T::DTYPE;
    let schema = AttrSchema::new([("eps", AttrType::Scalar(AttrScalar::F32))]).unwrap();
    let op = gpu.op("rmsnorm_gated.cu", &format!("rmsnorm_gated_{dt}"), &[dt, dt, DType::F32], &[dt], schema);
    let (t_len, heads, d, eps) = (3usize, 4usize, 128usize, 1e-6f32);
    let rows = t_len * heads;
    let shape = [t_len as i64, heads as i64, d as i64];
    let x = values::<T>(rows * d, 50);
    let z = values::<T>(rows * d, 51);
    let w = values::<f32>(d, 52);

    let mut want = vec![0.0f32; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let zr = &z[r * d..(r + 1) * d];
        let ms: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..d {
            let n_t = T::from_f32(xr[i] * inv).to_f32();
            let silu_z = zr[i] / (1.0 + (-zr[i]).exp());
            want[r * d + i] = n_t * w[i] * silu_z;
        }
    }

    let (_dx, tx) = gpu.upload::<T>(&x, &shape);
    let (_dz, tz) = gpu.upload::<T>(&z, &shape);
    let (_dw, tw) = gpu.upload::<f32>(&w, &[d as i64]);
    let (dy, ty) = gpu.empty(&shape, dt);
    gpu.run(&op, [("eps", AttrValue::from(eps))], &[tx, tz, tw], &[ty]);
    assert_close("rmsnorm_gated", &gpu.download::<T>(&dy, rows * d), &want);

    let (dx_ip, tx_ip) = gpu.upload::<T>(&x, &shape);
    gpu.run(&op, [("eps", AttrValue::from(eps))], &[tx_ip, tz, tw], &[tx_ip]);
    assert_close("rmsnorm_gated inplace", &gpu.download::<T>(&dx_ip, rows * d), &want);
}

#[test]
fn rope_matches_reference() {
    let mut gpu = Gpu::new();
    check_rope::<f32>(&mut gpu);
    check_rope::<f16>(&mut gpu);
    check_rope::<bf16>(&mut gpu);
}

#[test]
fn sigmoid_mul_matches_reference() {
    let mut gpu = Gpu::new();
    check_sigmoid_mul::<f32>(&mut gpu);
    check_sigmoid_mul::<f16>(&mut gpu);
    check_sigmoid_mul::<bf16>(&mut gpu);
}

#[test]
fn rmsnorm_gated_matches_reference() {
    let mut gpu = Gpu::new();
    check_rmsnorm_gated::<f32>(&mut gpu);
    check_rmsnorm_gated::<f16>(&mut gpu);
    check_rmsnorm_gated::<bf16>(&mut gpu);
}
