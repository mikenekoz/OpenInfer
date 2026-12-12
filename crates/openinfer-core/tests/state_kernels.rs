//! GPU tests for the Qwen3.5 Gated DeltaNet ops (gdn_conv, gdn_gates, gated_delta_rule).
#![cfg(feature = "cuda")]

use std::sync::Arc;

use half::bf16;
use openinfer_api::dtype::DType;
use openinfer_api::memory::{DeviceRegion, MemTag};
use openinfer_api::ops::{AttrScalar, AttrSchema, AttrType, AttrValue, TensorDesc};
use openinfer_core::device::{backend, GRAPHS_RECORD_WORK};
use openinfer_core::ops::{OpDef, OpError, OpInstance};

mod common;

use common::gpu::{assert_close, no_attrs, values_in, Float, Gpu};

const SENTINEL: f32 = 73.0;
const UNIT_PAD: usize = 32;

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

fn assert_slice_bits_eq<T: Float>(what: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_f32().to_bits(),
            w.to_f32().to_bits(),
            "{what} ({}): element {i}: got {} want {}",
            T::DTYPE,
            g.to_f32(),
            w.to_f32()
        );
    }
}

fn upload_no_ckpt(gpu: &Gpu, rows: usize) -> (DeviceRegion, TensorDesc) {
    let ckpt = vec![-1i32; rows];
    gpu.upload_i32(&ckpt, &[rows as i64])
}

fn unit_slice<T>(cache: &[T], slot: usize, stride0: usize, unit_numel: usize) -> &[T] {
    let off = (slot + 1) * stride0;
    &cache[off..off + unit_numel]
}

fn assert_untouched_slots<T: Float>(
    what: &str,
    got: &[T],
    init: &[f32],
    written_slots: &[usize],
    units: usize,
    unit_numel: usize,
    stride0: usize,
) {
    assert_eq!(got.len(), init.len(), "{what}: length mismatch");
    for i in 0..got.len() {
        let raw_unit = i / stride0;
        let within = i % stride0;
        let is_written =
            raw_unit >= 1 && raw_unit <= units && within < unit_numel && written_slots.contains(&(raw_unit - 1));
        if !is_written {
            assert_eq!(
                got[i].to_f32().to_bits(),
                init[i].to_bits(),
                "{what} ({}): untouched element {i} (raw_unit={raw_unit}, within={within}): got {} want {}",
                T::DTYPE,
                got[i].to_f32(),
                init[i]
            );
        }
    }
}

fn overwrite_bytes(gpu: &Gpu, dst: &DeviceRegion, bytes: &[u8]) {
    assert!(bytes.len() as u64 <= dst.len());
    if bytes.is_empty() {
        return;
    }
    let h = gpu.host.carve(bytes.len() as u64, MemTag::Staging).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), h.as_ptr(), bytes.len());
        backend::memcpy(dst.ptr(), h.as_ptr() as u64, bytes.len() as u64).unwrap();
    }
}

fn overwrite_i32(gpu: &Gpu, dst: &DeviceRegion, vals: &[i32]) {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) };
    overwrite_bytes(gpu, dst, bytes);
}

fn overwrite_floats<T: Float>(gpu: &Gpu, dst: &DeviceRegion, vals: &[f32]) {
    let v: Vec<T> = vals.iter().map(|&x| T::from_f32(x)).collect();
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v.as_slice())) };
    overwrite_bytes(gpu, dst, bytes);
}

/// Allocates `(units + 2)` padded units filled with SENTINEL; the returned TensorDesc points to
/// unit 1 so writes to slots -1 or `units` hit the guard units and are exposed.
fn make_padded_cache<T: Float>(
    gpu: &Gpu,
    units: usize,
    inner_shape: &[i64],
    init: &[(usize, &[f32])],
) -> (DeviceRegion, TensorDesc, Vec<f32>, usize) {
    let unit_numel: usize = inner_shape.iter().map(|&d| d as usize).product();
    let stride0 = unit_numel + UNIT_PAD;
    let storage_len = (units + 2) * stride0;
    let mut host = vec![SENTINEL; storage_len];
    for &(slot, data) in init {
        assert_eq!(data.len(), unit_numel);
        let off = (slot + 1) * stride0;
        host[off..off + unit_numel].copy_from_slice(data);
    }
    let (region, _) = gpu.upload::<T>(&host, &[storage_len as i64]);
    let base = region.ptr() + (stride0 * std::mem::size_of::<T>()) as u64;

    let mut shape = Vec::with_capacity(1 + inner_shape.len());
    shape.push(units as i64);
    shape.extend_from_slice(inner_shape);
    let mut strides = vec![1i64; shape.len()];
    let mut s = 1i64;
    for i in (1..shape.len()).rev() {
        strides[i] = s;
        s *= shape[i];
    }
    strides[0] = stride0 as i64;
    let desc = unsafe { TensorDesc::from_raw_strided(base, &shape, &strides, T::DTYPE) }.unwrap();
    (region, desc, host, stride0)
}

fn assert_f32_cache_eq(
    what: &str,
    got: &[f32],
    want: &[f32],
    written_slots: &[i32],
    units: usize,
    unit_numel: usize,
    stride0: usize,
) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for i in 0..got.len() {
        let raw_unit = i / stride0;
        let within = i % stride0;
        let is_written = raw_unit >= 1
            && raw_unit <= units
            && within < unit_numel
            && written_slots.contains(&((raw_unit - 1) as i32));
        if is_written {
            let err = (got[i] - want[i]).abs() / (1.0 + want[i].abs());
            assert!(err <= f32::TOL, "{what}: element {i}: got {} want {}", got[i], want[i]);
        } else {
            assert_eq!(
                got[i].to_bits(),
                want[i].to_bits(),
                "{what}: untouched element {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

fn conv_op<T: Float>(gpu: &mut Gpu) -> Arc<OpDef> {
    let (dt, i32_dt) = (T::DTYPE, DType::I32);
    let schema = AttrSchema::new([("silu", AttrType::Scalar(AttrScalar::I32))]).unwrap();
    gpu.op("gdn_conv.cu", &format!("gdn_conv_{dt}"), &[dt, dt, i32_dt, i32_dt, i32_dt, i32_dt], &[dt, dt], schema)
}

fn gates_op<T: Float>(gpu: &mut Gpu) -> Arc<OpDef> {
    let (dt, f32_dt) = (T::DTYPE, DType::F32);
    gpu.op(
        "gdn_gates.cu",
        &format!("gdn_gates_{dt}"),
        &[dt, dt, f32_dt, f32_dt],
        &[f32_dt, f32_dt],
        AttrSchema::empty(),
    )
}

fn gdr_op<T: Float>(gpu: &mut Gpu) -> Arc<OpDef> {
    let (dt, f32_dt, i32_dt) = (T::DTYPE, DType::F32, DType::I32);
    let schema = AttrSchema::new([
        ("scale", AttrType::Scalar(AttrScalar::F32)),
        ("l2norm_qk", AttrType::Scalar(AttrScalar::I32)),
    ])
    .unwrap();
    let inputs = [dt, dt, dt, f32_dt, f32_dt, i32_dt, i32_dt, i32_dt, i32_dt];
    gpu.op("gated_delta_rule.cu", &format!("gated_delta_rule_{dt}"), &inputs, &[dt, f32_dt], schema)
}

// ---------- CPU f32 references ----------

#[allow(clippy::too_many_arguments)]
fn conv_ref(
    x: &[f32],
    w: &[f32],
    cu_seqlens: &[i32],
    in_slots: &[i32],
    out_slots: &[i32],
    c_dim: usize,
    k_size: usize,
    units: usize,
    stride0: usize,
    silu: bool,
    state_buf: &mut [f32],
) -> Vec<f32> {
    let state_len = k_size - 1;
    let init = state_buf.to_vec();
    let mut y = vec![0.0f32; x.len()];
    for b in 0..in_slots.len() {
        let start = cu_seqlens[b] as usize;
        let end = cu_seqlens[b + 1] as usize;
        let seq_len = end - start;
        let in_slot = in_slots[b];
        let out_slot = out_slots[b];
        let read_in = in_slot >= 0 && (in_slot as usize) < units;
        let write_out = out_slot >= 0 && (out_slot as usize) < units;
        let in_base = if read_in { (in_slot as usize + 1) * stride0 } else { 0 };
        let out_base = if write_out { (out_slot as usize + 1) * stride0 } else { 0 };

        for c in 0..c_dim {
            let mut hist = Vec::with_capacity(state_len + seq_len);
            for j in 0..state_len {
                hist.push(if read_in { init[in_base + j * c_dim + c] } else { 0.0 });
            }
            for i in 0..seq_len {
                hist.push(x[(start + i) * c_dim + c]);
            }
            for i in 0..seq_len {
                let mut acc = 0.0f32;
                for k in 0..k_size {
                    acc += w[c * k_size + k] * hist[i + k];
                }
                if silu {
                    acc /= 1.0 + (-acc).exp();
                }
                y[(start + i) * c_dim + c] = acc;
            }
            if write_out {
                for j in 0..state_len {
                    state_buf[out_base + j * c_dim + c] = hist[seq_len + j];
                }
            }
        }
    }
    y
}

fn gates_ref(a: &[f32], b: &[f32], a_log: &[f32], dt_bias: &[f32], h_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let n = a.len();
    let mut g = vec![0.0f32; n];
    let mut beta = vec![0.0f32; n];
    for i in 0..n {
        let h = i % h_dim;
        let av = a[i] + dt_bias[h];
        let sp = if av > 0.0 { av + (-av).exp().ln_1p() } else { av.exp().ln_1p() };
        g[i] = -a_log[h].exp() * sp;
        beta[i] = 1.0 / (1.0 + (-b[i]).exp());
    }
    (g, beta)
}

#[allow(clippy::too_many_arguments)]
fn gdr_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    cu_seqlens: &[i32],
    in_slots: &[i32],
    out_slots: &[i32],
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    units: usize,
    stride0: usize,
    scale: f32,
    l2norm_qk: bool,
    state_buf: &mut [f32],
) -> Vec<f32> {
    let init = state_buf.to_vec();
    let mut o = vec![0.0f32; v.len()];
    let head_ratio = hv / hk;
    for b in 0..in_slots.len() {
        let start = cu_seqlens[b] as usize;
        let end = cu_seqlens[b + 1] as usize;
        let in_slot = in_slots[b];
        let out_slot = out_slots[b];
        let read_in = in_slot >= 0 && (in_slot as usize) < units;
        let write_out = out_slot >= 0 && (out_slot as usize) < units;
        let in_base = if read_in { (in_slot as usize + 1) * stride0 } else { 0 };
        let out_base = if write_out { (out_slot as usize + 1) * stride0 } else { 0 };

        for h in 0..hv {
            let kh = h / head_ratio;
            let mut s = if read_in {
                init[in_base + h * dk * dv..in_base + (h + 1) * dk * dv].to_vec()
            } else {
                vec![0.0f32; dk * dv]
            };

            for t in start..end {
                let mut qt = q[(t * hk + kh) * dk..(t * hk + kh + 1) * dk].to_vec();
                let mut kt = k[(t * hk + kh) * dk..(t * hk + kh + 1) * dk].to_vec();
                if l2norm_qk {
                    let q_inv = 1.0 / (qt.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
                    let k_inv = 1.0 / (kt.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
                    for x in &mut qt {
                        *x *= q_inv;
                    }
                    for x in &mut kt {
                        *x *= k_inv;
                    }
                }
                for x in &mut qt {
                    *x *= scale;
                }

                let decay = g[t * hv + h].exp();
                let beta_t = beta[t * hv + h];
                for x in &mut s {
                    *x *= decay;
                }
                let mut u = vec![0.0f32; dv];
                for iv in 0..dv {
                    let kv_mem: f32 = (0..dk).map(|ik| s[ik * dv + iv] * kt[ik]).sum();
                    u[iv] = (v[(t * hv + h) * dv + iv] - kv_mem) * beta_t;
                }
                for ik in 0..dk {
                    for iv in 0..dv {
                        s[ik * dv + iv] += kt[ik] * u[iv];
                    }
                }
                for iv in 0..dv {
                    o[(t * hv + h) * dv + iv] = (0..dk).map(|ik| s[ik * dv + iv] * qt[ik]).sum();
                }
            }

            if write_out {
                state_buf[out_base + h * dk * dv..out_base + (h + 1) * dk * dv].copy_from_slice(&s);
            }
        }
    }
    o
}

// ---------- Tests ----------

fn check_gdn_conv<T: Float>(gpu: &mut Gpu) {
    let op = conv_op::<T>(gpu);
    let (c, k, units) = (40usize, 4usize, 6usize);
    let unit_numel = (k - 1) * c;

    // B=3: lengths 5 (fresh), 1 (in-place decode), 2 (padding with out=-1); silu=1.
    {
        let cu = [0i32, 5, 6, 8];
        let in_slots = [-1i32, 3, -1];
        let out_slots = [1i32, 3, -1];
        let rows = 8usize;
        let x = values_in::<T>(rows * c, 10, -2.0, 2.0);
        let w = values_in::<T>(c * k, 11, -1.0, 1.0);
        let slot3 = values_in::<T>(unit_numel, 12, -2.0, 2.0);

        let (_dx, tx) = gpu.upload::<T>(&x, &[rows as i64, c as i64]);
        let (_dw, tw) = gpu.upload::<T>(&w, &[c as i64, k as i64]);
        let (_dcu, tcu) = gpu.upload_i32(&cu, &[4]);
        let (_din, tin) = gpu.upload_i32(&in_slots, &[3]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[3]);
        let (_dckpt, tckpt) = upload_no_ckpt(gpu, rows);
        let (dy, ty) = gpu.empty(&[rows as i64, c as i64], T::DTYPE);
        let (ds, ts, mut want_state, stride0) =
            make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[(3, &slot3)]);

        gpu.run(&op, [("silu", 1i32.into())], &[tx, tw, tcu, tin, tout, tckpt], &[ty, ts]);
        let want_y = conv_ref(&x, &w, &cu, &in_slots, &out_slots, c, k, units, stride0, true, &mut want_state);
        assert_close("gdn_conv silu=1 y", &gpu.download::<T>(&dy, rows * c), &want_y);
        assert_bits_eq("gdn_conv silu=1 state", &gpu.download::<T>(&ds, want_state.len()), &want_state);
    }

    // silu=0, zero-length padding sequence, fork, and slot >= U safety guard.
    {
        let cu = [0i32, 5, 6, 6, 7];
        let in_slots = [0i32, 4, -1, units as i32];
        let out_slots = [2i32, 4, -1, units as i32];
        let rows = 7usize;
        let x = values_in::<T>(rows * c, 13, -2.0, 2.0);
        let w = values_in::<T>(c * k, 14, -1.0, 1.0);
        let slot0 = values_in::<T>(unit_numel, 15, -2.0, 2.0);
        let slot4 = values_in::<T>(unit_numel, 16, -2.0, 2.0);

        let (_dx, tx) = gpu.upload::<T>(&x, &[rows as i64, c as i64]);
        let (_dw, tw) = gpu.upload::<T>(&w, &[c as i64, k as i64]);
        let (_dcu, tcu) = gpu.upload_i32(&cu, &[5]);
        let (_din, tin) = gpu.upload_i32(&in_slots, &[4]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[4]);
        let (_dckpt, tckpt) = upload_no_ckpt(gpu, rows);
        let (dy, ty) = gpu.empty(&[rows as i64, c as i64], T::DTYPE);
        let (ds, ts, mut want_state, stride0) =
            make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[(0, &slot0), (4, &slot4)]);

        gpu.run(&op, [("silu", 0i32.into())], &[tx, tw, tcu, tin, tout, tckpt], &[ty, ts]);
        let want_y = conv_ref(&x, &w, &cu, &in_slots, &out_slots, c, k, units, stride0, false, &mut want_state);
        assert_close("gdn_conv silu=0 y", &gpu.download::<T>(&dy, rows * c), &want_y);
        assert_bits_eq("gdn_conv silu=0 state", &gpu.download::<T>(&ds, want_state.len()), &want_state);
    }

    // Multi-block channels (C=300 > 256).
    {
        let (c_big, rows, units_big) = (300usize, 4usize, 2usize);
        let cu = [0i32, 3, 4];
        let in_slots = [-1i32, 0];
        let out_slots = [1i32, 0];
        let x = values_in::<T>(rows * c_big, 17, -1.5, 1.5);
        let w = values_in::<T>(c_big * k, 18, -1.0, 1.0);
        let slot0 = values_in::<T>((k - 1) * c_big, 19, -1.5, 1.5);

        let (_dx, tx) = gpu.upload::<T>(&x, &[rows as i64, c_big as i64]);
        let (_dw, tw) = gpu.upload::<T>(&w, &[c_big as i64, k as i64]);
        let (_dcu, tcu) = gpu.upload_i32(&cu, &[3]);
        let (_din, tin) = gpu.upload_i32(&in_slots, &[2]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[2]);
        let (_dckpt, tckpt) = upload_no_ckpt(gpu, rows);
        let (dy, ty) = gpu.empty(&[rows as i64, c_big as i64], T::DTYPE);
        let (ds, ts, mut want_state, stride0) =
            make_padded_cache::<T>(gpu, units_big, &[(k - 1) as i64, c_big as i64], &[(0, &slot0)]);

        gpu.run(&op, [("silu", 1i32.into())], &[tx, tw, tcu, tin, tout, tckpt], &[ty, ts]);
        let want_y = conv_ref(&x, &w, &cu, &in_slots, &out_slots, c_big, k, units_big, stride0, true, &mut want_state);
        assert_close("gdn_conv C=300 y", &gpu.download::<T>(&dy, rows * c_big), &want_y);
        assert_bits_eq("gdn_conv C=300 state", &gpu.download::<T>(&ds, want_state.len()), &want_state);
    }
}

fn check_gdn_gates<T: Float>(gpu: &mut Gpu) {
    let op = gates_op::<T>(gpu);
    let (rows, h) = (8usize, 32usize);
    let mut a = values_in::<T>(rows * h, 20, -2.0, 2.0);
    let mut b = values_in::<T>(rows * h, 21, -2.0, 2.0);
    // Exercise softplus and sigmoid saturation regimes.
    a[0] = T::from_f32(30.0).to_f32();
    a[1] = T::from_f32(-30.0).to_f32();
    b[0] = T::from_f32(30.0).to_f32();
    b[1] = T::from_f32(-30.0).to_f32();
    let a_log = values_in::<f32>(h, 22, -1.0, 1.0);
    let dt_bias = values_in::<f32>(h, 23, -1.0, 1.0);

    let (_da, ta) = gpu.upload::<T>(&a, &[rows as i64, h as i64]);
    let (_db, tb) = gpu.upload::<T>(&b, &[rows as i64, h as i64]);
    let (_dal, tal) = gpu.upload::<f32>(&a_log, &[h as i64]);
    let (_ddt, tdt) = gpu.upload::<f32>(&dt_bias, &[h as i64]);
    let (dg, tg) = gpu.empty(&[rows as i64, h as i64], DType::F32);
    let (dbeta, tbeta) = gpu.empty(&[rows as i64, h as i64], DType::F32);

    gpu.run(&op, no_attrs(), &[ta, tb, tal, tdt], &[tg, tbeta]);
    let (want_g, want_beta) = gates_ref(&a, &b, &a_log, &dt_bias, h);
    assert_close("gdn_gates g", &gpu.download::<f32>(&dg, rows * h), &want_g);
    assert_close("gdn_gates beta", &gpu.download::<f32>(&dbeta, rows * h), &want_beta);
}

fn check_gated_delta_rule<T: Float>(gpu: &mut Gpu) {
    let op = gdr_op::<T>(gpu);
    let (hk, hv, dk, dv, units) = (2usize, 4usize, 16usize, 16usize, 6usize);
    let unit_numel = hv * dk * dv;

    // B=3: lengths 5 (fresh), 1 (in-place), 2 (padding out=-1); l2norm_qk=1.
    {
        let cu = [0i32, 5, 6, 8];
        let in_slots = [-1i32, 3, -1];
        let out_slots = [1i32, 3, -1];
        let rows = 8usize;
        let scale = 1.0 / (dk as f32).sqrt();
        let q = values_in::<T>(rows * hk * dk, 30, -2.0, 2.0);
        let k = values_in::<T>(rows * hk * dk, 31, -2.0, 2.0);
        let v = values_in::<T>(rows * hv * dv, 32, -2.0, 2.0);
        let g = values_in::<f32>(rows * hv, 33, -1.5, -0.05);
        let beta = values_in::<f32>(rows * hv, 34, 0.05, 0.95);
        let slot3 = values_in::<f32>(unit_numel, 35, -0.5, 0.5);

        let (_dq, tq) = gpu.upload::<T>(&q, &[rows as i64, hk as i64, dk as i64]);
        let (_dk, tk) = gpu.upload::<T>(&k, &[rows as i64, hk as i64, dk as i64]);
        let (_dv, tv) = gpu.upload::<T>(&v, &[rows as i64, hv as i64, dv as i64]);
        let (_dg, tg) = gpu.upload::<f32>(&g, &[rows as i64, hv as i64]);
        let (_db, tb) = gpu.upload::<f32>(&beta, &[rows as i64, hv as i64]);
        let (_dcu, tcu) = gpu.upload_i32(&cu, &[4]);
        let (_din, tin) = gpu.upload_i32(&in_slots, &[3]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[3]);
        let (_dckpt, tckpt) = upload_no_ckpt(gpu, rows);
        let (do_reg, to) = gpu.empty(&[rows as i64, hv as i64, dv as i64], T::DTYPE);
        let (ds, ts, mut want_state, stride0) =
            make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[(3, &slot3)]);

        gpu.run(
            &op,
            [("scale", scale.into()), ("l2norm_qk", 1i32.into())],
            &[tq, tk, tv, tg, tb, tcu, tin, tout, tckpt],
            &[to, ts],
        );
        let want_o = gdr_ref(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &cu,
            &in_slots,
            &out_slots,
            hk,
            hv,
            dk,
            dv,
            units,
            stride0,
            scale,
            true,
            &mut want_state,
        );
        assert_close("gdr l2norm=1 o", &gpu.download::<T>(&do_reg, rows * hv * dv), &want_o);
        assert_f32_cache_eq(
            "gdr l2norm=1 state",
            &gpu.download::<f32>(&ds, want_state.len()),
            &want_state,
            &out_slots,
            units,
            unit_numel,
            stride0,
        );
    }

    // l2norm_qk=0, zero-length padding sequence, fork, and slot >= U safety guard.
    {
        let cu = [0i32, 5, 6, 6, 7];
        let in_slots = [0i32, 4, -1, units as i32];
        let out_slots = [2i32, 4, -1, units as i32];
        let rows = 7usize;
        let scale = 0.25f32;
        let q = values_in::<T>(rows * hk * dk, 40, -1.0, 1.0);
        let k = values_in::<T>(rows * hk * dk, 41, -0.3, 0.3);
        let v = values_in::<T>(rows * hv * dv, 42, -1.0, 1.0);
        let g = values_in::<f32>(rows * hv, 43, -1.5, -0.05);
        let beta = values_in::<f32>(rows * hv, 44, 0.05, 0.95);
        let slot0 = values_in::<f32>(unit_numel, 45, -0.5, 0.5);
        let slot4 = values_in::<f32>(unit_numel, 46, -0.5, 0.5);

        let (_dq, tq) = gpu.upload::<T>(&q, &[rows as i64, hk as i64, dk as i64]);
        let (_dk, tk) = gpu.upload::<T>(&k, &[rows as i64, hk as i64, dk as i64]);
        let (_dv, tv) = gpu.upload::<T>(&v, &[rows as i64, hv as i64, dv as i64]);
        let (_dg, tg) = gpu.upload::<f32>(&g, &[rows as i64, hv as i64]);
        let (_db, tb) = gpu.upload::<f32>(&beta, &[rows as i64, hv as i64]);
        let (_dcu, tcu) = gpu.upload_i32(&cu, &[5]);
        let (_din, tin) = gpu.upload_i32(&in_slots, &[4]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[4]);
        let (_dckpt, tckpt) = upload_no_ckpt(gpu, rows);
        let (do_reg, to) = gpu.empty(&[rows as i64, hv as i64, dv as i64], T::DTYPE);
        let (ds, ts, mut want_state, stride0) =
            make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[(0, &slot0), (4, &slot4)]);

        gpu.run(
            &op,
            [("scale", scale.into()), ("l2norm_qk", 0i32.into())],
            &[tq, tk, tv, tg, tb, tcu, tin, tout, tckpt],
            &[to, ts],
        );
        let want_o = gdr_ref(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &cu,
            &in_slots,
            &out_slots,
            hk,
            hv,
            dk,
            dv,
            units,
            stride0,
            scale,
            false,
            &mut want_state,
        );
        assert_close("gdr l2norm=0 o", &gpu.download::<T>(&do_reg, rows * hv * dv), &want_o);
        assert_f32_cache_eq(
            "gdr l2norm=0 state",
            &gpu.download::<f32>(&ds, want_state.len()),
            &want_state,
            &out_slots,
            units,
            unit_numel,
            stride0,
        );
    }

    // Qwen3.5 head dimension Dk=Dv=128 (multi-tile Dv and multi-iteration Dk reduction).
    {
        let (hk_q, hv_q, dk_q, dv_q, units_q) = (2usize, 4usize, 128usize, 128usize, 3usize);
        let unit_numel_q = hv_q * dk_q * dv_q;
        let cu = [0i32, 3, 4];
        let in_slots = [-1i32, 0];
        let out_slots = [1i32, 0];
        let rows = 4usize;
        let scale = 1.0 / (dk_q as f32).sqrt();
        let q = values_in::<T>(rows * hk_q * dk_q, 50, -1.0, 1.0);
        let k = values_in::<T>(rows * hk_q * dk_q, 51, -1.0, 1.0);
        let v = values_in::<T>(rows * hv_q * dv_q, 52, -1.0, 1.0);
        let g = values_in::<f32>(rows * hv_q, 53, -1.5, -0.05);
        let beta = values_in::<f32>(rows * hv_q, 54, 0.05, 0.95);
        let slot0 = values_in::<f32>(unit_numel_q, 55, -0.2, 0.2);

        let (_dq, tq) = gpu.upload::<T>(&q, &[rows as i64, hk_q as i64, dk_q as i64]);
        let (_dk, tk) = gpu.upload::<T>(&k, &[rows as i64, hk_q as i64, dk_q as i64]);
        let (_dv, tv) = gpu.upload::<T>(&v, &[rows as i64, hv_q as i64, dv_q as i64]);
        let (_dg, tg) = gpu.upload::<f32>(&g, &[rows as i64, hv_q as i64]);
        let (_db, tb) = gpu.upload::<f32>(&beta, &[rows as i64, hv_q as i64]);
        let (_dcu, tcu) = gpu.upload_i32(&cu, &[3]);
        let (_din, tin) = gpu.upload_i32(&in_slots, &[2]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[2]);
        let (_dckpt, tckpt) = upload_no_ckpt(gpu, rows);
        let (do_reg, to) = gpu.empty(&[rows as i64, hv_q as i64, dv_q as i64], T::DTYPE);
        let (ds, ts, mut want_state, stride0) =
            make_padded_cache::<f32>(gpu, units_q, &[hv_q as i64, dk_q as i64, dv_q as i64], &[(0, &slot0)]);

        gpu.run(
            &op,
            [("scale", scale.into()), ("l2norm_qk", 1i32.into())],
            &[tq, tk, tv, tg, tb, tcu, tin, tout, tckpt],
            &[to, ts],
        );
        let want_o = gdr_ref(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &cu,
            &in_slots,
            &out_slots,
            hk_q,
            hv_q,
            dk_q,
            dv_q,
            units_q,
            stride0,
            scale,
            true,
            &mut want_state,
        );
        assert_close("gdr D=128 o", &gpu.download::<T>(&do_reg, rows * hv_q * dv_q), &want_o);
        assert_f32_cache_eq(
            "gdr D=128 state",
            &gpu.download::<f32>(&ds, want_state.len()),
            &want_state,
            &out_slots,
            units_q,
            unit_numel_q,
            stride0,
        );
    }
}

fn check_split_equivalence<T: Float>(gpu: &mut Gpu) {
    // gdn_conv: 9 tokens in one step == 6 then 3 with state carried in-place through slot 2.
    {
        let op = conv_op::<T>(gpu);
        let (c, k, units) = (40usize, 4usize, 4usize);
        let unit_numel = (k - 1) * c;
        let x = values_in::<T>(9 * c, 60, -2.0, 2.0);
        let w = values_in::<T>(c * k, 61, -1.0, 1.0);
        let (_dw, tw) = gpu.upload::<T>(&w, &[c as i64, k as i64]);

        // Single 9-token step -> slot 0.
        let (_dx9, tx9) = gpu.upload::<T>(&x, &[9, c as i64]);
        let (_dcu9, tcu9) = gpu.upload_i32(&[0, 9], &[2]);
        let (_din9, tin9) = gpu.upload_i32(&[-1], &[1]);
        let (_dout9, tout9) = gpu.upload_i32(&[0], &[1]);
        let (_dckpt9, tckpt9) = upload_no_ckpt(gpu, 9);
        let (dy9, ty9) = gpu.empty(&[9, c as i64], T::DTYPE);
        let (ds9, ts9, _, stride0) = make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[]);
        gpu.run(&op, [("silu", 1i32.into())], &[tx9, tw, tcu9, tin9, tout9, tckpt9], &[ty9, ts9]);

        // Split: 6 tokens (-1 -> 2), then 3 tokens (2 -> 2 in-place).
        let (ds_s, ts_s, _, _) = make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[]);
        let (_dx6, tx6) = gpu.upload::<T>(&x[..6 * c], &[6, c as i64]);
        let (_dcu6, tcu6) = gpu.upload_i32(&[0, 6], &[2]);
        let (_din6, tin6) = gpu.upload_i32(&[-1], &[1]);
        let (_dout6, tout6) = gpu.upload_i32(&[2], &[1]);
        let (_dckpt6, tckpt6) = upload_no_ckpt(gpu, 6);
        let (dy6, ty6) = gpu.empty(&[6, c as i64], T::DTYPE);
        gpu.run(&op, [("silu", 1i32.into())], &[tx6, tw, tcu6, tin6, tout6, tckpt6], &[ty6, ts_s]);

        let (_dx3, tx3) = gpu.upload::<T>(&x[6 * c..], &[3, c as i64]);
        let (_dcu3, tcu3) = gpu.upload_i32(&[0, 3], &[2]);
        let (_din3, tin3) = gpu.upload_i32(&[2], &[1]);
        let (_dout3, tout3) = gpu.upload_i32(&[2], &[1]);
        let (_dckpt3, tckpt3) = upload_no_ckpt(gpu, 3);
        let (dy3, ty3) = gpu.empty(&[3, c as i64], T::DTYPE);
        gpu.run(&op, [("silu", 1i32.into())], &[tx3, tw, tcu3, tin3, tout3, tckpt3], &[ty3, ts_s]);

        let mut split_y = gpu.download::<T>(&dy6, 6 * c);
        split_y.extend(gpu.download::<T>(&dy3, 3 * c));
        let whole_y: Vec<f32> = gpu.download::<T>(&dy9, 9 * c).into_iter().map(T::to_f32).collect();
        assert_bits_eq("gdn_conv split y", &split_y, &whole_y);

        let st9 = gpu.download::<T>(&ds9, (units + 2) * stride0);
        let st_s = gpu.download::<T>(&ds_s, (units + 2) * stride0);
        let whole_slot: Vec<f32> = st9[stride0..stride0 + unit_numel].iter().map(|&v| v.to_f32()).collect();
        let split_slot = &st_s[3 * stride0..3 * stride0 + unit_numel];
        assert_bits_eq("gdn_conv split state", split_slot, &whole_slot);
    }

    // gated_delta_rule: 9 tokens in one step == 6 then 3 with state carried in-place through slot 2.
    {
        let op = gdr_op::<T>(gpu);
        let (hk, hv, dk, dv, units) = (2usize, 4usize, 16usize, 16usize, 4usize);
        let unit_numel = hv * dk * dv;
        let scale = 1.0 / (dk as f32).sqrt();
        let q = values_in::<T>(9 * hk * dk, 70, -2.0, 2.0);
        let k = values_in::<T>(9 * hk * dk, 71, -2.0, 2.0);
        let v = values_in::<T>(9 * hv * dv, 72, -2.0, 2.0);
        let g = values_in::<f32>(9 * hv, 73, -1.5, -0.05);
        let beta = values_in::<f32>(9 * hv, 74, 0.05, 0.95);
        let attrs = [("scale", AttrValue::from(scale)), ("l2norm_qk", 1i32.into())];

        // Single 9-token step -> slot 0.
        let (_dq9, tq9) = gpu.upload::<T>(&q, &[9, hk as i64, dk as i64]);
        let (_dk9, tk9) = gpu.upload::<T>(&k, &[9, hk as i64, dk as i64]);
        let (_dv9, tv9) = gpu.upload::<T>(&v, &[9, hv as i64, dv as i64]);
        let (_dg9, tg9) = gpu.upload::<f32>(&g, &[9, hv as i64]);
        let (_db9, tb9) = gpu.upload::<f32>(&beta, &[9, hv as i64]);
        let (_dcu9, tcu9) = gpu.upload_i32(&[0, 9], &[2]);
        let (_din9, tin9) = gpu.upload_i32(&[-1], &[1]);
        let (_dout9, tout9) = gpu.upload_i32(&[0], &[1]);
        let (_dckpt9, tckpt9) = upload_no_ckpt(gpu, 9);
        let (do9, to9) = gpu.empty(&[9, hv as i64, dv as i64], T::DTYPE);
        let (ds9, ts9, _, stride0) = make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[]);
        gpu.run(&op, attrs.clone(), &[tq9, tk9, tv9, tg9, tb9, tcu9, tin9, tout9, tckpt9], &[to9, ts9]);

        // Split: 6 tokens (-1 -> 2), then 3 tokens (2 -> 2 in-place).
        let (ds_s, ts_s, _, _) = make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[]);
        let (_dq6, tq6) = gpu.upload::<T>(&q[..6 * hk * dk], &[6, hk as i64, dk as i64]);
        let (_dk6, tk6) = gpu.upload::<T>(&k[..6 * hk * dk], &[6, hk as i64, dk as i64]);
        let (_dv6, tv6) = gpu.upload::<T>(&v[..6 * hv * dv], &[6, hv as i64, dv as i64]);
        let (_dg6, tg6) = gpu.upload::<f32>(&g[..6 * hv], &[6, hv as i64]);
        let (_db6, tb6) = gpu.upload::<f32>(&beta[..6 * hv], &[6, hv as i64]);
        let (_dcu6, tcu6) = gpu.upload_i32(&[0, 6], &[2]);
        let (_din6, tin6) = gpu.upload_i32(&[-1], &[1]);
        let (_dout6, tout6) = gpu.upload_i32(&[2], &[1]);
        let (_dckpt6, tckpt6) = upload_no_ckpt(gpu, 6);
        let (do6, to6) = gpu.empty(&[6, hv as i64, dv as i64], T::DTYPE);
        gpu.run(&op, attrs.clone(), &[tq6, tk6, tv6, tg6, tb6, tcu6, tin6, tout6, tckpt6], &[to6, ts_s]);

        let (_dq3, tq3) = gpu.upload::<T>(&q[6 * hk * dk..], &[3, hk as i64, dk as i64]);
        let (_dk3, tk3) = gpu.upload::<T>(&k[6 * hk * dk..], &[3, hk as i64, dk as i64]);
        let (_dv3, tv3) = gpu.upload::<T>(&v[6 * hv * dv..], &[3, hv as i64, dv as i64]);
        let (_dg3, tg3) = gpu.upload::<f32>(&g[6 * hv..], &[3, hv as i64]);
        let (_db3, tb3) = gpu.upload::<f32>(&beta[6 * hv..], &[3, hv as i64]);
        let (_dcu3, tcu3) = gpu.upload_i32(&[0, 3], &[2]);
        let (_din3, tin3) = gpu.upload_i32(&[2], &[1]);
        let (_dout3, tout3) = gpu.upload_i32(&[2], &[1]);
        let (_dckpt3, tckpt3) = upload_no_ckpt(gpu, 3);
        let (do3, to3) = gpu.empty(&[3, hv as i64, dv as i64], T::DTYPE);
        gpu.run(&op, attrs, &[tq3, tk3, tv3, tg3, tb3, tcu3, tin3, tout3, tckpt3], &[to3, ts_s]);

        let mut split_o = gpu.download::<T>(&do6, 6 * hv * dv);
        split_o.extend(gpu.download::<T>(&do3, 3 * hv * dv));
        let whole_o: Vec<f32> = gpu.download::<T>(&do9, 9 * hv * dv).into_iter().map(T::to_f32).collect();
        assert_bits_eq("gdr split o", &split_o, &whole_o);

        let st9 = gpu.download::<f32>(&ds9, (units + 2) * stride0);
        let st_s = gpu.download::<f32>(&ds_s, (units + 2) * stride0);
        assert_bits_eq(
            "gdr split state",
            &st_s[3 * stride0..3 * stride0 + unit_numel],
            &st9[stride0..stride0 + unit_numel],
        );
    }
}

fn check_fork<T: Float>(gpu: &mut Gpu) {
    // Forking two sequences from shared checkpoint slot 1 -> slots 2 and 3 leaves slot 1 untouched.
    {
        let op = conv_op::<T>(gpu);
        let (c, k, units) = (40usize, 4usize, 5usize);
        let unit_numel = (k - 1) * c;
        let cu = [0i32, 3, 5];
        let in_slots = [1i32, 1];
        let out_slots = [2i32, 3];
        let x = values_in::<T>(5 * c, 80, -2.0, 2.0);
        let w = values_in::<T>(c * k, 81, -1.0, 1.0);
        let checkpoint = values_in::<T>(unit_numel, 82, -2.0, 2.0);

        let (_dx, tx) = gpu.upload::<T>(&x, &[5, c as i64]);
        let (_dw, tw) = gpu.upload::<T>(&w, &[c as i64, k as i64]);
        let (_dcu, tcu) = gpu.upload_i32(&cu, &[3]);
        let (_din, tin) = gpu.upload_i32(&in_slots, &[2]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[2]);
        let (_dckpt, tckpt) = upload_no_ckpt(gpu, 5);
        let (dy, ty) = gpu.empty(&[5, c as i64], T::DTYPE);
        let (ds, ts, mut want_state, stride0) =
            make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[(1, &checkpoint)]);

        gpu.run(&op, [("silu", 1i32.into())], &[tx, tw, tcu, tin, tout, tckpt], &[ty, ts]);
        let want_y = conv_ref(&x, &w, &cu, &in_slots, &out_slots, c, k, units, stride0, true, &mut want_state);
        assert_close("gdn_conv fork y", &gpu.download::<T>(&dy, 5 * c), &want_y);
        let got_state = gpu.download::<T>(&ds, want_state.len());
        assert_bits_eq(
            "gdn_conv fork input slot untouched",
            &got_state[2 * stride0..2 * stride0 + unit_numel],
            &checkpoint,
        );
        assert_bits_eq("gdn_conv fork full state", &got_state, &want_state);
    }

    {
        let op = gdr_op::<T>(gpu);
        let (hk, hv, dk, dv, units) = (2usize, 4usize, 16usize, 16usize, 5usize);
        let unit_numel = hv * dk * dv;
        let cu = [0i32, 3, 5];
        let in_slots = [1i32, 1];
        let out_slots = [2i32, 3];
        let scale = 1.0 / (dk as f32).sqrt();
        let q = values_in::<T>(5 * hk * dk, 90, -2.0, 2.0);
        let k = values_in::<T>(5 * hk * dk, 91, -2.0, 2.0);
        let v = values_in::<T>(5 * hv * dv, 92, -2.0, 2.0);
        let g = values_in::<f32>(5 * hv, 93, -1.5, -0.05);
        let beta = values_in::<f32>(5 * hv, 94, 0.05, 0.95);
        let checkpoint = values_in::<f32>(unit_numel, 95, -0.5, 0.5);

        let (_dq, tq) = gpu.upload::<T>(&q, &[5, hk as i64, dk as i64]);
        let (_dk, tk) = gpu.upload::<T>(&k, &[5, hk as i64, dk as i64]);
        let (_dv, tv) = gpu.upload::<T>(&v, &[5, hv as i64, dv as i64]);
        let (_dg, tg) = gpu.upload::<f32>(&g, &[5, hv as i64]);
        let (_db, tb) = gpu.upload::<f32>(&beta, &[5, hv as i64]);
        let (_dcu, tcu) = gpu.upload_i32(&cu, &[3]);
        let (_din, tin) = gpu.upload_i32(&in_slots, &[2]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[2]);
        let (_dckpt, tckpt) = upload_no_ckpt(gpu, 5);
        let (do_reg, to) = gpu.empty(&[5, hv as i64, dv as i64], T::DTYPE);
        let (ds, ts, mut want_state, stride0) =
            make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[(1, &checkpoint)]);

        gpu.run(
            &op,
            [("scale", scale.into()), ("l2norm_qk", 1i32.into())],
            &[tq, tk, tv, tg, tb, tcu, tin, tout, tckpt],
            &[to, ts],
        );
        let want_o = gdr_ref(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &cu,
            &in_slots,
            &out_slots,
            hk,
            hv,
            dk,
            dv,
            units,
            stride0,
            scale,
            true,
            &mut want_state,
        );
        assert_close("gdr fork o", &gpu.download::<T>(&do_reg, 5 * hv * dv), &want_o);
        let got_state = gpu.download::<f32>(&ds, want_state.len());
        assert_bits_eq("gdr fork input slot untouched", &got_state[2 * stride0..2 * stride0 + unit_numel], &checkpoint);
        assert_f32_cache_eq("gdr fork full state", &got_state, &want_state, &out_slots, units, unit_numel, stride0);
    }
}

fn expect_invalid_arg(gpu: &Gpu, inst: &OpInstance, inputs: &[TensorDesc], outputs: &[TensorDesc]) {
    let mut outs = outputs.to_vec();
    let err = unsafe { inst.launch(inputs, &mut outs, None, &gpu.stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "expected OI_ERR_INVALID_ARG, got {err}");
}

#[test]
fn gdn_conv_matches_reference() {
    let mut gpu = Gpu::new();
    check_gdn_conv::<f32>(&mut gpu);
    check_gdn_conv::<bf16>(&mut gpu);
}

#[test]
fn gdn_gates_matches_reference() {
    let mut gpu = Gpu::new();
    check_gdn_gates::<f32>(&mut gpu);
    check_gdn_gates::<bf16>(&mut gpu);
}

#[test]
fn gated_delta_rule_matches_reference() {
    let mut gpu = Gpu::new();
    check_gated_delta_rule::<f32>(&mut gpu);
    check_gated_delta_rule::<bf16>(&mut gpu);
}

#[test]
fn gated_delta_rule_row_strided_qkv() {
    let mut gpu = Gpu::new();
    let op = gdr_op::<bf16>(&mut gpu);
    let (rows, hk, hv, dk, dv, units) = (6usize, 2usize, 4usize, 32usize, 32usize, 4usize);
    let unit_numel = hv * dk * dv;
    let q_cols = hk * dk;
    let v_cols = hv * dv;
    let row_stride = 2 * q_cols + v_cols;
    let cu = [0i32, 4, 6];
    let in_slots = [-1i32, 2];
    let out_slots = [1i32, 2];
    let scale = 1.0 / (dk as f32).sqrt();

    let q = values_in::<bf16>(rows * q_cols, 100, -1.5, 1.5);
    let k = values_in::<bf16>(rows * q_cols, 101, -1.5, 1.5);
    let v = values_in::<bf16>(rows * v_cols, 102, -1.5, 1.5);
    let mut qkv = vec![0.0f32; rows * row_stride];
    for t in 0..rows {
        let row = t * row_stride;
        qkv[row..row + q_cols].copy_from_slice(&q[t * q_cols..(t + 1) * q_cols]);
        qkv[row + q_cols..row + 2 * q_cols].copy_from_slice(&k[t * q_cols..(t + 1) * q_cols]);
        qkv[row + 2 * q_cols..row + row_stride].copy_from_slice(&v[t * v_cols..(t + 1) * v_cols]);
    }
    let g = values_in::<f32>(rows * hv, 103, -1.5, -0.05);
    let beta = values_in::<f32>(rows * hv, 104, 0.05, 0.95);
    let slot2 = values_in::<f32>(unit_numel, 105, -0.5, 0.5);

    let (dqkv, _) = gpu.upload::<bf16>(&qkv, &[rows as i64, row_stride as i64]);
    let elem = std::mem::size_of::<bf16>() as u64;
    let tq = unsafe {
        TensorDesc::from_raw_strided(
            dqkv.ptr(),
            &[rows as i64, hk as i64, dk as i64],
            &[row_stride as i64, dk as i64, 1],
            DType::BF16,
        )
    }
    .unwrap();
    let tk = unsafe {
        TensorDesc::from_raw_strided(
            dqkv.ptr() + (q_cols as u64) * elem,
            &[rows as i64, hk as i64, dk as i64],
            &[row_stride as i64, dk as i64, 1],
            DType::BF16,
        )
    }
    .unwrap();
    let tv = unsafe {
        TensorDesc::from_raw_strided(
            dqkv.ptr() + ((2 * q_cols) as u64) * elem,
            &[rows as i64, hv as i64, dv as i64],
            &[row_stride as i64, dv as i64, 1],
            DType::BF16,
        )
    }
    .unwrap();
    let (_dg, tg) = gpu.upload::<f32>(&g, &[rows as i64, hv as i64]);
    let (_db, tb) = gpu.upload::<f32>(&beta, &[rows as i64, hv as i64]);
    let (_dcu, tcu) = gpu.upload_i32(&cu, &[3]);
    let (_din, tin) = gpu.upload_i32(&in_slots, &[2]);
    let (_dout, tout) = gpu.upload_i32(&out_slots, &[2]);
    let (_dckpt, tckpt) = upload_no_ckpt(&gpu, rows);
    let (do_reg, to) = gpu.empty(&[rows as i64, hv as i64, dv as i64], DType::BF16);
    let (ds, ts, mut want_state, stride0) =
        make_padded_cache::<f32>(&gpu, units, &[hv as i64, dk as i64, dv as i64], &[(2, &slot2)]);

    gpu.run(
        &op,
        [("scale", scale.into()), ("l2norm_qk", 1i32.into())],
        &[tq, tk, tv, tg, tb, tcu, tin, tout, tckpt],
        &[to, ts],
    );
    let want_o = gdr_ref(
        &q,
        &k,
        &v,
        &g,
        &beta,
        &cu,
        &in_slots,
        &out_slots,
        hk,
        hv,
        dk,
        dv,
        units,
        stride0,
        scale,
        true,
        &mut want_state,
    );
    assert_close("gdr strided qkv o", &gpu.download::<bf16>(&do_reg, rows * v_cols), &want_o);
    assert_f32_cache_eq(
        "gdr strided qkv state",
        &gpu.download::<f32>(&ds, want_state.len()),
        &want_state,
        &out_slots,
        units,
        unit_numel,
        stride0,
    );
}

#[test]
fn state_ops_split_equivalence() {
    let mut gpu = Gpu::new();
    check_split_equivalence::<f32>(&mut gpu);
    check_split_equivalence::<bf16>(&mut gpu);
}

#[test]
fn state_ops_fork_preserves_input_slot() {
    let mut gpu = Gpu::new();
    check_fork::<f32>(&mut gpu);
    check_fork::<bf16>(&mut gpu);
}

#[test]
fn state_ops_reject_invalid_arguments() {
    let mut gpu = Gpu::new();
    let (f, bf, i) = (DType::F32, DType::BF16, DType::I32);

    // gdn_conv: bad conv_state shape, short leading stride, non-contiguous inner dim, bad ckpt_slots, bad dtype, bad attrs.
    {
        let op = conv_op::<f32>(&mut gpu);
        let inst = op.instantiate(0, [("silu", 1i32.into())]).unwrap();
        let (_dx, x) = gpu.empty(&[2, 8], f);
        let (_dw, w) = gpu.empty(&[8, 4], f);
        let (_dcu, cu) = gpu.upload_i32(&[0, 2], &[2]);
        let (_din, ins) = gpu.upload_i32(&[-1], &[1]);
        let (_dout, outs) = gpu.upload_i32(&[0], &[1]);
        let (_dckpt, ckpt) = upload_no_ckpt(&gpu, 2);
        let (_dy, y) = gpu.empty(&[2, 8], f);
        let (dcs, _cs) = gpu.empty(&[2, 3, 8], f);

        let wrong_state_shape = TensorDesc::on_device(&dcs, 0, &[2, 2, 8], f).unwrap();
        let short_stride = unsafe { TensorDesc::from_raw_strided(dcs.ptr(), &[2, 3, 8], &[20, 8, 1], f) }.unwrap();
        let bad_inner = unsafe { TensorDesc::from_raw_strided(dcs.ptr(), &[2, 3, 8], &[32, 9, 1], f) }.unwrap();
        for bad_cs in [wrong_state_shape, short_stride, bad_inner] {
            expect_invalid_arg(&gpu, &inst, &[x, w, cu, ins, outs, ckpt], &[y, bad_cs]);
        }

        let (_dbad_cu, bad_cu) = gpu.upload_i32(&[0, 1, 2], &[3]);
        let good_cs = TensorDesc::on_device(&dcs, 0, &[2, 3, 8], f).unwrap();
        expect_invalid_arg(&gpu, &inst, &[x, w, bad_cu, ins, outs, ckpt], &[y, good_cs]);

        // Wrong ckpt_slots length and non-contiguous ckpt_slots (a missing input never reaches the
        // kernel: the op's declaration rejects it first).
        let (_dbad_ckpt, bad_ckpt_len) = upload_no_ckpt(&gpu, 3);
        let (dckpt4, _) = upload_no_ckpt(&gpu, 4);
        let non_contig_ckpt = unsafe { TensorDesc::from_raw_strided(dckpt4.ptr(), &[2], &[2], i) }.unwrap();
        expect_invalid_arg(&gpu, &inst, &[x, w, cu, ins, outs, bad_ckpt_len], &[y, good_cs]);
        expect_invalid_arg(&gpu, &inst, &[x, w, cu, ins, outs, non_contig_ckpt], &[y, good_cs]);

        // Kernel rejects wrong slot dtype even when OpDecl allows it.
        let bad_dtype_op = gpu.op(
            "gdn_conv.cu",
            "bad_conv_dtype",
            &[f, f, i, f, i, i],
            &[f, f],
            AttrSchema::new([("silu", AttrType::Scalar(AttrScalar::I32))]).unwrap(),
        );
        let bad_dtype_inst = bad_dtype_op.instantiate(0, [("silu", 0i32.into())]).unwrap();
        let (_df, f_slot) = gpu.empty(&[1], f);
        expect_invalid_arg(&gpu, &bad_dtype_inst, &[x, w, cu, f_slot, outs, ckpt], &[y, good_cs]);

        let bad_ckpt_dtype_op = gpu.op(
            "gdn_conv.cu",
            "bad_conv_ckpt_dtype",
            &[f, f, i, i, i, f],
            &[f, f],
            AttrSchema::new([("silu", AttrType::Scalar(AttrScalar::I32))]).unwrap(),
        );
        let bad_ckpt_dtype_inst = bad_ckpt_dtype_op.instantiate(0, [("silu", 0i32.into())]).unwrap();
        let (_df2, f_ckpt) = gpu.empty(&[2], f);
        expect_invalid_arg(&gpu, &bad_ckpt_dtype_inst, &[x, w, cu, ins, outs, f_ckpt], &[y, good_cs]);

        // Kernel rejects wrong attrs length.
        let bad_attrs_op = gpu.op("gdn_conv.cu", "bad_conv_attrs", &[f, f, i, i, i, i], &[f, f], AttrSchema::empty());
        let bad_attrs_inst = bad_attrs_op.instantiate(0, no_attrs()).unwrap();
        expect_invalid_arg(&gpu, &bad_attrs_inst, &[x, w, cu, ins, outs, ckpt], &[y, good_cs]);
    }

    // gdn_gates: mismatched shape, non-contiguous input, bad dtype, non-empty attrs.
    {
        let op = gates_op::<f32>(&mut gpu);
        let inst = op.instantiate(0, no_attrs()).unwrap();
        let (da, a) = gpu.empty(&[4, 8], f);
        let (_db, b) = gpu.empty(&[4, 8], f);
        let (_db_bad, b_bad) = gpu.empty(&[4, 4], f);
        let (_dal, a_log) = gpu.empty(&[8], f);
        let (_ddt, dt_bias) = gpu.empty(&[8], f);
        let (_dg, g) = gpu.empty(&[4, 8], f);
        let (_dbeta, beta) = gpu.empty(&[4, 8], f);

        expect_invalid_arg(&gpu, &inst, &[a, b_bad, a_log, dt_bias], &[g, beta]);
        let non_contig = unsafe { TensorDesc::from_raw_strided(da.ptr(), &[2, 4], &[8, 1], f) }.unwrap();
        let (_db2, b2) = gpu.empty(&[2, 4], f);
        let (_dal2, a_log2) = gpu.empty(&[4], f);
        let (_dg2, g2) = gpu.empty(&[2, 4], f);
        expect_invalid_arg(&gpu, &inst, &[non_contig, b2, a_log2, a_log2], &[g2, g2]);

        let bad_dtype_op = gpu.op("gdn_gates.cu", "bad_gates_dtype", &[f, f, bf, f], &[f, f], AttrSchema::empty());
        let bad_dtype_inst = bad_dtype_op.instantiate(0, no_attrs()).unwrap();
        let (_dbf, bf_alog) = gpu.empty(&[8], bf);
        expect_invalid_arg(&gpu, &bad_dtype_inst, &[a, b, bf_alog, dt_bias], &[g, beta]);

        let bad_attrs_op = gpu.op(
            "gdn_gates.cu",
            "bad_gates_attrs",
            &[f, f, f, f],
            &[f, f],
            AttrSchema::new([("extra", AttrType::Scalar(AttrScalar::I32))]).unwrap(),
        );
        let bad_attrs_inst = bad_attrs_op.instantiate(0, [("extra", 1i32.into())]).unwrap();
        expect_invalid_arg(&gpu, &bad_attrs_inst, &[a, b, a_log, dt_bias], &[g, beta]);
    }

    // gated_delta_rule: Hv % Hk != 0, short state stride, bad inner stride, bad ckpt_slots, bad state dtype, Dk too large, bad attrs.
    {
        let op = gdr_op::<f32>(&mut gpu);
        let inst = op.instantiate(0, [("scale", 1.0f32.into()), ("l2norm_qk", 1i32.into())]).unwrap();
        let (_dq, q) = gpu.empty(&[2, 2, 16], f);
        let (_dk, k) = gpu.empty(&[2, 2, 16], f);
        let (_dv, v) = gpu.empty(&[2, 4, 16], f);
        let (_dg, g) = gpu.empty(&[2, 4], f);
        let (_db, beta) = gpu.empty(&[2, 4], f);
        let (_dcu, cu) = gpu.upload_i32(&[0, 2], &[2]);
        let (_din, ins) = gpu.upload_i32(&[-1], &[1]);
        let (_dout, outs) = gpu.upload_i32(&[0], &[1]);
        let (_dckpt, ckpt) = upload_no_ckpt(&gpu, 2);
        let (_do, o) = gpu.empty(&[2, 4, 16], f);
        let (ds, good_state) = gpu.empty(&[2, 4, 16, 16], f);

        // Hv % Hk != 0 (Hk=3, Hv=4).
        let (_dq3, q3) = gpu.empty(&[2, 3, 16], f);
        expect_invalid_arg(&gpu, &inst, &[q3, q3, v, g, beta, cu, ins, outs, ckpt], &[o, good_state]);

        // Bad state strides.
        let short_stride =
            unsafe { TensorDesc::from_raw_strided(ds.ptr(), &[2, 4, 16, 16], &[1000, 256, 16, 1], f) }.unwrap();
        let bad_inner =
            unsafe { TensorDesc::from_raw_strided(ds.ptr(), &[2, 4, 16, 16], &[1056, 256, 17, 1], f) }.unwrap();
        for bad_s in [short_stride, bad_inner] {
            expect_invalid_arg(&gpu, &inst, &[q, k, v, g, beta, cu, ins, outs, ckpt], &[o, bad_s]);
        }

        // Wrong ckpt_slots length and non-contiguous ckpt_slots (a missing input never reaches the
        // kernel: the op's declaration rejects it first).
        let (_dbad_ckpt, bad_ckpt_len) = upload_no_ckpt(&gpu, 3);
        let (dckpt4, _) = upload_no_ckpt(&gpu, 4);
        let non_contig_ckpt = unsafe { TensorDesc::from_raw_strided(dckpt4.ptr(), &[2], &[2], i) }.unwrap();
        expect_invalid_arg(&gpu, &inst, &[q, k, v, g, beta, cu, ins, outs, bad_ckpt_len], &[o, good_state]);
        expect_invalid_arg(&gpu, &inst, &[q, k, v, g, beta, cu, ins, outs, non_contig_ckpt], &[o, good_state]);

        // Dk exceeding the 48 KiB shared-memory tile limit.
        let (_dq_big, q_big) = gpu.empty(&[1, 1, 512], f);
        let (_dv_big, v_big) = gpu.empty(&[1, 1, 16], f);
        let (_dg_big, g_big) = gpu.empty(&[1, 1], f);
        let (_dcu_big, cu_big) = gpu.upload_i32(&[0, 1], &[2]);
        let (_dckpt_big, ckpt_big) = upload_no_ckpt(&gpu, 1);
        let (_ds_big, s_big) = gpu.empty(&[1, 1, 512, 16], f);
        expect_invalid_arg(
            &gpu,
            &inst,
            &[q_big, q_big, v_big, g_big, g_big, cu_big, ins, outs, ckpt_big],
            &[v_big, s_big],
        );

        // Kernel rejects bf16 state cache (must be f32).
        let bad_dtype_op = gpu.op(
            "gated_delta_rule.cu",
            "bad_gdr_state_dtype",
            &[f, f, f, f, f, i, i, i, i],
            &[f, bf],
            AttrSchema::new([
                ("scale", AttrType::Scalar(AttrScalar::F32)),
                ("l2norm_qk", AttrType::Scalar(AttrScalar::I32)),
            ])
            .unwrap(),
        );
        let bad_dtype_inst =
            bad_dtype_op.instantiate(0, [("scale", 1.0f32.into()), ("l2norm_qk", 0i32.into())]).unwrap();
        let (_ds_bf, s_bf) = gpu.empty(&[2, 4, 16, 16], bf);
        expect_invalid_arg(&gpu, &bad_dtype_inst, &[q, k, v, g, beta, cu, ins, outs, ckpt], &[o, s_bf]);

        // Kernel rejects wrong ckpt_slots dtype.
        let bad_ckpt_dtype_op = gpu.op(
            "gated_delta_rule.cu",
            "bad_gdr_ckpt_dtype",
            &[f, f, f, f, f, i, i, i, f],
            &[f, f],
            AttrSchema::new([
                ("scale", AttrType::Scalar(AttrScalar::F32)),
                ("l2norm_qk", AttrType::Scalar(AttrScalar::I32)),
            ])
            .unwrap(),
        );
        let bad_ckpt_dtype_inst =
            bad_ckpt_dtype_op.instantiate(0, [("scale", 1.0f32.into()), ("l2norm_qk", 0i32.into())]).unwrap();
        let (_df2, f_ckpt) = gpu.empty(&[2], f);
        expect_invalid_arg(&gpu, &bad_ckpt_dtype_inst, &[q, k, v, g, beta, cu, ins, outs, f_ckpt], &[o, good_state]);

        // Kernel rejects wrong attrs length.
        let bad_attrs_op = gpu.op(
            "gated_delta_rule.cu",
            "bad_gdr_attrs",
            &[f, f, f, f, f, i, i, i, i],
            &[f, f],
            AttrSchema::new([("scale", AttrType::Scalar(AttrScalar::F32))]).unwrap(),
        );
        let bad_attrs_inst = bad_attrs_op.instantiate(0, [("scale", 1.0f32.into())]).unwrap();
        expect_invalid_arg(&gpu, &bad_attrs_inst, &[q, k, v, g, beta, cu, ins, outs, ckpt], &[o, good_state]);
    }
}

// ---------- Mid-chunk checkpoint tests ----------

fn check_gdn_conv_checkpoints<T: Float>(gpu: &mut Gpu) {
    let op = conv_op::<T>(gpu);
    let (c, k, units) = (280usize, 4usize, 16usize);
    let unit_numel = (k - 1) * c;
    let lens = [1000usize, 5, 70];
    let cu = [0i32, 1000, 1005, 1075];
    let total_rows = 1075usize;
    let ckpts: [(usize, usize, usize); 8] =
        [(0, 1, 5), (0, 2, 6), (0, 3, 7), (0, 64, 8), (0, 512, 9), (0, 999, 10), (0, 1000, 11), (1, 1, 12)];
    let mut ckpt_slots = vec![-1i32; total_rows];
    for &(row, p, slot) in &ckpts {
        ckpt_slots[cu[row] as usize + p - 1] = slot as i32;
    }

    let x = values_in::<T>(total_rows * c, 200, -2.0, 2.0);
    let w = values_in::<T>(c * k, 201, -1.0, 1.0);
    let init_rows = [
        values_in::<T>(unit_numel, 202, -2.0, 2.0),
        values_in::<T>(unit_numel, 203, -2.0, 2.0),
        values_in::<T>(unit_numel, 204, -2.0, 2.0),
    ];

    let (dx, tx) = gpu.upload::<T>(&x, &[total_rows as i64, c as i64]);
    let (_dw, tw) = gpu.upload::<T>(&w, &[c as i64, k as i64]);
    let (_dcu, tcu) = gpu.upload_i32(&cu, &[4]);
    let (_dckpt, tckpt) = gpu.upload_i32(&ckpt_slots, &[total_rows as i64]);
    let (_dno_ckpt, tno_ckpt) = upload_no_ckpt(gpu, total_rows);
    let (dy_tmp, _) = gpu.empty(&[lens[0] as i64, c as i64], T::DTYPE);
    let elem = std::mem::size_of::<T>();

    // Rotate fresh (in=-1), in-place (in==out), and forked (in!=out) across rows so row 0 and row 1 cover all 3 modes.
    let variants: [(&str, [i32; 3], [i32; 3], i32); 3] = [
        ("fresh_inplace_fork", [-1, 1, 2], [0, 1, 3], 1),
        ("inplace_fork_fresh", [0, 1, -1], [0, 2, 3], 0),
        ("fork_fresh_inplace", [0, -1, 3], [1, 2, 3], 1),
    ];

    for (tag, in_slots, out_slots, silu) in variants {
        let mut init_entries: Vec<(usize, &[f32])> = Vec::new();
        for b in 0..3 {
            if in_slots[b] >= 0 {
                init_entries.push((in_slots[b] as usize, &init_rows[b]));
            }
        }
        let (_din, tin) = gpu.upload_i32(&in_slots, &[3]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[3]);
        let (dy_batch, ty_batch) = gpu.empty(&[total_rows as i64, c as i64], T::DTYPE);
        let (ds_batch, ts_batch, init_host, stride0) =
            make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &init_entries);

        gpu.run(&op, [("silu", silu.into())], &[tx, tw, tcu, tin, tout, tckpt], &[ty_batch, ts_batch]);
        let got_y_batch = gpu.download::<T>(&dy_batch, total_rows * c);
        let got_state_batch = gpu.download::<T>(&ds_batch, init_host.len());

        let mut written: Vec<usize> = out_slots.iter().map(|&s| s as usize).collect();
        written.extend(ckpts.iter().map(|&(_, _, s)| s));
        assert_untouched_slots(
            &format!("gdn_conv ckpt {tag} untouched"),
            &got_state_batch,
            &init_host,
            &written,
            units,
            unit_numel,
            stride0,
        );

        // Uninterrupted batch with all -1 ckpt_slots must match outputs and final states bitwise.
        let (dy_ref, ty_ref) = gpu.empty(&[total_rows as i64, c as i64], T::DTYPE);
        let (ds_ref, ts_ref, _, _) = make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &init_entries);
        gpu.run(&op, [("silu", silu.into())], &[tx, tw, tcu, tin, tout, tno_ckpt], &[ty_ref, ts_ref]);
        assert_slice_bits_eq(
            &format!("gdn_conv ckpt {tag} vs no-ckpt y"),
            &got_y_batch,
            &gpu.download::<T>(&dy_ref, total_rows * c),
        );
        let ref_state = gpu.download::<T>(&ds_ref, init_host.len());
        for (b, &out_slot) in out_slots.iter().enumerate() {
            assert_slice_bits_eq(
                &format!("gdn_conv ckpt {tag} row={b} vs no-ckpt out"),
                unit_slice(&got_state_batch, out_slot as usize, stride0, unit_numel),
                unit_slice(&ref_state, out_slot as usize, stride0, unit_numel),
            );
        }

        for &(row, p, ckpt_slot) in &ckpts {
            let row_start = cu[row] as usize;
            let row_len = lens[row];

            // Separate launch processing only the first p tokens of `row` from the same initial state.
            let tx_pre =
                TensorDesc::on_device(&dx, (row_start * c * elem) as u64, &[p as i64, c as i64], T::DTYPE).unwrap();
            let ty_pre = TensorDesc::on_device(&dy_tmp, 0, &[p as i64, c as i64], T::DTYPE).unwrap();
            let (_dcu_p, tcu_p) = gpu.upload_i32(&[0, p as i32], &[2]);
            let pre_in = if in_slots[row] >= 0 { 0i32 } else { -1i32 };
            let (_din_p, tin_p) = gpu.upload_i32(&[pre_in], &[1]);
            let (_dout_p, tout_p) = gpu.upload_i32(&[1], &[1]);
            let (_dckpt_p, tckpt_p) = upload_no_ckpt(gpu, p);
            let pre_init: Vec<(usize, &[f32])> = if pre_in >= 0 { vec![(0, &init_rows[row])] } else { vec![] };
            let (ds_p, ts_p, pre_host, pre_stride0) =
                make_padded_cache::<T>(gpu, 2, &[(k - 1) as i64, c as i64], &pre_init);
            gpu.run(&op, [("silu", silu.into())], &[tx_pre, tw, tcu_p, tin_p, tout_p, tckpt_p], &[ty_pre, ts_p]);
            let pre_state = gpu.download::<T>(&ds_p, pre_host.len());

            let got_ckpt = unit_slice(&got_state_batch, ckpt_slot, stride0, unit_numel);
            let want_ckpt = unit_slice(&pre_state, 1, pre_stride0, unit_numel);
            assert_slice_bits_eq(&format!("gdn_conv ckpt {tag} row={row} p={p}"), got_ckpt, want_ckpt);
            if p == row_len {
                let got_final = unit_slice(&got_state_batch, out_slots[row] as usize, stride0, unit_numel);
                assert_slice_bits_eq(&format!("gdn_conv ckpt {tag} row={row} last==out"), got_ckpt, got_final);
            }

            // Resume from the GPU checkpoint unit over tokens [p, row_len).
            if p < row_len {
                let rem = row_len - p;
                let tx_res =
                    TensorDesc::on_device(&dx, ((row_start + p) * c * elem) as u64, &[rem as i64, c as i64], T::DTYPE)
                        .unwrap();
                let ty_res = TensorDesc::on_device(&dy_tmp, 0, &[rem as i64, c as i64], T::DTYPE).unwrap();
                let (_dcu_r, tcu_r) = gpu.upload_i32(&[0, rem as i32], &[2]);
                let (_din_r, tin_r) = gpu.upload_i32(&[ckpt_slot as i32], &[1]);
                let (_dout_r, tout_r) = gpu.upload_i32(&[4], &[1]);
                let (_dckpt_r, tckpt_r) = upload_no_ckpt(gpu, rem);
                gpu.run(
                    &op,
                    [("silu", silu.into())],
                    &[tx_res, tw, tcu_r, tin_r, tout_r, tckpt_r],
                    &[ty_res, ts_batch],
                );

                let got_res_y = gpu.download::<T>(&dy_tmp, rem * c);
                let want_res_y = &got_y_batch[(row_start + p) * c..(row_start + row_len) * c];
                assert_slice_bits_eq(&format!("gdn_conv resume y {tag} row={row} p={p}"), &got_res_y, want_res_y);

                let got_res_state = gpu.download::<T>(&ds_batch, init_host.len());
                assert_slice_bits_eq(
                    &format!("gdn_conv resume state {tag} row={row} p={p}"),
                    unit_slice(&got_res_state, 4, stride0, unit_numel),
                    unit_slice(&got_state_batch, out_slots[row] as usize, stride0, unit_numel),
                );
            }
        }
    }
}

fn check_gdr_checkpoints<T: Float>(gpu: &mut Gpu) {
    let op = gdr_op::<T>(gpu);
    let (hk, hv, dk, dv, units) = (2usize, 4usize, 16usize, 40usize, 16usize);
    let unit_numel = hv * dk * dv;
    let scale = 1.0 / (dk as f32).sqrt();
    let attrs = [("scale", AttrValue::from(scale)), ("l2norm_qk", 1i32.into())];
    let lens = [1000usize, 5, 70];
    let cu = [0i32, 1000, 1005, 1075];
    let total_rows = 1075usize;
    let ckpts: [(usize, usize, usize); 8] =
        [(0, 1, 5), (0, 2, 6), (0, 3, 7), (0, 64, 8), (0, 512, 9), (0, 999, 10), (0, 1000, 11), (1, 1, 12)];
    let mut ckpt_slots = vec![-1i32; total_rows];
    for &(row, p, slot) in &ckpts {
        ckpt_slots[cu[row] as usize + p - 1] = slot as i32;
    }

    let q = values_in::<T>(total_rows * hk * dk, 210, -1.5, 1.5);
    let k = values_in::<T>(total_rows * hk * dk, 211, -1.5, 1.5);
    let v = values_in::<T>(total_rows * hv * dv, 212, -1.5, 1.5);
    let g = values_in::<f32>(total_rows * hv, 213, -1.5, -0.05);
    let beta = values_in::<f32>(total_rows * hv, 214, 0.05, 0.95);
    let init_rows = [
        values_in::<f32>(unit_numel, 215, -0.5, 0.5),
        values_in::<f32>(unit_numel, 216, -0.5, 0.5),
        values_in::<f32>(unit_numel, 217, -0.5, 0.5),
    ];

    let (dq, tq) = gpu.upload::<T>(&q, &[total_rows as i64, hk as i64, dk as i64]);
    let (dk_reg, tk) = gpu.upload::<T>(&k, &[total_rows as i64, hk as i64, dk as i64]);
    let (dv_reg, tv) = gpu.upload::<T>(&v, &[total_rows as i64, hv as i64, dv as i64]);
    let (dg, tg) = gpu.upload::<f32>(&g, &[total_rows as i64, hv as i64]);
    let (db, tb) = gpu.upload::<f32>(&beta, &[total_rows as i64, hv as i64]);
    let (_dcu, tcu) = gpu.upload_i32(&cu, &[4]);
    let (_dckpt, tckpt) = gpu.upload_i32(&ckpt_slots, &[total_rows as i64]);
    let (_dno_ckpt, tno_ckpt) = upload_no_ckpt(gpu, total_rows);
    let (do_tmp, _) = gpu.empty(&[lens[0] as i64, hv as i64, dv as i64], T::DTYPE);
    let elem = std::mem::size_of::<T>();
    let f32_elem = std::mem::size_of::<f32>();

    let variants: [(&str, [i32; 3], [i32; 3]); 3] = [
        ("fresh_inplace_fork", [-1, 1, 2], [0, 1, 3]),
        ("inplace_fork_fresh", [0, 1, -1], [0, 2, 3]),
        ("fork_fresh_inplace", [0, -1, 3], [1, 2, 3]),
    ];

    for (tag, in_slots, out_slots) in variants {
        let mut init_entries: Vec<(usize, &[f32])> = Vec::new();
        for b in 0..3 {
            if in_slots[b] >= 0 {
                init_entries.push((in_slots[b] as usize, &init_rows[b]));
            }
        }
        let (_din, tin) = gpu.upload_i32(&in_slots, &[3]);
        let (_dout, tout) = gpu.upload_i32(&out_slots, &[3]);
        let (do_batch, to_batch) = gpu.empty(&[total_rows as i64, hv as i64, dv as i64], T::DTYPE);
        let (ds_batch, ts_batch, init_host, stride0) =
            make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &init_entries);

        gpu.run(&op, attrs.clone(), &[tq, tk, tv, tg, tb, tcu, tin, tout, tckpt], &[to_batch, ts_batch]);
        let got_o_batch = gpu.download::<T>(&do_batch, total_rows * hv * dv);
        let got_state_batch = gpu.download::<f32>(&ds_batch, init_host.len());

        let mut written: Vec<usize> = out_slots.iter().map(|&s| s as usize).collect();
        written.extend(ckpts.iter().map(|&(_, _, s)| s));
        assert_untouched_slots(
            &format!("gdr ckpt {tag} untouched"),
            &got_state_batch,
            &init_host,
            &written,
            units,
            unit_numel,
            stride0,
        );

        let (do_ref, to_ref) = gpu.empty(&[total_rows as i64, hv as i64, dv as i64], T::DTYPE);
        let (ds_ref, ts_ref, _, _) =
            make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &init_entries);
        gpu.run(&op, attrs.clone(), &[tq, tk, tv, tg, tb, tcu, tin, tout, tno_ckpt], &[to_ref, ts_ref]);
        assert_slice_bits_eq(
            &format!("gdr ckpt {tag} vs no-ckpt o"),
            &got_o_batch,
            &gpu.download::<T>(&do_ref, total_rows * hv * dv),
        );
        let ref_state = gpu.download::<f32>(&ds_ref, init_host.len());
        for (b, &out_slot) in out_slots.iter().enumerate() {
            assert_slice_bits_eq(
                &format!("gdr ckpt {tag} row={b} vs no-ckpt out"),
                unit_slice(&got_state_batch, out_slot as usize, stride0, unit_numel),
                unit_slice(&ref_state, out_slot as usize, stride0, unit_numel),
            );
        }

        for &(row, p, ckpt_slot) in &ckpts {
            let row_start = cu[row] as usize;
            let row_len = lens[row];

            let tq_pre = TensorDesc::on_device(
                &dq,
                (row_start * hk * dk * elem) as u64,
                &[p as i64, hk as i64, dk as i64],
                T::DTYPE,
            )
            .unwrap();
            let tk_pre = TensorDesc::on_device(
                &dk_reg,
                (row_start * hk * dk * elem) as u64,
                &[p as i64, hk as i64, dk as i64],
                T::DTYPE,
            )
            .unwrap();
            let tv_pre = TensorDesc::on_device(
                &dv_reg,
                (row_start * hv * dv * elem) as u64,
                &[p as i64, hv as i64, dv as i64],
                T::DTYPE,
            )
            .unwrap();
            let tg_pre =
                TensorDesc::on_device(&dg, (row_start * hv * f32_elem) as u64, &[p as i64, hv as i64], DType::F32)
                    .unwrap();
            let tb_pre =
                TensorDesc::on_device(&db, (row_start * hv * f32_elem) as u64, &[p as i64, hv as i64], DType::F32)
                    .unwrap();
            let to_pre = TensorDesc::on_device(&do_tmp, 0, &[p as i64, hv as i64, dv as i64], T::DTYPE).unwrap();
            let (_dcu_p, tcu_p) = gpu.upload_i32(&[0, p as i32], &[2]);
            let pre_in = if in_slots[row] >= 0 { 0i32 } else { -1i32 };
            let (_din_p, tin_p) = gpu.upload_i32(&[pre_in], &[1]);
            let (_dout_p, tout_p) = gpu.upload_i32(&[1], &[1]);
            let (_dckpt_p, tckpt_p) = upload_no_ckpt(gpu, p);
            let pre_init: Vec<(usize, &[f32])> = if pre_in >= 0 { vec![(0, &init_rows[row])] } else { vec![] };
            let (ds_p, ts_p, pre_host, pre_stride0) =
                make_padded_cache::<f32>(gpu, 2, &[hv as i64, dk as i64, dv as i64], &pre_init);
            gpu.run(
                &op,
                attrs.clone(),
                &[tq_pre, tk_pre, tv_pre, tg_pre, tb_pre, tcu_p, tin_p, tout_p, tckpt_p],
                &[to_pre, ts_p],
            );
            let pre_state = gpu.download::<f32>(&ds_p, pre_host.len());

            let got_ckpt = unit_slice(&got_state_batch, ckpt_slot, stride0, unit_numel);
            let want_ckpt = unit_slice(&pre_state, 1, pre_stride0, unit_numel);
            assert_slice_bits_eq(&format!("gdr ckpt {tag} row={row} p={p}"), got_ckpt, want_ckpt);
            if p == row_len {
                let got_final = unit_slice(&got_state_batch, out_slots[row] as usize, stride0, unit_numel);
                assert_slice_bits_eq(&format!("gdr ckpt {tag} row={row} last==out"), got_ckpt, got_final);
            }

            if p < row_len {
                let rem = row_len - p;
                let off = row_start + p;
                let tq_res = TensorDesc::on_device(
                    &dq,
                    (off * hk * dk * elem) as u64,
                    &[rem as i64, hk as i64, dk as i64],
                    T::DTYPE,
                )
                .unwrap();
                let tk_res = TensorDesc::on_device(
                    &dk_reg,
                    (off * hk * dk * elem) as u64,
                    &[rem as i64, hk as i64, dk as i64],
                    T::DTYPE,
                )
                .unwrap();
                let tv_res = TensorDesc::on_device(
                    &dv_reg,
                    (off * hv * dv * elem) as u64,
                    &[rem as i64, hv as i64, dv as i64],
                    T::DTYPE,
                )
                .unwrap();
                let tg_res =
                    TensorDesc::on_device(&dg, (off * hv * f32_elem) as u64, &[rem as i64, hv as i64], DType::F32)
                        .unwrap();
                let tb_res =
                    TensorDesc::on_device(&db, (off * hv * f32_elem) as u64, &[rem as i64, hv as i64], DType::F32)
                        .unwrap();
                let to_res = TensorDesc::on_device(&do_tmp, 0, &[rem as i64, hv as i64, dv as i64], T::DTYPE).unwrap();
                let (_dcu_r, tcu_r) = gpu.upload_i32(&[0, rem as i32], &[2]);
                let (_din_r, tin_r) = gpu.upload_i32(&[ckpt_slot as i32], &[1]);
                let (_dout_r, tout_r) = gpu.upload_i32(&[4], &[1]);
                let (_dckpt_r, tckpt_r) = upload_no_ckpt(gpu, rem);
                gpu.run(
                    &op,
                    attrs.clone(),
                    &[tq_res, tk_res, tv_res, tg_res, tb_res, tcu_r, tin_r, tout_r, tckpt_r],
                    &[to_res, ts_batch],
                );

                let got_res_o = gpu.download::<T>(&do_tmp, rem * hv * dv);
                let want_res_o = &got_o_batch[off * hv * dv..(row_start + row_len) * hv * dv];
                assert_slice_bits_eq(&format!("gdr resume o {tag} row={row} p={p}"), &got_res_o, want_res_o);

                let got_res_state = gpu.download::<f32>(&ds_batch, init_host.len());
                assert_slice_bits_eq(
                    &format!("gdr resume state {tag} row={row} p={p}"),
                    unit_slice(&got_res_state, 4, stride0, unit_numel),
                    unit_slice(&got_state_batch, out_slots[row] as usize, stride0, unit_numel),
                );
            }
        }
    }
}

fn check_gdn_conv_invalid_ckpt_slots<T: Float>(gpu: &mut Gpu) {
    let op = conv_op::<T>(gpu);
    let (c, k, units, rows) = (40usize, 4usize, 6usize, 9usize);
    let unit_numel = (k - 1) * c;
    let cu = [0i32, 6, 9];
    let in_slots = [-1i32, 1];
    let out_slots = [0i32, 1];
    let bad_ckpt = [-2i32, i32::MIN, 3, units as i32, (units + 1) as i32, i32::MAX, -1, -100, units as i32 + 50];
    let good_ckpt = [-1i32, -1, 3, -1, -1, -1, -1, -1, -1];

    let x = values_in::<T>(rows * c, 250, -2.0, 2.0);
    let w = values_in::<T>(c * k, 251, -1.0, 1.0);
    let slot1 = values_in::<T>(unit_numel, 252, -2.0, 2.0);

    let (_dx, tx) = gpu.upload::<T>(&x, &[rows as i64, c as i64]);
    let (_dw, tw) = gpu.upload::<T>(&w, &[c as i64, k as i64]);
    let (_dcu, tcu) = gpu.upload_i32(&cu, &[3]);
    let (_din, tin) = gpu.upload_i32(&in_slots, &[2]);
    let (_dout, tout) = gpu.upload_i32(&out_slots, &[2]);
    let (_dbad, tbad) = gpu.upload_i32(&bad_ckpt, &[rows as i64]);
    let (_dgood, tgood) = gpu.upload_i32(&good_ckpt, &[rows as i64]);

    let (dy_bad, ty_bad) = gpu.empty(&[rows as i64, c as i64], T::DTYPE);
    let (dy_good, ty_good) = gpu.empty(&[rows as i64, c as i64], T::DTYPE);
    let (ds_bad, ts_bad, init_host, stride0) =
        make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[(1, &slot1)]);
    let (ds_good, ts_good, _, _) = make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[(1, &slot1)]);

    gpu.run(&op, [("silu", 1i32.into())], &[tx, tw, tcu, tin, tout, tbad], &[ty_bad, ts_bad]);
    gpu.run(&op, [("silu", 1i32.into())], &[tx, tw, tcu, tin, tout, tgood], &[ty_good, ts_good]);

    assert_slice_bits_eq(
        "gdn_conv invalid ckpt y",
        &gpu.download::<T>(&dy_bad, rows * c),
        &gpu.download::<T>(&dy_good, rows * c),
    );
    let got_bad = gpu.download::<T>(&ds_bad, init_host.len());
    let got_good = gpu.download::<T>(&ds_good, init_host.len());
    assert_slice_bits_eq("gdn_conv invalid ckpt state", &got_bad, &got_good);
    assert_untouched_slots(
        "gdn_conv invalid ckpt untouched",
        &got_bad,
        &init_host,
        &[0, 1, 3],
        units,
        unit_numel,
        stride0,
    );
}

fn check_gdr_invalid_ckpt_slots<T: Float>(gpu: &mut Gpu) {
    let op = gdr_op::<T>(gpu);
    let (hk, hv, dk, dv, units, rows) = (2usize, 4usize, 16usize, 40usize, 6usize, 9usize);
    let unit_numel = hv * dk * dv;
    let scale = 1.0 / (dk as f32).sqrt();
    let attrs = [("scale", AttrValue::from(scale)), ("l2norm_qk", 1i32.into())];
    let cu = [0i32, 6, 9];
    let in_slots = [-1i32, 1];
    let out_slots = [0i32, 1];
    let bad_ckpt = [-2i32, i32::MIN, 3, units as i32, (units + 1) as i32, i32::MAX, -1, -100, units as i32 + 50];
    let good_ckpt = [-1i32, -1, 3, -1, -1, -1, -1, -1, -1];

    let q = values_in::<T>(rows * hk * dk, 260, -1.5, 1.5);
    let k = values_in::<T>(rows * hk * dk, 261, -1.5, 1.5);
    let v = values_in::<T>(rows * hv * dv, 262, -1.5, 1.5);
    let g = values_in::<f32>(rows * hv, 263, -1.5, -0.05);
    let beta = values_in::<f32>(rows * hv, 264, 0.05, 0.95);
    let slot1 = values_in::<f32>(unit_numel, 265, -0.5, 0.5);

    let (_dq, tq) = gpu.upload::<T>(&q, &[rows as i64, hk as i64, dk as i64]);
    let (_dk, tk) = gpu.upload::<T>(&k, &[rows as i64, hk as i64, dk as i64]);
    let (_dv, tv) = gpu.upload::<T>(&v, &[rows as i64, hv as i64, dv as i64]);
    let (_dg, tg) = gpu.upload::<f32>(&g, &[rows as i64, hv as i64]);
    let (_db, tb) = gpu.upload::<f32>(&beta, &[rows as i64, hv as i64]);
    let (_dcu, tcu) = gpu.upload_i32(&cu, &[3]);
    let (_din, tin) = gpu.upload_i32(&in_slots, &[2]);
    let (_dout, tout) = gpu.upload_i32(&out_slots, &[2]);
    let (_dbad, tbad) = gpu.upload_i32(&bad_ckpt, &[rows as i64]);
    let (_dgood, tgood) = gpu.upload_i32(&good_ckpt, &[rows as i64]);

    let (do_bad, to_bad) = gpu.empty(&[rows as i64, hv as i64, dv as i64], T::DTYPE);
    let (do_good, to_good) = gpu.empty(&[rows as i64, hv as i64, dv as i64], T::DTYPE);
    let (ds_bad, ts_bad, init_host, stride0) =
        make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[(1, &slot1)]);
    let (ds_good, ts_good, _, _) =
        make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[(1, &slot1)]);

    gpu.run(&op, attrs.clone(), &[tq, tk, tv, tg, tb, tcu, tin, tout, tbad], &[to_bad, ts_bad]);
    gpu.run(&op, attrs, &[tq, tk, tv, tg, tb, tcu, tin, tout, tgood], &[to_good, ts_good]);

    assert_slice_bits_eq(
        "gdr invalid ckpt o",
        &gpu.download::<T>(&do_bad, rows * hv * dv),
        &gpu.download::<T>(&do_good, rows * hv * dv),
    );
    let got_bad = gpu.download::<f32>(&ds_bad, init_host.len());
    let got_good = gpu.download::<f32>(&ds_good, init_host.len());
    assert_slice_bits_eq("gdr invalid ckpt state", &got_bad, &got_good);
    assert_untouched_slots("gdr invalid ckpt untouched", &got_bad, &init_host, &[0, 1, 3], units, unit_numel, stride0);
}

fn check_gdn_conv_cuda_graph<T: Float>(gpu: &mut Gpu) {
    let op = conv_op::<T>(gpu);
    let inst = op.instantiate(0, [("silu", 1i32.into())]).unwrap();
    let (c, k, units) = (64usize, 4usize, 12usize);
    let unit_numel = (k - 1) * c;
    let cu = [0i32, 12, 17, 25];
    let total_rows = 25usize;
    let in_slots = [-1i32, 1, 2];
    let out_slots = [0i32, 1, 3];

    let x = values_in::<T>(total_rows * c, 300, -2.0, 2.0);
    let w = values_in::<T>(c * k, 301, -1.0, 1.0);
    let slot1 = values_in::<T>(unit_numel, 302, -2.0, 2.0);
    let slot2 = values_in::<T>(unit_numel, 303, -2.0, 2.0);

    let (_dx, tx) = gpu.upload::<T>(&x, &[total_rows as i64, c as i64]);
    let (_dw, tw) = gpu.upload::<T>(&w, &[c as i64, k as i64]);
    let (_dcu, tcu) = gpu.upload_i32(&cu, &[4]);
    let (_din, tin) = gpu.upload_i32(&in_slots, &[3]);
    let (_dout, tout) = gpu.upload_i32(&out_slots, &[3]);
    let (dckpt, tckpt) = upload_no_ckpt(gpu, total_rows);

    let (dy_graph, ty_graph) = gpu.empty(&[total_rows as i64, c as i64], T::DTYPE);
    let (dy_eager, ty_eager) = gpu.empty(&[total_rows as i64, c as i64], T::DTYPE);
    let (ds_graph, ts_graph, init_state, stride0) =
        make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[(1, &slot1), (2, &slot2)]);
    let (ds_eager, ts_eager, _, _) =
        make_padded_cache::<T>(gpu, units, &[(k - 1) as i64, c as i64], &[(1, &slot1), (2, &slot2)]);

    let inputs = [tx, tw, tcu, tin, tout, tckpt];
    op.check(&inputs, &[ty_graph, ts_graph]).unwrap();

    gpu.stream.begin_capture().unwrap();
    {
        let mut outs = [ty_graph, ts_graph];
        unsafe { inst.launch(&inputs, &mut outs, None, &gpu.stream).unwrap() };
    }
    let graph = gpu.stream.end_capture().unwrap();

    let ckpt_none = vec![-1i32; total_rows];
    let mut ckpt_several = vec![-1i32; total_rows];
    for &(idx, slot) in &[(0usize, 4i32), (1, 5), (2, 6), (7, 7), (11, 8), (12, 9)] {
        ckpt_several[idx] = slot;
    }
    let mut ckpt_different = vec![-1i32; total_rows];
    for &(idx, slot) in &[(1usize, 11i32), (5, 10), (10, 4), (14, 5), (20, 6)] {
        ckpt_different[idx] = slot;
    }

    let y_sentinel = vec![SENTINEL; total_rows * c];
    let phases: [(&str, Vec<i32>, Vec<usize>); 3] = [
        ("none", ckpt_none, vec![0, 1, 3]),
        ("several", ckpt_several, vec![0, 1, 3, 4, 5, 6, 7, 8, 9]),
        ("different_units", ckpt_different, vec![0, 1, 3, 4, 5, 6, 10, 11]),
    ];

    for (tag, ckpt, written) in phases {
        gpu.stream.synchronize().unwrap();
        overwrite_i32(gpu, &dckpt, &ckpt);
        overwrite_floats::<T>(gpu, &dy_graph, &y_sentinel);
        overwrite_floats::<T>(gpu, &dy_eager, &y_sentinel);
        overwrite_floats::<T>(gpu, &ds_graph, &init_state);
        overwrite_floats::<T>(gpu, &ds_eager, &init_state);

        unsafe { graph.launch(&gpu.stream).unwrap() };
        gpu.stream.synchronize().unwrap();
        let got_y_graph = gpu.download::<T>(&dy_graph, total_rows * c);
        let got_s_graph = gpu.download::<T>(&ds_graph, init_state.len());

        {
            let mut outs = [ty_eager, ts_eager];
            unsafe { inst.launch(&inputs, &mut outs, None, &gpu.stream).unwrap() };
        }
        gpu.stream.synchronize().unwrap();
        let got_y_eager = gpu.download::<T>(&dy_eager, total_rows * c);
        let got_s_eager = gpu.download::<T>(&ds_eager, init_state.len());

        assert_slice_bits_eq(&format!("gdn_conv graph {tag} y"), &got_y_graph, &got_y_eager);
        assert_slice_bits_eq(&format!("gdn_conv graph {tag} state"), &got_s_graph, &got_s_eager);
        assert_untouched_slots(
            &format!("gdn_conv graph {tag} untouched"),
            &got_s_graph,
            &init_state,
            &written,
            units,
            unit_numel,
            stride0,
        );
        for &slot in &ckpt {
            if slot >= 0 {
                let u = unit_slice(&got_s_graph, slot as usize, stride0, unit_numel);
                assert!(
                    u.iter().any(|v| v.to_f32().to_bits() != SENTINEL.to_bits()),
                    "gdn_conv graph {tag}: checkpoint unit {slot} still sentinel"
                );
            }
        }
    }

    gpu.stream.synchronize().unwrap();
    drop(graph);
    drop(inst);
}

fn check_gdr_cuda_graph<T: Float>(gpu: &mut Gpu) {
    let op = gdr_op::<T>(gpu);
    let (hk, hv, dk, dv, units) = (2usize, 4usize, 16usize, 40usize, 12usize);
    let unit_numel = hv * dk * dv;
    let scale = 1.0 / (dk as f32).sqrt();
    let inst = op.instantiate(0, [("scale", AttrValue::from(scale)), ("l2norm_qk", 1i32.into())]).unwrap();
    let cu = [0i32, 12, 17, 25];
    let total_rows = 25usize;
    let in_slots = [-1i32, 1, 2];
    let out_slots = [0i32, 1, 3];

    let q = values_in::<T>(total_rows * hk * dk, 310, -1.5, 1.5);
    let k = values_in::<T>(total_rows * hk * dk, 311, -1.5, 1.5);
    let v = values_in::<T>(total_rows * hv * dv, 312, -1.5, 1.5);
    let g = values_in::<f32>(total_rows * hv, 313, -1.5, -0.05);
    let beta = values_in::<f32>(total_rows * hv, 314, 0.05, 0.95);
    let slot1 = values_in::<f32>(unit_numel, 315, -0.5, 0.5);
    let slot2 = values_in::<f32>(unit_numel, 316, -0.5, 0.5);

    let (_dq, tq) = gpu.upload::<T>(&q, &[total_rows as i64, hk as i64, dk as i64]);
    let (_dk, tk) = gpu.upload::<T>(&k, &[total_rows as i64, hk as i64, dk as i64]);
    let (_dv, tv) = gpu.upload::<T>(&v, &[total_rows as i64, hv as i64, dv as i64]);
    let (_dg, tg) = gpu.upload::<f32>(&g, &[total_rows as i64, hv as i64]);
    let (_db, tb) = gpu.upload::<f32>(&beta, &[total_rows as i64, hv as i64]);
    let (_dcu, tcu) = gpu.upload_i32(&cu, &[4]);
    let (_din, tin) = gpu.upload_i32(&in_slots, &[3]);
    let (_dout, tout) = gpu.upload_i32(&out_slots, &[3]);
    let (dckpt, tckpt) = upload_no_ckpt(gpu, total_rows);

    let (do_graph, to_graph) = gpu.empty(&[total_rows as i64, hv as i64, dv as i64], T::DTYPE);
    let (do_eager, to_eager) = gpu.empty(&[total_rows as i64, hv as i64, dv as i64], T::DTYPE);
    let (ds_graph, ts_graph, init_state, stride0) =
        make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[(1, &slot1), (2, &slot2)]);
    let (ds_eager, ts_eager, _, _) =
        make_padded_cache::<f32>(gpu, units, &[hv as i64, dk as i64, dv as i64], &[(1, &slot1), (2, &slot2)]);

    let inputs = [tq, tk, tv, tg, tb, tcu, tin, tout, tckpt];
    op.check(&inputs, &[to_graph, ts_graph]).unwrap();

    gpu.stream.begin_capture().unwrap();
    {
        let mut outs = [to_graph, ts_graph];
        unsafe { inst.launch(&inputs, &mut outs, None, &gpu.stream).unwrap() };
    }
    let graph = gpu.stream.end_capture().unwrap();

    let ckpt_none = vec![-1i32; total_rows];
    let mut ckpt_several = vec![-1i32; total_rows];
    for &(idx, slot) in &[(0usize, 4i32), (1, 5), (2, 6), (7, 7), (11, 8), (12, 9)] {
        ckpt_several[idx] = slot;
    }
    let mut ckpt_different = vec![-1i32; total_rows];
    for &(idx, slot) in &[(1usize, 11i32), (5, 10), (10, 4), (14, 5), (20, 6)] {
        ckpt_different[idx] = slot;
    }

    let o_sentinel = vec![SENTINEL; total_rows * hv * dv];
    let phases: [(&str, Vec<i32>, Vec<usize>); 3] = [
        ("none", ckpt_none, vec![0, 1, 3]),
        ("several", ckpt_several, vec![0, 1, 3, 4, 5, 6, 7, 8, 9]),
        ("different_units", ckpt_different, vec![0, 1, 3, 4, 5, 6, 10, 11]),
    ];

    for (tag, ckpt, written) in phases {
        gpu.stream.synchronize().unwrap();
        overwrite_i32(gpu, &dckpt, &ckpt);
        overwrite_floats::<T>(gpu, &do_graph, &o_sentinel);
        overwrite_floats::<T>(gpu, &do_eager, &o_sentinel);
        overwrite_floats::<f32>(gpu, &ds_graph, &init_state);
        overwrite_floats::<f32>(gpu, &ds_eager, &init_state);

        unsafe { graph.launch(&gpu.stream).unwrap() };
        gpu.stream.synchronize().unwrap();
        let got_o_graph = gpu.download::<T>(&do_graph, total_rows * hv * dv);
        let got_s_graph = gpu.download::<f32>(&ds_graph, init_state.len());

        {
            let mut outs = [to_eager, ts_eager];
            unsafe { inst.launch(&inputs, &mut outs, None, &gpu.stream).unwrap() };
        }
        gpu.stream.synchronize().unwrap();
        let got_o_eager = gpu.download::<T>(&do_eager, total_rows * hv * dv);
        let got_s_eager = gpu.download::<f32>(&ds_eager, init_state.len());

        assert_slice_bits_eq(&format!("gdr graph {tag} o"), &got_o_graph, &got_o_eager);
        assert_slice_bits_eq(&format!("gdr graph {tag} state"), &got_s_graph, &got_s_eager);
        assert_untouched_slots(
            &format!("gdr graph {tag} untouched"),
            &got_s_graph,
            &init_state,
            &written,
            units,
            unit_numel,
            stride0,
        );
        for &slot in &ckpt {
            if slot >= 0 {
                let u = unit_slice(&got_s_graph, slot as usize, stride0, unit_numel);
                assert!(
                    u.iter().any(|v| v.to_f32().to_bits() != SENTINEL.to_bits()),
                    "gdr graph {tag}: checkpoint unit {slot} still sentinel"
                );
            }
        }
    }

    gpu.stream.synchronize().unwrap();
    drop(graph);
    drop(inst);
}

#[test]
fn gdn_conv_mid_chunk_checkpoints() {
    let mut gpu = Gpu::new();
    check_gdn_conv_checkpoints::<f32>(&mut gpu);
    check_gdn_conv_checkpoints::<bf16>(&mut gpu);
}

#[test]
fn gated_delta_rule_mid_chunk_checkpoints() {
    let mut gpu = Gpu::new();
    check_gdr_checkpoints::<f32>(&mut gpu);
    check_gdr_checkpoints::<bf16>(&mut gpu);
}

#[test]
fn state_ops_skip_invalid_ckpt_slots() {
    let mut gpu = Gpu::new();
    check_gdn_conv_invalid_ckpt_slots::<f32>(&mut gpu);
    check_gdn_conv_invalid_ckpt_slots::<bf16>(&mut gpu);
    check_gdr_invalid_ckpt_slots::<f32>(&mut gpu);
    check_gdr_invalid_ckpt_slots::<bf16>(&mut gpu);
}

#[test]
fn state_ops_cuda_graph_ckpt_slots() {
    if !GRAPHS_RECORD_WORK {
        return;
    }
    let mut gpu = Gpu::new();
    check_gdn_conv_cuda_graph::<f32>(&mut gpu);
    check_gdn_conv_cuda_graph::<bf16>(&mut gpu);
    check_gdr_cuda_graph::<f32>(&mut gpu);
    check_gdr_cuda_graph::<bf16>(&mut gpu);
}
