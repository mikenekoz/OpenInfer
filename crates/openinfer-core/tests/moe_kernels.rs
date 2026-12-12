//! GPU tests and CPU references for the Qwen3.5-35B-A3B MoE kernels:
//!   - `examples/qwen3_5/kernel/moe_route.cu`
//!   - `examples/qwen3_5/kernel/moe_dispatch.cu`
//!   - `examples/qwen3_5/kernel/moe_combine.cu`
//!   - `examples/qwen3_5/kernel/shared_gate_mul.cu`
#![cfg(feature = "cuda")]
// launch helpers take every tensor of an op as an argument
#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use half::bf16;
use openinfer_api::dtype::DType;
use openinfer_api::memory::{DeviceRegion, HostRegion, MemTag};
use openinfer_api::ops::{AttrScalar, AttrSchema, AttrType, AttrValue, TensorDesc};
use openinfer_core::device::{backend, GRAPHS_RECORD_WORK};
use openinfer_core::ops::{OpDef, OpError};

mod common;

use common::gpu::{no_attrs, values, values_in, Gpu};

const BF16_SENTINEL: u16 = 0x7fc1; // quiet NaN sentinel to catch unwritten bf16 outputs
const I32_SENTINEL: i32 = -999_999;

#[derive(Clone, Copy)]
enum RoutingPattern {
    Random,     // distinct random experts per token in [0, E)
    Same8,      // every token picks the same 8 experts (0..8), leaving E - 8 empty
    EmptyEdges, // expert 0, middle block [100, 150), and expert E - 1 are all empty
}

// ---------- Op registrations ----------

fn route_op(gpu: &mut Gpu) -> Arc<OpDef> {
    gpu.op(
        "moe_route.cu",
        "moe_route",
        &[DType::BF16],
        &[DType::I32, DType::F32],
        AttrSchema::new([("top_k", AttrType::Scalar(AttrScalar::I32))]).unwrap(),
    )
}

fn dispatch_op(gpu: &mut Gpu) -> Arc<OpDef> {
    gpu.op(
        "moe_dispatch.cu",
        "moe_dispatch",
        &[DType::BF16, DType::I32],
        &[DType::BF16, DType::I32, DType::I32],
        AttrSchema::new([("num_experts", AttrType::Scalar(AttrScalar::I32))]).unwrap(),
    )
}

fn combine_op(gpu: &mut Gpu) -> Arc<OpDef> {
    gpu.op("moe_combine.cu", "moe_combine", &[DType::BF16, DType::I32, DType::F32], &[DType::BF16], AttrSchema::empty())
}

fn shared_gate_mul_op(gpu: &mut Gpu) -> Arc<OpDef> {
    gpu.op(
        "shared_gate_mul.cu",
        "shared_gate_mul",
        &[DType::BF16, DType::BF16, DType::BF16],
        &[DType::BF16],
        AttrSchema::empty(),
    )
}

// ---------- Host/device helpers ----------

fn bf16_as_bytes(v: &[bf16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn i32_as_bytes(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn upload_bf16(gpu: &Gpu, v: &[bf16], shape: &[i64]) -> (DeviceRegion, TensorDesc) {
    gpu.upload_bytes(bf16_as_bytes(v), shape, DType::BF16)
}

/// Copy host bytes into an existing DeviceRegion via a reusable pinned HostRegion.
fn write_region_with_staging(dst: &DeviceRegion, staging: &HostRegion, bytes: &[u8]) {
    assert!(bytes.len() as u64 <= dst.len());
    assert!(bytes.len() as u64 <= staging.len());
    if bytes.is_empty() {
        return;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.as_ptr(), bytes.len());
        backend::memcpy(dst.ptr(), staging.as_ptr() as u64, bytes.len() as u64).unwrap();
    }
}

/// Download `n` elements from `src` via a reusable pinned HostRegion.
fn read_region_with_staging<T: Copy>(src: &DeviceRegion, staging: &HostRegion, n: usize) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    let bytes = n * std::mem::size_of::<T>();
    assert!(bytes as u64 <= src.len());
    assert!(bytes as u64 <= staging.len());
    unsafe {
        backend::memcpy(staging.as_ptr() as u64, src.ptr(), bytes as u64).unwrap();
        std::slice::from_raw_parts(staging.as_ptr().cast::<T>(), n).to_vec()
    }
}

fn fill_region_u16(dst: &DeviceRegion, staging: &HostRegion, count: usize, val: u16) {
    if count == 0 {
        return;
    }
    let bytes = (count * std::mem::size_of::<u16>()) as u64;
    assert!(bytes <= dst.len() && bytes <= staging.len());
    unsafe {
        std::slice::from_raw_parts_mut(staging.as_ptr().cast::<u16>(), count).fill(val);
        backend::memcpy(dst.ptr(), staging.as_ptr() as u64, bytes).unwrap();
    }
}

fn fill_region_i32(dst: &DeviceRegion, staging: &HostRegion, count: usize, val: i32) {
    if count == 0 {
        return;
    }
    let bytes = (count * std::mem::size_of::<i32>()) as u64;
    assert!(bytes <= dst.len() && bytes <= staging.len());
    unsafe {
        std::slice::from_raw_parts_mut(staging.as_ptr().cast::<i32>(), count).fill(val);
        backend::memcpy(dst.ptr(), staging.as_ptr() as u64, bytes).unwrap();
    }
}

// ---------- Deterministic data generators ----------

fn lcg_next(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn bf16_values(n: usize, seed: u64) -> Vec<bf16> {
    values::<bf16>(n, seed).into_iter().map(bf16::from_f32).collect()
}

fn bf16_values_in(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<bf16> {
    values_in::<bf16>(n, seed, lo, hi).into_iter().map(bf16::from_f32).collect()
}

fn make_routing_ids(pattern: RoutingPattern, t: usize, k: usize, e: usize, seed: u64) -> Vec<i32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    let mut out = Vec::with_capacity(t * k);
    match pattern {
        RoutingPattern::Random => {
            for _ in 0..t {
                let mut picked = Vec::with_capacity(k);
                while picked.len() < k {
                    let cand = ((lcg_next(&mut s) >> 32) as usize % e) as i32;
                    if !picked.contains(&cand) {
                        picked.push(cand);
                    }
                }
                out.extend_from_slice(&picked);
            }
        }
        RoutingPattern::Same8 => {
            assert!(k <= e);
            for _ in 0..t {
                for slot in 0..k {
                    out.push(slot as i32);
                }
            }
        }
        RoutingPattern::EmptyEdges => {
            // Exclude expert 0 (first), experts [100, 150) (middle), and expert E - 1 (last).
            let allowed: Vec<i32> = (1..e - 1).filter(|&id| !(100..150).contains(&id)).map(|id| id as i32).collect();
            assert!(allowed.len() >= k);
            for _ in 0..t {
                let mut picked = Vec::with_capacity(k);
                while picked.len() < k {
                    let cand = allowed[(lcg_next(&mut s) >> 32) as usize % allowed.len()];
                    if !picked.contains(&cand) {
                        picked.push(cand);
                    }
                }
                out.extend_from_slice(&picked);
            }
        }
    }
    out
}

fn make_disjoint_ids(t: usize, k: usize, e: usize) -> Vec<i32> {
    // Uses only experts in [k, e), completely disjoint from Same8's [0, k).
    let span = e - k;
    let mut out = Vec::with_capacity(t * k);
    for tok in 0..t {
        for slot in 0..k {
            out.push((k + ((tok * k + slot) % span)) as i32);
        }
    }
    out
}

fn shuffled_indices(total: usize, take: usize, seed: u64) -> Vec<i32> {
    let mut pool: Vec<i32> = (0..total as i32).collect();
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(7);
    for i in (1..total).rev() {
        let j = (lcg_next(&mut s) >> 32) as usize % (i + 1);
        pool.swap(i, j);
    }
    pool.truncate(take);
    pool
}

fn normalized_weights(t: usize, k: usize, seed: u64) -> Vec<f32> {
    let raw = values_in::<f32>(t * k, seed, 0.05, 1.0);
    let mut out = vec![0.0f32; t * k];
    for tok in 0..t {
        let row = &raw[tok * k..(tok + 1) * k];
        let sum: f32 = row.iter().copied().sum();
        for slot in 0..k {
            out[tok * k + slot] = row[slot] / sum;
        }
    }
    out
}

// ---------- GPU launch helpers ----------

fn run_route(gpu: &Gpu, op: &Arc<OpDef>, logits: &[bf16], t: usize, e: usize, k: usize) -> (Vec<i32>, Vec<f32>) {
    let (_d_logits, t_logits) = upload_bf16(gpu, logits, &[t as i64, e as i64]);
    let n = t * k;
    let (d_ids, t_ids) = if n > 0 {
        gpu.upload_i32(&vec![I32_SENTINEL; n], &[t as i64, k as i64])
    } else {
        gpu.empty(&[0, k as i64], DType::I32)
    };
    let (d_weights, t_weights) = if n > 0 {
        gpu.upload::<f32>(&vec![f32::NAN; n], &[t as i64, k as i64])
    } else {
        gpu.empty(&[0, k as i64], DType::F32)
    };
    gpu.run(op, [("top_k", AttrValue::Int(k as i64))], &[t_logits], &[t_ids, t_weights]);
    let ids = if n == 0 { Vec::new() } else { gpu.download::<i32>(&d_ids, n) };
    let weights = if n == 0 { Vec::new() } else { gpu.download::<f32>(&d_weights, n) };
    (ids, weights)
}

fn run_dispatch_once(
    gpu: &Gpu,
    op: &Arc<OpDef>,
    x: &[bf16],
    ids: &[i32],
    t: usize,
    h: usize,
    k: usize,
    e: usize,
) -> (Vec<u16>, Vec<i32>, Vec<i32>) {
    let n = t * k;
    let (_d_x, t_x) = upload_bf16(gpu, x, &[t as i64, h as i64]);
    let (_d_ids, t_ids) = gpu.upload_i32(ids, &[t as i64, k as i64]);
    let (d_x_sorted, t_x_sorted) = if n > 0 {
        upload_bf16(gpu, &vec![bf16::from_bits(BF16_SENTINEL); n * h], &[n as i64, h as i64])
    } else {
        gpu.empty(&[0, h as i64], DType::BF16)
    };
    let (d_inv, t_inv) = if n > 0 {
        gpu.upload_i32(&vec![I32_SENTINEL; n], &[t as i64, k as i64])
    } else {
        gpu.empty(&[0, k as i64], DType::I32)
    };
    let (d_offsets, t_offsets) = gpu.upload_i32(&vec![I32_SENTINEL; e + 1], &[(e + 1) as i64]);

    let inputs = [t_x, t_ids];
    let mut outputs = [t_x_sorted, t_inv, t_offsets];
    op.check(&inputs, &outputs).unwrap();
    let inst = op.instantiate(0, [("num_experts", AttrValue::Int(e as i64))]).unwrap();
    let ws_bytes = inst.workspace_bytes(&inputs);
    let ws = gpu.dev.carve(ws_bytes.max(1), MemTag::Workspace).unwrap();
    unsafe { inst.launch(&inputs, &mut outputs, Some(&ws), &gpu.stream).unwrap() };
    gpu.stream.synchronize().unwrap();

    let x_sorted_bits = if n == 0 { Vec::new() } else { gpu.download::<u16>(&d_x_sorted, n * h) };
    let inv = if n == 0 { Vec::new() } else { gpu.download::<i32>(&d_inv, n) };
    let offsets = gpu.download::<i32>(&d_offsets, e + 1);
    (x_sorted_bits, inv, offsets)
}

fn run_combine(
    gpu: &Gpu,
    op: &Arc<OpDef>,
    y: &[bf16],
    inv: &[i32],
    weights: &[f32],
    r: usize,
    t: usize,
    k: usize,
    h: usize,
) -> Vec<bf16> {
    let (_d_y, t_y) = upload_bf16(gpu, y, &[r as i64, h as i64]);
    let (_d_inv, t_inv) = gpu.upload_i32(inv, &[t as i64, k as i64]);
    let (_d_w, t_w) = gpu.upload::<f32>(weights, &[t as i64, k as i64]);
    let (d_out, t_out) = if t > 0 {
        upload_bf16(gpu, &vec![bf16::from_bits(BF16_SENTINEL); t * h], &[t as i64, h as i64])
    } else {
        gpu.empty(&[0, h as i64], DType::BF16)
    };
    gpu.run(op, no_attrs(), &[t_y, t_inv, t_w], &[t_out]);
    if t == 0 {
        Vec::new()
    } else {
        gpu.download::<bf16>(&d_out, t * h)
    }
}

fn run_shared_gate_mul(
    gpu: &Gpu,
    op: &Arc<OpDef>,
    shared: &[bf16],
    h: &[bf16],
    w: &[bf16],
    t: usize,
    h_dim: usize,
) -> Vec<bf16> {
    let (_d_shared, t_shared) = upload_bf16(gpu, shared, &[t as i64, h_dim as i64]);
    let (_d_h, t_h) = upload_bf16(gpu, h, &[t as i64, h_dim as i64]);
    let (_d_w, t_w) = upload_bf16(gpu, w, &[1, h_dim as i64]);
    let (d_out, t_out) = if t > 0 {
        upload_bf16(gpu, &vec![bf16::from_bits(BF16_SENTINEL); t * h_dim], &[t as i64, h_dim as i64])
    } else {
        gpu.empty(&[0, h_dim as i64], DType::BF16)
    };
    gpu.run(op, no_attrs(), &[t_shared, t_h, t_w], &[t_out]);
    if t == 0 {
        Vec::new()
    } else {
        gpu.download::<bf16>(&d_out, t * h_dim)
    }
}

// ---------- CPU references ----------

/// CPU reference for `moe_route` using the same f32 softmax + top-K selection math.
/// Also returns the relative gap between the K-th and (K+1)-th probabilities.
fn route_row_ref(logits: &[bf16], k: usize) -> (Vec<i32>, Vec<f32>, f32) {
    let e = logits.len();
    let xs: Vec<f32> = logits
        .iter()
        .map(|&v| {
            let f = v.to_f32();
            if f.is_nan() {
                f32::NEG_INFINITY
            } else {
                f
            }
        })
        .collect();

    let mut m = f32::NEG_INFINITY;
    for &x in &xs {
        if x > m {
            m = x;
        }
    }
    if m == f32::NEG_INFINITY {
        return ((0..k as i32).collect(), vec![1.0f32 / (k as f32); k], f32::INFINITY);
    }

    let exps: Vec<f32> = xs.iter().map(|&x| if x == m { 1.0f32 } else { (x - m).exp() }).collect();
    let denom: f32 = exps.iter().copied().sum();
    let probs: Vec<f32> = exps.iter().map(|&v| v / denom).collect();

    let mut order: Vec<(f32, usize)> = probs.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let boundary_rel_gap = if k < e {
        let pk = order[k - 1].0;
        let pk1 = order[k].0;
        let scale = pk.abs().max(pk1.abs());
        if scale == 0.0 {
            0.0
        } else {
            (pk - pk1).abs() / scale
        }
    } else {
        f32::INFINITY
    };

    let mut sel_sum = 0.0f32;
    let mut ids = Vec::with_capacity(k);
    for &(p, idx) in &order[..k] {
        ids.push(idx as i32);
        sel_sum += p;
    }
    let weights: Vec<f32> = order[..k].iter().map(|&(p, _)| p / sel_sum).collect();
    (ids, weights, boundary_rel_gap)
}

/// CPU stable counting sort reference for `moe_dispatch`.
fn dispatch_ref(ids: &[i32], num_experts: usize) -> (Vec<i32>, Vec<i32>) {
    let clamped: Vec<usize> = ids.iter().map(|&id| id.clamp(0, (num_experts - 1) as i32) as usize).collect();
    let mut counts = vec![0i32; num_experts];
    for &e in &clamped {
        counts[e] += 1;
    }
    let mut offsets = vec![0i32; num_experts + 1];
    for e in 0..num_experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut cursor = offsets[..num_experts].to_vec();
    let mut inv = vec![0i32; ids.len()];
    for (s, &e) in clamped.iter().enumerate() {
        inv[s] = cursor[e];
        cursor[e] += 1;
    }
    (inv, offsets)
}

/// Bitwise-exact CPU reference for `moe_combine` using f32::mul_add in k = 0..K-1 order.
fn combine_ref(y: &[bf16], inv: &[i32], weights: &[f32], t_len: usize, k_len: usize, h_len: usize) -> Vec<bf16> {
    let mut out = vec![bf16::ZERO; t_len * h_len];
    for t in 0..t_len {
        for h in 0..h_len {
            let mut acc = 0.0f32;
            for k in 0..k_len {
                let row = inv[t * k_len + k] as usize;
                let w = weights[t * k_len + k];
                acc = w.mul_add(y[row * h_len + h].to_f32(), acc);
            }
            out[t * h_len + h] = bf16::from_f32(acc);
        }
    }
    out
}

/// Higher-precision f64 CPU reference for `shared_gate_mul`.
fn shared_gate_mul_ref(shared: &[bf16], h: &[bf16], w: &[bf16], t_len: usize, h_len: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; t_len * h_len];
    for t in 0..t_len {
        let mut dot = 0.0f64;
        for col in 0..h_len {
            dot += (h[t * h_len + col].to_f32() as f64) * (w[col].to_f32() as f64);
        }
        let g = 1.0f64 / (1.0f64 + (-dot).exp());
        for col in 0..h_len {
            out[t * h_len + col] = g * (shared[t * h_len + col].to_f32() as f64);
        }
    }
    out
}

fn assert_dispatch_matches(
    label: &str,
    x: &[bf16],
    ids: &[i32],
    x_sorted_bits: &[u16],
    inv: &[i32],
    offsets: &[i32],
    t: usize,
    h: usize,
    k: usize,
    e: usize,
) {
    let n = t * k;
    let (want_inv, want_offsets) = dispatch_ref(ids, e);

    assert_eq!(offsets.len(), e + 1, "{label}: offsets length");
    assert_eq!(offsets[0], 0, "{label}: offsets[0] must be 0");
    assert_eq!(offsets[e], n as i32, "{label}: offsets[E] must be T*K");
    assert!(offsets.windows(2).all(|w| w[0] <= w[1]), "{label}: offsets must be nondecreasing");
    assert_eq!(offsets, want_offsets.as_slice(), "{label}: offsets counts mismatch");

    assert_eq!(inv, want_inv.as_slice(), "{label}: inv stable sort mismatch");
    if n == 0 {
        return;
    }

    let mut seen = vec![false; n];
    for &pos in inv {
        assert!(pos >= 0 && (pos as usize) < n, "{label}: inv entry out of range: {pos}");
        let p = pos as usize;
        assert!(!seen[p], "{label}: duplicate inv destination {p}");
        seen[p] = true;
    }

    let x_bits: Vec<u16> = x.iter().map(|v| v.to_bits()).collect();
    for tok in 0..t {
        let src_row = &x_bits[tok * h..(tok + 1) * h];
        for slot in 0..k {
            let pos = inv[tok * k + slot] as usize;
            let dst_row = &x_sorted_bits[pos * h..(pos + 1) * h];
            assert_eq!(dst_row, src_row, "{label}: x_sorted mismatch for tok={tok} slot={slot} pos={pos}");
        }
    }
}

// ---------- Tests ----------

#[test]
fn moe_route_matches_cpu_and_edge_cases() {
    let mut gpu = Gpu::new();
    let op = route_op(&mut gpu);

    // 1. Random inputs for E = 256, K = 8 across T in {0, 1, 5, 64, 1000}.
    let e = 256usize;
    let k = 8usize;
    for &t in &[0usize, 1, 5, 64, 1000] {
        let logits = bf16_values(t * e, 100 + t as u64);
        let (got_ids, got_w) = run_route(&gpu, &op, &logits, t, e, k);
        assert_eq!(got_ids.len(), t * k);
        assert_eq!(got_w.len(), t * k);

        for tok in 0..t {
            let row = &logits[tok * e..(tok + 1) * e];
            let (want_ids, want_w, boundary_gap) = route_row_ref(row, k);
            let gid = &got_ids[tok * k..(tok + 1) * k];
            let gw = &got_w[tok * k..(tok + 1) * k];

            for &id in gid {
                assert!(id >= 0 && (id as usize) < e, "T={t} tok={tok}: id {id} out of range");
            }
            if boundary_gap > 1e-6 {
                assert_eq!(gid, want_ids.as_slice(), "T={t} tok={tok}: ids mismatch (gap={boundary_gap})");
            }
            for slot in 0..k {
                assert!(
                    (gw[slot] - want_w[slot]).abs() <= 1e-6,
                    "T={t} tok={tok} slot={slot}: weight got={} want={}",
                    gw[slot],
                    want_w[slot]
                );
            }
        }
    }

    // 2. Ties, underflow-to-zero probability ties, NaN, -inf, and all -inf rows (E = 256, K = 8).
    let mut special = Vec::<bf16>::new();

    // Row 0: all zeros -> ids 0..7, weights 1/8.
    special.extend(vec![bf16::ZERO; e]);

    // Row 1: ranks 8..10 (indices 7, 8, 9 in sorted order) exactly equal -> smaller id chosen.
    {
        let mut row = vec![bf16::from_f32(-5.0); e];
        for (rank, &id) in [30usize, 10, 200, 77, 5, 199, 12].iter().enumerate() {
            row[id] = bf16::from_f32(6.0 - 0.5 * rank as f32);
        }
        for &tied_id in &[210usize, 42, 130] {
            row[tied_id] = bf16::from_f32(1.0);
        }
        special.extend(row);
    }

    // Row 2: probability ties after f32 underflow (distinct logits both round to p = 0.0 -> smallest id wins).
    {
        let mut row = vec![bf16::NEG_INFINITY; e];
        row[..7].fill(bf16::from_f32(10.0));
        row[12] = bf16::from_f32(-150.0); // exp(-160) == 0.0f in f32
        row[10] = bf16::from_f32(-200.0); // exp(-210) == 0.0f in f32
        special.extend(row);
    }

    // Row 3: mix of finite logits, NaN, and -inf (fewer than K finite entries).
    {
        let mut row = vec![bf16::NAN; e];
        row[3] = bf16::NEG_INFINITY;
        row[20] = bf16::from_f32(2.5);
        row[50] = bf16::from_f32(1.5);
        row[90] = bf16::from_f32(0.5);
        row[120] = bf16::from_f32(-0.5);
        special.extend(row);
    }

    // Row 4: all -inf -> ids 0..7, weights 1/8.
    special.extend(vec![bf16::NEG_INFINITY; e]);

    // Row 5: all NaN and -inf -> treated as all -inf -> ids 0..7, weights 1/8.
    {
        let mut row = vec![bf16::NAN; e];
        for id in (0..e).step_by(3) {
            row[id] = bf16::NEG_INFINITY;
        }
        special.extend(row);
    }

    let n_special = 6usize;
    let (s_ids, s_w) = run_route(&gpu, &op, &special, n_special, e, k);

    // Explicit contract assertions for key rows.
    assert_eq!(&s_ids[0..k], &[0, 1, 2, 3, 4, 5, 6, 7], "all-zero ids");
    for (slot, w) in s_w[..k].iter().enumerate() {
        assert!((w - 0.125).abs() <= 1e-6, "all-zero weight[{slot}]={w}");
    }
    assert_eq!(s_ids[k + 7], 42, "ranks 8..10 tie must pick smallest expert id 42");
    assert_eq!(s_ids[2 * k + 7], 7, "p=0 tie must pick id 7 over higher-logit id 12");
    assert_eq!(&s_ids[4 * k..5 * k], &[0, 1, 2, 3, 4, 5, 6, 7], "all -inf ids");
    assert_eq!(&s_ids[5 * k..6 * k], &[0, 1, 2, 3, 4, 5, 6, 7], "all NaN/-inf ids");
    for row_idx in [4usize, 5] {
        for slot in 0..k {
            assert_eq!(s_w[row_idx * k + slot].to_bits(), (1.0f32 / 8.0f32).to_bits());
        }
    }

    // Full CPU reference check across all special rows.
    for tok in 0..n_special {
        let row = &special[tok * e..(tok + 1) * e];
        let (want_ids, want_w, _) = route_row_ref(row, k);
        assert_eq!(&s_ids[tok * k..(tok + 1) * k], want_ids.as_slice(), "special row {tok} ids");
        for slot in 0..k {
            let g = s_w[tok * k + slot];
            assert!(!g.is_nan(), "special row {tok} slot {slot} produced NaN");
            assert!((g - want_w[slot]).abs() <= 1e-6, "special row {tok} slot {slot}: got={g} want={}", want_w[slot]);
        }
    }

    // 3. E = 1024 (kPerLane = 32) and E = 8 with K = 8 (kPerLane = 1).
    for &(e_case, t_case, seed) in &[(1024usize, 17usize, 301u64), (8usize, 13usize, 302u64)] {
        let mut logits = bf16_values(t_case * e_case, seed);
        // Overwrite last two rows with all-zero and all -inf to cover edge cases at extreme E.
        logits[(t_case - 2) * e_case..(t_case - 1) * e_case].fill(bf16::ZERO);
        logits[(t_case - 1) * e_case..t_case * e_case].fill(bf16::NEG_INFINITY);

        let (got_ids, got_w) = run_route(&gpu, &op, &logits, t_case, e_case, k);
        for tok in 0..t_case {
            let row = &logits[tok * e_case..(tok + 1) * e_case];
            let (want_ids, want_w, boundary_gap) = route_row_ref(row, k);
            let gid = &got_ids[tok * k..(tok + 1) * k];
            let gw = &got_w[tok * k..(tok + 1) * k];
            if boundary_gap > 1e-6 || tok >= t_case - 2 {
                assert_eq!(gid, want_ids.as_slice(), "E={e_case} tok={tok} ids mismatch");
            }
            for slot in 0..k {
                assert!(
                    (gw[slot] - want_w[slot]).abs() <= 1e-6,
                    "E={e_case} tok={tok} slot={slot}: got={} want={}",
                    gw[slot],
                    want_w[slot]
                );
            }
        }
    }
}

#[test]
fn moe_dispatch_correctness_and_shapes() {
    let mut gpu = Gpu::new();
    let op = dispatch_op(&mut gpu);

    const E: usize = 256;
    const K: usize = 8;
    const MAX_T: usize = 2048;
    const MAX_H: usize = 2048;
    const MAX_N: usize = MAX_T * K;

    // Carve one reusable set of device regions and one 64 MiB host staging buffer so
    // all (H, T, pattern) cases stay well within the 256 MiB test arenas and exercise
    // passing a max-shape workspace to smaller T launches.
    let d_x = gpu.dev.carve((MAX_T * MAX_H * 2) as u64, MemTag::Activations).unwrap();
    let d_ids = gpu.dev.carve((MAX_N * 4) as u64, MemTag::Activations).unwrap();
    let d_x_sorted = gpu.dev.carve((MAX_N * MAX_H * 2) as u64, MemTag::Activations).unwrap();
    let d_inv = gpu.dev.carve((MAX_N * 4) as u64, MemTag::Activations).unwrap();
    let d_offsets = gpu.dev.carve(((E + 1) * 4) as u64, MemTag::Activations).unwrap();
    let h_staging = gpu.host.carve((MAX_N * MAX_H * 2) as u64, MemTag::Staging).unwrap();

    let inst = op.instantiate(0, [("num_experts", AttrValue::Int(E as i64))]).unwrap();
    let t_max_x = TensorDesc::on_device(&d_x, 0, &[MAX_T as i64, MAX_H as i64], DType::BF16).unwrap();
    let t_max_ids = TensorDesc::on_device(&d_ids, 0, &[MAX_T as i64, K as i64], DType::I32).unwrap();
    let ws_bytes = inst.workspace_bytes(&[t_max_x, t_max_ids]);
    assert!(ws_bytes > 0);
    let d_ws = gpu.dev.carve(ws_bytes.max(1), MemTag::Workspace).unwrap();

    let patterns = [
        ("random", RoutingPattern::Random),
        ("same8", RoutingPattern::Same8),
        ("empty_edges", RoutingPattern::EmptyEdges),
    ];

    for &h in &[8usize, 2048usize] {
        for &t in &[0usize, 1, 3, 64, 255, 256, 257, 2048] {
            let x = bf16_values(t * h, 400 + (h as u64) * 31 + t as u64);
            write_region_with_staging(&d_x, &h_staging, bf16_as_bytes(&x));

            for &(pname, pattern) in &patterns {
                let ids = make_routing_ids(pattern, t, K, E, 500 + t as u64);
                write_region_with_staging(&d_ids, &h_staging, i32_as_bytes(&ids));

                let n = t * K;
                fill_region_u16(&d_x_sorted, &h_staging, n * h, BF16_SENTINEL);
                fill_region_i32(&d_inv, &h_staging, n, I32_SENTINEL);
                fill_region_i32(&d_offsets, &h_staging, E + 1, I32_SENTINEL);

                let t_x = TensorDesc::on_device(&d_x, 0, &[t as i64, h as i64], DType::BF16).unwrap();
                let t_ids = TensorDesc::on_device(&d_ids, 0, &[t as i64, K as i64], DType::I32).unwrap();
                let t_x_sorted = TensorDesc::on_device(&d_x_sorted, 0, &[n as i64, h as i64], DType::BF16).unwrap();
                let t_inv = TensorDesc::on_device(&d_inv, 0, &[t as i64, K as i64], DType::I32).unwrap();
                let t_offsets = TensorDesc::on_device(&d_offsets, 0, &[(E + 1) as i64], DType::I32).unwrap();

                let inputs = [t_x, t_ids];
                let mut outputs = [t_x_sorted, t_inv, t_offsets];
                op.check(&inputs, &outputs).unwrap();
                unsafe { inst.launch(&inputs, &mut outputs, Some(&d_ws), &gpu.stream).unwrap() };
                gpu.stream.synchronize().unwrap();

                let x_sorted_bits: Vec<u16> = read_region_with_staging(&d_x_sorted, &h_staging, n * h);
                let inv: Vec<i32> = read_region_with_staging(&d_inv, &h_staging, n);
                let offsets: Vec<i32> = read_region_with_staging(&d_offsets, &h_staging, E + 1);

                let label = format!("dispatch H={h} T={t} {pname}");
                assert_dispatch_matches(&label, &x, &ids, &x_sorted_bits, &inv, &offsets, t, h, K, E);
            }
        }
    }

    // Verify out-of-range expert ids are clamped safely into [0, E-1] without OOB writes.
    let t_oob = 4usize;
    let h_oob = 8usize;
    let x_oob = bf16_values(t_oob * h_oob, 999);
    let mut ids_oob = make_routing_ids(RoutingPattern::Random, t_oob, K, E, 1000);
    ids_oob[0] = -17;
    ids_oob[5] = E as i32;
    ids_oob[13] = (E as i32) + 500;
    let (x_sorted_bits, inv, offsets) = run_dispatch_once(&gpu, &op, &x_oob, &ids_oob, t_oob, h_oob, K, E);
    assert_dispatch_matches("dispatch oob clamp", &x_oob, &ids_oob, &x_sorted_bits, &inv, &offsets, t_oob, h_oob, K, E);
}

#[test]
fn moe_combine_bitwise_and_nan_padding() {
    let mut gpu = Gpu::new();
    let op = combine_op(&mut gpu);

    const K: usize = 8;
    const H: usize = 2048;
    const EXTRA: usize = 37;

    for (idx, &t) in [0usize, 1, 7, 64, 300].iter().enumerate() {
        let r = t * K + EXTRA;
        // Scatter inv across [0, R) on odd cases and use [0, T*K) with trailing NaN rows on even cases.
        let inv = if idx % 2 == 0 {
            shuffled_indices(t * K, t * K, 800 + t as u64)
        } else {
            shuffled_indices(r, t * K, 800 + t as u64)
        };
        let weights = normalized_weights(t, K, 850 + t as u64);

        // Fill all R rows with NaN; populate only the rows referenced by inv.
        let mut y = vec![bf16::NAN; r * H];
        let valid_vals = bf16_values(t * K * H, 900 + t as u64);
        for (slot, &row_idx) in inv.iter().enumerate() {
            let row = row_idx as usize;
            y[row * H..(row + 1) * H].copy_from_slice(&valid_vals[slot * H..(slot + 1) * H]);
        }

        let got = run_combine(&gpu, &op, &y, &inv, &weights, r, t, K, H);
        let want = combine_ref(&y, &inv, &weights, t, K, H);
        assert_eq!(got.len(), want.len());
        for i in 0..got.len() {
            assert_eq!(
                got[i].to_bits(),
                want[i].to_bits(),
                "combine T={t} elem={i}: got={} ({:#06x}) want={} ({:#06x})",
                got[i].to_f32(),
                got[i].to_bits(),
                want[i].to_f32(),
                want[i].to_bits(),
            );
        }
    }
}

#[test]
fn shared_gate_mul_matches_f64_ref() {
    let mut gpu = Gpu::new();
    let op = shared_gate_mul_op(&mut gpu);

    for &(h_dim, t_list) in &[(2048usize, &[0usize, 1, 33][..]), (8usize, &[0usize, 1, 5][..])] {
        let w = bf16_values_in(h_dim, 1100 + h_dim as u64, -0.25, 0.25);
        for &t in t_list {
            let shared = bf16_values(t * h_dim, 1200 + t as u64);
            let mut h = bf16_values_in(t * h_dim, 1300 + t as u64, -0.25, 0.25);
            if t >= 3 {
                // Force one strongly positive dot and one strongly negative dot to exercise sigmoid tails.
                for col in 0..h_dim {
                    h[h_dim + col] = w[col];
                    h[2 * h_dim + col] = bf16::from_f32(-w[col].to_f32());
                }
            }

            let got = run_shared_gate_mul(&gpu, &op, &shared, &h, &w, t, h_dim);
            let want = shared_gate_mul_ref(&shared, &h, &w, t, h_dim);
            assert_eq!(got.len(), want.len());

            for i in 0..got.len() {
                let g = got[i].to_f32() as f64;
                let w_val = want[i];
                let tol = (1.0f64 / 128.0) * w_val.abs() + 1e-6;
                assert!(
                    (g - w_val).abs() <= tol,
                    "shared_gate_mul H={h_dim} T={t} elem={i}: got={g} want={w_val} tol={tol}"
                );
            }
        }
    }
}

#[test]
fn moe_ops_batch_invariance() {
    let mut gpu = Gpu::new();
    let r_op = route_op(&mut gpu);
    let d_op = dispatch_op(&mut gpu);
    let c_op = combine_op(&mut gpu);
    let g_op = shared_gate_mul_op(&mut gpu);

    const T_BATCH: usize = 64;
    const TARGET: usize = 17;
    const E: usize = 256;
    const K: usize = 8;
    const H: usize = 2048;

    // 1. moe_route: T = 1 vs row 17 of T = 64.
    let logits_batch = bf16_values(T_BATCH * E, 1401);
    let logits_solo = logits_batch[TARGET * E..(TARGET + 1) * E].to_vec();
    let (r_ids_solo, r_w_solo) = run_route(&gpu, &r_op, &logits_solo, 1, E, K);
    let (r_ids_batch, r_w_batch) = run_route(&gpu, &r_op, &logits_batch, T_BATCH, E, K);
    assert_eq!(&r_ids_batch[TARGET * K..(TARGET + 1) * K], r_ids_solo.as_slice());
    let w_solo_bits: Vec<u32> = r_w_solo.iter().map(|v| v.to_bits()).collect();
    let w_batch_bits: Vec<u32> = r_w_batch[TARGET * K..(TARGET + 1) * K].iter().map(|v| v.to_bits()).collect();
    assert_eq!(w_batch_bits, w_solo_bits);

    // 2. moe_dispatch: x_sorted rows for token 17 are bitwise equal to x[17] regardless of batch.
    let x_batch = bf16_values(T_BATCH * H, 1402);
    let x_solo = x_batch[TARGET * H..(TARGET + 1) * H].to_vec();
    let x_solo_bits: Vec<u16> = x_solo.iter().map(|v| v.to_bits()).collect();
    let (xs_solo, inv_solo, _) = run_dispatch_once(&gpu, &d_op, &x_solo, &r_ids_solo, 1, H, K, E);
    let (xs_batch, inv_batch, _) = run_dispatch_once(&gpu, &d_op, &x_batch, &r_ids_batch, T_BATCH, H, K, E);
    for slot in 0..K {
        let p_solo = inv_solo[slot] as usize;
        let p_batch = inv_batch[TARGET * K + slot] as usize;
        assert_eq!(&xs_solo[p_solo * H..(p_solo + 1) * H], x_solo_bits.as_slice());
        assert_eq!(&xs_batch[p_batch * H..(p_batch + 1) * H], x_solo_bits.as_slice());
    }

    // 3. moe_combine: identical referenced expert outputs and weights yield bitwise-equal out[17].
    let mut y_batch = bf16_values(T_BATCH * K * H, 1403);
    let y_solo = bf16_values(K * H, 1404);
    for slot in 0..K {
        let p_solo = inv_solo[slot] as usize;
        let p_batch = inv_batch[TARGET * K + slot] as usize;
        y_batch[p_batch * H..(p_batch + 1) * H].copy_from_slice(&y_solo[p_solo * H..(p_solo + 1) * H]);
    }
    let comb_solo = run_combine(&gpu, &c_op, &y_solo, &inv_solo, &r_w_solo, K, 1, K, H);
    let comb_batch = run_combine(&gpu, &c_op, &y_batch, &inv_batch, &r_w_batch, T_BATCH * K, T_BATCH, K, H);
    let c_solo_bits: Vec<u16> = comb_solo.iter().map(|v| v.to_bits()).collect();
    let c_batch_bits: Vec<u16> = comb_batch[TARGET * H..(TARGET + 1) * H].iter().map(|v| v.to_bits()).collect();
    assert_eq!(c_batch_bits, c_solo_bits);

    // 4. shared_gate_mul: T = 1 vs row 17 of T = 64.
    let shared_batch = bf16_values(T_BATCH * H, 1405);
    let h_batch = bf16_values_in(T_BATCH * H, 1406, -0.25, 0.25);
    let w_gate = bf16_values_in(H, 1407, -0.25, 0.25);
    let gate_solo = run_shared_gate_mul(
        &gpu,
        &g_op,
        &shared_batch[TARGET * H..(TARGET + 1) * H],
        &h_batch[TARGET * H..(TARGET + 1) * H],
        &w_gate,
        1,
        H,
    );
    let gate_batch = run_shared_gate_mul(&gpu, &g_op, &shared_batch, &h_batch, &w_gate, T_BATCH, H);
    let g_solo_bits: Vec<u16> = gate_solo.iter().map(|v| v.to_bits()).collect();
    let g_batch_bits: Vec<u16> = gate_batch[TARGET * H..(TARGET + 1) * H].iter().map(|v| v.to_bits()).collect();
    assert_eq!(g_batch_bits, g_solo_bits);
}

#[test]
fn moe_cuda_graph_replay_dispatch_and_combine() {
    if !GRAPHS_RECORD_WORK {
        return;
    }
    let mut gpu = Gpu::new();
    let disp_op = dispatch_op(&mut gpu);
    let comb_op = combine_op(&mut gpu);

    const T: usize = 64;
    const E: usize = 256;
    const K: usize = 8;
    const H: usize = 2048;
    const N: usize = T * K;

    let x = bf16_values(T * H, 1601);
    let weights = normalized_weights(T, K, 1602);
    let init_ids = make_routing_ids(RoutingPattern::Random, T, K, E, 1603);

    let (d_x, t_x) = upload_bf16(&gpu, &x, &[T as i64, H as i64]);
    let (d_ids, t_ids) = gpu.upload_i32(&init_ids, &[T as i64, K as i64]);
    let (d_weights, t_weights) = gpu.upload::<f32>(&weights, &[T as i64, K as i64]);
    let (d_x_sorted, t_x_sorted) = gpu.empty(&[N as i64, H as i64], DType::BF16);
    let (d_inv, t_inv) = gpu.empty(&[T as i64, K as i64], DType::I32);
    let (d_offsets, t_offsets) = gpu.empty(&[(E + 1) as i64], DType::I32);
    let (d_out, t_out) = gpu.empty(&[T as i64, H as i64], DType::BF16);

    let disp_inst = disp_op.instantiate(0, [("num_experts", AttrValue::Int(E as i64))]).unwrap();
    let comb_inst = comb_op.instantiate(0, no_attrs()).unwrap();
    let ws_bytes = disp_inst.workspace_bytes(&[t_x, t_ids]);
    let d_ws = gpu.dev.carve(ws_bytes.max(1), MemTag::Workspace).unwrap();
    let h_staging = gpu.host.carve((N * H * 2) as u64, MemTag::Staging).unwrap();

    // Capture dispatch -> combine into a single CUDA Graph on gpu.stream.
    disp_op.check(&[t_x, t_ids], &[t_x_sorted, t_inv, t_offsets]).unwrap();
    comb_op.check(&[t_x_sorted, t_inv, t_weights], &[t_out]).unwrap();
    let mut disp_outs = [t_x_sorted, t_inv, t_offsets];
    let mut comb_outs = [t_out];
    gpu.stream.begin_capture().unwrap();
    unsafe {
        disp_inst.launch(&[t_x, t_ids], &mut disp_outs, Some(&d_ws), &gpu.stream).unwrap();
        comb_inst.launch(&[t_x_sorted, t_inv, t_weights], &mut comb_outs, None, &gpu.stream).unwrap();
    }
    let graph = gpu.stream.end_capture().unwrap();

    // Replay the captured graph for three distinct ids contents overwritten in place into d_ids.
    let cases: [(&str, Vec<i32>); 3] = [
        ("random", make_routing_ids(RoutingPattern::Random, T, K, E, 1701)),
        ("all_same_8", make_routing_ids(RoutingPattern::Same8, T, K, E, 1702)),
        ("disjoint", make_disjoint_ids(T, K, E)),
    ];

    // Keep captured input regions live across all graph replays.
    let _keep = (&d_x, &d_weights);

    for (label, ids) in &cases {
        write_region_with_staging(&d_ids, &h_staging, i32_as_bytes(ids));
        fill_region_u16(&d_x_sorted, &h_staging, N * H, BF16_SENTINEL);
        fill_region_i32(&d_inv, &h_staging, N, I32_SENTINEL);
        fill_region_i32(&d_offsets, &h_staging, E + 1, I32_SENTINEL);
        fill_region_u16(&d_out, &h_staging, T * H, BF16_SENTINEL);

        unsafe { graph.launch(&gpu.stream).unwrap() };
        gpu.stream.synchronize().unwrap();

        let g_x_sorted: Vec<u16> = read_region_with_staging(&d_x_sorted, &h_staging, N * H);
        let g_inv: Vec<i32> = read_region_with_staging(&d_inv, &h_staging, N);
        let g_offsets: Vec<i32> = read_region_with_staging(&d_offsets, &h_staging, E + 1);
        let g_out: Vec<u16> = read_region_with_staging(&d_out, &h_staging, T * H);

        // Compare bitwise against an eager dispatch + combine run on the same inputs.
        let (e_x_sorted, e_inv, e_offsets) = run_dispatch_once(&gpu, &disp_op, &x, ids, T, H, K, E);
        let e_y: Vec<bf16> = e_x_sorted.iter().map(|&b| bf16::from_bits(b)).collect();
        let e_out_bf16 = run_combine(&gpu, &comb_op, &e_y, &e_inv, &weights, N, T, K, H);
        let e_out: Vec<u16> = e_out_bf16.iter().map(|v| v.to_bits()).collect();

        assert_eq!(g_offsets, e_offsets, "graph replay {label}: offsets mismatch");
        assert_eq!(g_inv, e_inv, "graph replay {label}: inv mismatch");
        assert_eq!(g_x_sorted, e_x_sorted, "graph replay {label}: x_sorted mismatch");
        assert_eq!(g_out, e_out, "graph replay {label}: combine out mismatch");
    }
}

#[test]
fn moe_invalid_args_rejected() {
    let mut gpu = Gpu::new();
    let r_op = route_op(&mut gpu);
    let d_op = dispatch_op(&mut gpu);
    let c_op = combine_op(&mut gpu);
    let g_op = shared_gate_mul_op(&mut gpu);

    // moe_route: K > E and E > 1024 must return OI_ERR_INVALID_ARG (1).
    let (_d_l, t_l) = gpu.empty(&[4, 6], DType::BF16);
    let (_d_i, t_i) = gpu.empty(&[4, 8], DType::I32);
    let (_d_w, t_w) = gpu.empty(&[4, 8], DType::F32);
    let r_inst = r_op.instantiate(0, [("top_k", AttrValue::Int(8))]).unwrap();
    let err = unsafe { r_inst.launch(&[t_l], &mut [t_i, t_w], None, &gpu.stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "expected OI_ERR_INVALID_ARG, got {err:?}");
    let (_d_l2, t_l2) = gpu.empty(&[4, 1025], DType::BF16);
    let err = unsafe { r_inst.launch(&[t_l2], &mut [t_i, t_w], None, &gpu.stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "expected OI_ERR_INVALID_ARG, got {err:?}");

    // moe_dispatch: H not a multiple of 8.
    let (_d_x, t_x) = gpu.empty(&[2, 12], DType::BF16);
    let (_d_ids, t_ids) = gpu.empty(&[2, 4], DType::I32);
    let (_d_xs, t_xs) = gpu.empty(&[8, 12], DType::BF16);
    let (_d_inv, t_inv) = gpu.empty(&[2, 4], DType::I32);
    let (_d_off, t_off) = gpu.empty(&[17], DType::I32);
    let d_inst = d_op.instantiate(0, [("num_experts", AttrValue::Int(16))]).unwrap();
    let ws = gpu.dev.carve(d_inst.workspace_bytes(&[t_x, t_ids]).max(1), MemTag::Workspace).unwrap();
    let err = unsafe { d_inst.launch(&[t_x, t_ids], &mut [t_xs, t_inv, t_off], Some(&ws), &gpu.stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "expected OI_ERR_INVALID_ARG, got {err:?}");

    // moe_combine: R < T * K.
    let (_d_y, t_y) = gpu.empty(&[7, 16], DType::BF16);
    let (_d_ci, t_ci) = gpu.empty(&[2, 4], DType::I32);
    let (_d_cw, t_cw) = gpu.empty(&[2, 4], DType::F32);
    let (_d_co, t_co) = gpu.empty(&[2, 16], DType::BF16);
    let c_inst = c_op.instantiate(0, no_attrs()).unwrap();
    let err = unsafe { c_inst.launch(&[t_y, t_ci, t_cw], &mut [t_co], None, &gpu.stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "expected OI_ERR_INVALID_ARG, got {err:?}");

    // shared_gate_mul: H not a multiple of 8.
    let (_d_s, t_s) = gpu.empty(&[2, 10], DType::BF16);
    let (_d_h, t_h) = gpu.empty(&[2, 10], DType::BF16);
    let (_d_gw, t_gw) = gpu.empty(&[1, 10], DType::BF16);
    let (_d_go, t_go) = gpu.empty(&[2, 10], DType::BF16);
    let g_inst = g_op.instantiate(0, no_attrs()).unwrap();
    let err = unsafe { g_inst.launch(&[t_s, t_h, t_gw], &mut [t_go], None, &gpu.stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "expected OI_ERR_INVALID_ARG, got {err:?}");
}
