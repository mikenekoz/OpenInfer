//! GPU tests and f64 CPU reference for grouped MoE GEMM (`examples/qwen3_5/kernel/moe_gemm.cu`).
//!
//! Covers random routing at M = 8, 512, 16384 for (N, K) = (1024, 2048) and (2048, 512), tile-
//! boundary segment lengths and empty experts, leading/trailing unused rows with NaN isolation,
//! bitwise batch invariance, E = 8 and E = 1 (plain GEMM) plus contract edge cases, CUDA Graph
//! capture/replay with in-place offsets updates, and a timing printout.
#![cfg(feature = "cuda")]
// the element check reports where and against what it compared
#![allow(clippy::too_many_arguments)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use half::bf16;
use openinfer_api::dtype::DType;
use openinfer_api::memory::{DeviceRegion, MemTag};
use openinfer_api::ops::{AttrSchema, TensorDesc};
use openinfer_core::device::{backend, DeviceArena, Event, HostArena, Stream, GRAPHS_RECORD_WORK};
use openinfer_core::ops::{Compiler, OpDef, OpError, OpRegistry};

mod common;

use common::gpu::{no_attrs, values, Gpu};

const OI_ERR_UNSUPPORTED: i32 = 3;
const STAGE_CHUNK_BYTES: usize = 8 << 20;

fn make_gpu(dev_mib: u64, host_mib: u64) -> Gpu {
    let cache = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("op-cache");
    Gpu {
        compiler: Compiler::detect().unwrap().with_cache_dir(cache),
        reg: OpRegistry::new(),
        dev: DeviceArena::with_capacity(0, dev_mib << 20).unwrap(),
        host: HostArena::reserve(host_mib << 20).unwrap(),
        stream: Stream::new(0).unwrap(),
    }
}

fn moe_gemm_op(gpu: &mut Gpu) -> Arc<OpDef> {
    gpu.op("moe_gemm.cu", "moe_gemm", &[DType::BF16, DType::I32, DType::BF16], &[DType::BF16], AttrSchema::empty())
}

// Copies host bytes into an existing DeviceRegion using a staging carve from gpu.host and
// backend::memcpy, chunked so 1 GiB weight uploads fit inside a modest pinned HostArena.
fn overwrite_bytes(gpu: &Gpu, dst: &DeviceRegion, bytes: &[u8]) {
    assert!(bytes.len() as u64 <= dst.len());
    if bytes.is_empty() {
        return;
    }
    let stage_len = bytes.len().min(STAGE_CHUNK_BYTES);
    let stage = gpu.host.carve(stage_len as u64, MemTag::Staging).unwrap();
    let mut off = 0usize;
    while off < bytes.len() {
        let n = (bytes.len() - off).min(stage_len);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr().add(off), stage.as_ptr(), n);
            backend::memcpy(dst.ptr() + off as u64, stage.as_ptr() as u64, n as u64).unwrap();
        }
        off += n;
    }
}

fn overwrite_i32(gpu: &Gpu, dst: &DeviceRegion, vals: &[i32]) {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) };
    overwrite_bytes(gpu, dst, bytes);
}

fn overwrite_bf16(gpu: &Gpu, dst: &DeviceRegion, vals: &[bf16]) {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) };
    overwrite_bytes(gpu, dst, bytes);
}

fn upload_bf16(gpu: &Gpu, vals: &[bf16], shape: &[i64]) -> (DeviceRegion, TensorDesc) {
    let byte_len = std::mem::size_of_val(vals);
    let d = gpu.dev.carve(byte_len.max(1) as u64, MemTag::Activations).unwrap();
    overwrite_bf16(gpu, &d, vals);
    let t = TensorDesc::on_device(&d, 0, shape, DType::BF16).unwrap();
    (d, t)
}

fn download_bf16(gpu: &Gpu, src: &DeviceRegion, n: usize) -> Vec<bf16> {
    if n == 0 {
        return Vec::new();
    }
    let total_bytes = n * std::mem::size_of::<bf16>();
    let stage_len = total_bytes.min(STAGE_CHUNK_BYTES);
    let stage = gpu.host.carve(stage_len as u64, MemTag::Staging).unwrap();
    let mut out = vec![bf16::from_bits(0); n];
    let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), total_bytes) };
    let mut off = 0usize;
    while off < total_bytes {
        let chunk = (total_bytes - off).min(stage_len);
        unsafe {
            backend::memcpy(stage.as_ptr() as u64, src.ptr() + off as u64, chunk as u64).unwrap();
            std::ptr::copy_nonoverlapping(stage.as_ptr(), out_bytes.as_mut_ptr().add(off), chunk);
        }
        off += chunk;
    }
    out
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

// Scales bf16 inputs by K^(-1/4) so dot products over K stay O(1). For huge weight tensors
// (>1M elems), fills from a 256-entry bf16 LUT derived from values::<bf16> to stay fast in debug.
fn gen_bf16(n: usize, seed: u64, k: usize) -> (Vec<bf16>, f64) {
    let scale = 0.5 / (k as f32).powf(0.25);
    if n <= (1 << 20) {
        let raw = values::<bf16>(n, seed);
        let mut out = Vec::with_capacity(n);
        let mut max_abs = 0.0f64;
        for v in raw {
            let b = bf16::from_f32(v * scale);
            max_abs = max_abs.max(b.to_f64().abs());
            out.push(b);
        }
        (out, max_abs)
    } else {
        let raw = values::<bf16>(256, seed);
        let mut lut = [bf16::from_bits(0); 256];
        let mut max_abs = 0.0f64;
        for (dst, v) in lut.iter_mut().zip(raw) {
            let b = bf16::from_f32(v * scale);
            max_abs = max_abs.max(b.to_f64().abs());
            *dst = b;
        }
        let mut out = vec![bf16::from_bits(0); n];
        let mut rng = seed;
        let mut i = 0usize;
        while i + 8 <= n {
            let mut word = splitmix64(&mut rng);
            for j in 0..8 {
                out[i + j] = lut[(word & 0xff) as usize];
                word >>= 8;
            }
            i += 8;
        }
        while i < n {
            let word = splitmix64(&mut rng);
            out[i] = lut[(word & 0xff) as usize];
            i += 1;
        }
        (out, max_abs)
    }
}

fn offsets_from_counts(start: i32, counts: &[i32]) -> Vec<i32> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut cur = start;
    offsets.push(cur);
    for &c in counts {
        cur += c;
        offsets.push(cur);
    }
    offsets
}

fn random_offsets(e: usize, m: usize, seed: u64) -> Vec<i32> {
    let mut counts = vec![0i32; e];
    let mut rng = seed;
    for _ in 0..m {
        counts[(splitmix64(&mut rng) as usize) % e] += 1;
    }
    offsets_from_counts(0, &counts)
}

#[inline]
fn bf16_to_f64(b: bf16) -> f64 {
    f32::from_bits((b.to_bits() as u32) << 16) as f64
}

fn check_elem(label: &str, row: usize, col: usize, got: bf16, want: bf16, k: usize, max_x: f64, max_w: f64) {
    let g = got.to_f64();
    let w = want.to_f64();
    assert!(g.is_finite(), "{label} [{row}, {col}]: non-finite got={got:?} want={want:?}");
    let tol = (w.abs() * 2f64.powi(-7)) + (2f64.powi(-15) * (k as f64).sqrt() * max_x * max_w);
    let err = (g - w).abs();
    assert!(
        err <= tol,
        "{label} [{row}, {col}]: got={g} ({:#06x}) want={w} ({:#06x}) err={err:.6e} tol={tol:.6e}",
        got.to_bits(),
        want.to_bits(),
    );
}

fn assert_bitwise_eq(label: &str, a: &[bf16], b: &[bf16]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: bitwise mismatch at index {i}: {:#06x} vs {:#06x}",
            x.to_bits(),
            y.to_bits(),
        );
    }
}

fn sample_cols(n: usize) -> Vec<usize> {
    let mut cols = Vec::new();
    for tile in (0..n).step_by(64) {
        // Covers all 4 warps, both mma n-sub-tiles, and odd/even bf162 lanes in every N-tile.
        for &off in &[0usize, 17, 42, 63] {
            if tile + off < n {
                cols.push(tile + off);
            }
        }
    }
    cols
}

// Verifies all active rows are finite and matches them against an f64 CPU reference rounded to
// bf16. Checks every element when total FMAs <= 200M; for large M, checks every expert's boundary
// rows across all N-tiles/warps plus 16 full rows across all N columns.
#[allow(clippy::too_many_arguments)]
fn verify_active_outputs(
    label: &str,
    got: &[bf16],
    x: &[bf16],
    w: &[bf16],
    offsets: &[i32],
    n: usize,
    k: usize,
    max_x: f64,
    max_w: f64,
) {
    let e = offsets.len() - 1;
    let active_start = offsets[0] as usize;
    let active_end = offsets[e] as usize;
    let active_rows = active_end - active_start;

    for r in active_start..active_end {
        let row_slice = &got[r * n..(r + 1) * n];
        for (c, &v) in row_slice.iter().enumerate() {
            assert!(v.is_finite(), "{label} [{r}, {c}]: non-finite output ({:#06x})", v.to_bits());
        }
    }

    let full = (active_rows as u64) * (n as u64) * (k as u64) <= 200_000_000;
    let mut x_row_f64 = vec![0.0f64; k];

    if full {
        for expert in 0..e {
            let start = offsets[expert] as usize;
            let end = offsets[expert + 1] as usize;
            let w_expert = &w[expert * n * k..(expert + 1) * n * k];
            for r in start..end {
                for (dst, &xv) in x_row_f64.iter_mut().zip(&x[r * k..(r + 1) * k]) {
                    *dst = bf16_to_f64(xv);
                }
                for c in 0..n {
                    let w_row = &w_expert[c * k..(c + 1) * k];
                    let mut sum = 0.0f64;
                    for (&xf, &wv) in x_row_f64.iter().zip(w_row) {
                        sum += xf * bf16_to_f64(wv);
                    }
                    check_elem(label, r, c, got[r * n + c], bf16::from_f64(sum), k, max_x, max_w);
                }
            }
        }
        return;
    }

    let cols = sample_cols(n);
    let mut full_rows_checked = 0usize;
    let mut expert_stride = 1usize;
    let active_experts = (0..e).filter(|&ex| offsets[ex] < offsets[ex + 1]).count();
    if active_experts > 16 {
        expert_stride = active_experts / 16;
    }
    let mut seen_active = 0usize;

    for expert in 0..e {
        let start = offsets[expert] as usize;
        let end = offsets[expert + 1] as usize;
        if start == end {
            continue;
        }
        let check_one_full = seen_active.is_multiple_of(expert_stride) && (full_rows_checked < 16);
        seen_active += 1;

        let mut rows = vec![start];
        if end - start > 1 {
            rows.push(end - 1);
        }
        if end - start > 16 {
            rows.push(start + 15);
            rows.push(start + 16);
        }
        rows.sort_unstable();
        rows.dedup();

        let w_expert = &w[expert * n * k..(expert + 1) * n * k];
        for (idx, &r) in rows.iter().enumerate() {
            for (dst, &xv) in x_row_f64.iter_mut().zip(&x[r * k..(r + 1) * k]) {
                *dst = bf16_to_f64(xv);
            }
            if check_one_full && idx == 0 {
                full_rows_checked += 1;
                for c in 0..n {
                    let w_row = &w_expert[c * k..(c + 1) * k];
                    let mut sum = 0.0f64;
                    for (&xf, &wv) in x_row_f64.iter().zip(w_row) {
                        sum += xf * bf16_to_f64(wv);
                    }
                    check_elem(label, r, c, got[r * n + c], bf16::from_f64(sum), k, max_x, max_w);
                }
            } else {
                for &c in &cols {
                    let w_row = &w_expert[c * k..(c + 1) * k];
                    let mut sum = 0.0f64;
                    for (&xf, &wv) in x_row_f64.iter().zip(w_row) {
                        sum += xf * bf16_to_f64(wv);
                    }
                    check_elem(label, r, c, got[r * n + c], bf16::from_f64(sum), k, max_x, max_w);
                }
            }
        }
    }
}

// 1. Random routing at M = 8 (T=1), 512 (T=64), 16384 (T=2048) for both real Qwen3.5 shapes.
#[test]
fn random_routing_real_shapes() {
    let e = 256usize;
    for &(n, k, dev_mib) in &[(1024usize, 2048usize, 1400u64), (2048usize, 512usize, 800u64)] {
        let mut gpu = make_gpu(dev_mib, 128);
        let op = moe_gemm_op(&mut gpu);
        let (w, max_w) = gen_bf16(e * n * k, 1000 + (n as u64) * 7 + k as u64, k);
        let (_d_w, t_w) = upload_bf16(&gpu, &w, &[e as i64, n as i64, k as i64]);

        for &m in &[8usize, 512, 16384] {
            let offsets = random_offsets(e, m, 2000 + m as u64 + n as u64);
            let (x, max_x) = gen_bf16(m * k, 3000 + m as u64 + k as u64, k);

            let (_d_x, t_x) = upload_bf16(&gpu, &x, &[m as i64, k as i64]);
            let (_d_off, t_off) = gpu.upload_i32(&offsets, &[(e + 1) as i64]);
            let (d_y1, t_y1) = gpu.empty(&[m as i64, n as i64], DType::BF16);
            let (d_y2, t_y2) = gpu.empty(&[m as i64, n as i64], DType::BF16);

            gpu.run(&op, no_attrs(), &[t_x, t_off, t_w], &[t_y1]);
            gpu.run(&op, no_attrs(), &[t_x, t_off, t_w], &[t_y2]);

            let y1 = download_bf16(&gpu, &d_y1, m * n);
            let y2 = download_bf16(&gpu, &d_y2, m * n);
            let label = format!("random E={e} N={n} K={k} M={m}");
            assert_bitwise_eq(&format!("{label} determinism"), &y1, &y2);
            verify_active_outputs(&label, &y1, &x, &w, &offsets, n, k, max_x, max_w);
        }
    }
}

// 2. Segment lengths around BM=16 and 64, empty first/middle/last, all in expert 0 or E-1.
#[test]
fn segment_lengths_and_empty_experts() {
    let e = 256usize;
    for &(n, k, dev_mib) in &[(1024usize, 2048usize, 1152u64), (2048usize, 512usize, 640u64)] {
        let mut gpu = make_gpu(dev_mib, 128);
        let op = moe_gemm_op(&mut gpu);
        let (w, max_w) = gen_bf16(e * n * k, 4000 + n as u64, k);
        let (_d_w, t_w) = upload_bf16(&gpu, &w, &[e as i64, n as i64, k as i64]);

        // Case A: empty expert 0, boundary lengths interleaved with empty middle experts, empty E-1.
        let mut counts_mixed = vec![0i32; e];
        let spec: &[(usize, i32)] = &[
            (1, 15), // BM - 1
            (2, 16), // BM
            (3, 17), // BM + 1
            (5, 1),
            (8, 7),
            (32, 63),
            (64, 64),
            (127, 65),
            (129, 31), // empty expert 128 in middle
            (200, 32),
            (254, 33), // expert 255 remains empty
        ];
        for &(ex, len) in spec {
            counts_mixed[ex] = len;
        }
        assert_eq!(counts_mixed[0], 0);
        assert_eq!(counts_mixed[128], 0);
        assert_eq!(counts_mixed[e - 1], 0);

        // Case B: all M rows in expert 0.
        let mut counts_first = vec![0i32; e];
        counts_first[0] = 73;

        // Case C: all M rows in expert E-1.
        let mut counts_last = vec![0i32; e];
        counts_last[e - 1] = 65;

        for (tag, counts) in
            [("mixed_boundaries", counts_mixed), ("all_expert_0", counts_first), ("all_expert_last", counts_last)]
        {
            let offsets = offsets_from_counts(0, &counts);
            let m = offsets[e] as usize;
            let (x, max_x) = gen_bf16(m * k, 5000 + m as u64 + n as u64, k);
            let (_d_x, t_x) = upload_bf16(&gpu, &x, &[m as i64, k as i64]);
            let (_d_off, t_off) = gpu.upload_i32(&offsets, &[(e + 1) as i64]);
            let (d_y, t_y) = gpu.empty(&[m as i64, n as i64], DType::BF16);

            gpu.run(&op, no_attrs(), &[t_x, t_off, t_w], &[t_y]);
            let y = download_bf16(&gpu, &d_y, m * n);
            let label = format!("{tag} N={n} K={k} M={m}");
            verify_active_outputs(&label, &y, &x, &w, &offsets, n, k, max_x, max_w);
        }
    }
}

// 3. Unused leading (offsets[0] > 0) and trailing (offsets[E] < M) rows stay NaN and do not leak.
#[test]
fn unused_head_and_tail_nan_isolation() {
    let e = 256usize;
    let n = 1024usize;
    let k = 2048usize;
    let mut gpu = make_gpu(1152, 128);
    let op = moe_gemm_op(&mut gpu);
    let (w, max_w) = gen_bf16(e * n * k, 6001, k);
    let (_d_w, t_w) = upload_bf16(&gpu, &w, &[e as i64, n as i64, k as i64]);

    let nan_val = bf16::from_bits(0x7fc0);
    let m = 96usize;
    let head = 11i32;
    let mut counts = vec![0i32; e];
    counts[0] = 1;
    counts[7] = 15;
    counts[42] = 16;
    counts[128] = 17;
    counts[255] = 14;
    let offsets = offsets_from_counts(head, &counts);
    let active_start = offsets[0] as usize;
    let active_end = offsets[e] as usize;
    assert_eq!(active_start, 11);
    assert_eq!(active_end, 74);
    assert!(active_end < m);

    let (mut x, max_x) = gen_bf16(m * k, 6002, k);
    for r in 0..active_start {
        x[r * k..(r + 1) * k].fill(nan_val);
    }
    for r in active_end..m {
        x[r * k..(r + 1) * k].fill(nan_val);
    }
    let y_init = vec![nan_val; m * n];

    let (_d_x, t_x) = upload_bf16(&gpu, &x, &[m as i64, k as i64]);
    let (_d_off, t_off) = gpu.upload_i32(&offsets, &[(e + 1) as i64]);
    let (d_y, t_y) = upload_bf16(&gpu, &y_init, &[m as i64, n as i64]);

    gpu.run(&op, no_attrs(), &[t_x, t_off, t_w], &[t_y]);
    let y = download_bf16(&gpu, &d_y, m * n);

    for r in (0..active_start).chain(active_end..m) {
        for c in 0..n {
            assert_eq!(
                y[r * n + c].to_bits(),
                nan_val.to_bits(),
                "unused row {r} col {c} was overwritten (got {:#06x})",
                y[r * n + c].to_bits(),
            );
        }
    }
    verify_active_outputs("nan_isolation", &y, &x, &w, &offsets, n, k, max_x, max_w);

    // Zero active rows (offsets[0] == offsets[E] > 0) with all-NaN x and y leaves y untouched.
    let m_zero = 32usize;
    let offsets_zero = vec![17i32; e + 1];
    let x_zero = vec![nan_val; m_zero * k];
    let y_zero_init = vec![nan_val; m_zero * n];
    let (_d_xz, t_xz) = upload_bf16(&gpu, &x_zero, &[m_zero as i64, k as i64]);
    let (_d_oz, t_oz) = gpu.upload_i32(&offsets_zero, &[(e + 1) as i64]);
    let (d_yz, t_yz) = upload_bf16(&gpu, &y_zero_init, &[m_zero as i64, n as i64]);

    gpu.run(&op, no_attrs(), &[t_xz, t_oz, t_w], &[t_yz]);
    let y_zero = download_bf16(&gpu, &d_yz, m_zero * n);
    assert_bitwise_eq("zero_active_rows_nan", &y_zero, &y_zero_init);
}

// 4. Batch invariance: an expert segment yields bitwise-identical output across different M and
//    different offsets/tile alignments.
#[test]
fn batch_invariance_bitwise() {
    let e = 256usize;
    let target_e = 73usize;
    let seg_len = 23usize; // spans BM=16 boundary (16 + 7)

    for &(n, k, dev_mib) in &[(1024usize, 2048usize, 1152u64), (2048usize, 512usize, 640u64)] {
        let mut gpu = make_gpu(dev_mib, 128);
        let op = moe_gemm_op(&mut gpu);
        let (w, max_w) = gen_bf16(e * n * k, 7000 + n as u64, k);
        let (_d_w, t_w) = upload_bf16(&gpu, &w, &[e as i64, n as i64, k as i64]);

        let (x_seg, max_x_seg) = gen_bf16(seg_len * k, 7100 + k as u64, k);

        // Standalone: M = 23, segment starts at row 0.
        let mut counts_solo = vec![0i32; e];
        counts_solo[target_e] = seg_len as i32;
        let offsets_solo = offsets_from_counts(0, &counts_solo);
        let (_d_xs, t_xs) = upload_bf16(&gpu, &x_seg, &[seg_len as i64, k as i64]);
        let (_d_os, t_os) = gpu.upload_i32(&offsets_solo, &[(e + 1) as i64]);
        let (d_ys, t_ys) = gpu.empty(&[seg_len as i64, n as i64], DType::BF16);
        gpu.run(&op, no_attrs(), &[t_xs, t_os, t_w], &[t_ys]);
        let y_solo = download_bf16(&gpu, &d_ys, seg_len * n);
        verify_active_outputs(
            &format!("batch_inv_solo N={n} K={k}"),
            &y_solo,
            &x_seg,
            &w,
            &offsets_solo,
            n,
            k,
            max_x_seg,
            max_w,
        );

        // Embedding 1: M = 137, segment starts at row 53 (53 % 16 == 5).
        let m1 = 137usize;
        let mut counts1 = vec![0i32; e];
        counts1[0] = 19;
        counts1[15] = 17;
        counts1[72] = 17; // sum before target_e = 53
        counts1[target_e] = seg_len as i32;
        counts1[74] = 29;
        counts1[255] = 32; // total = 137
        let offsets1 = offsets_from_counts(0, &counts1);
        let start1 = offsets1[target_e] as usize;
        assert_eq!(start1, 53);
        let (mut x1, _) = gen_bf16(m1 * k, 7200 + n as u64, k);
        x1[start1 * k..(start1 + seg_len) * k].copy_from_slice(&x_seg);
        let (_d_x1, t_x1) = upload_bf16(&gpu, &x1, &[m1 as i64, k as i64]);
        let (_d_o1, t_o1) = gpu.upload_i32(&offsets1, &[(e + 1) as i64]);
        let (d_y1, t_y1) = gpu.empty(&[m1 as i64, n as i64], DType::BF16);
        gpu.run(&op, no_attrs(), &[t_x1, t_o1, t_w], &[t_y1]);
        let y1 = download_bf16(&gpu, &d_y1, m1 * n);
        assert_bitwise_eq(&format!("batch_inv_embed1 N={n} K={k}"), &y1[start1 * n..(start1 + seg_len) * n], &y_solo);

        // Embedding 2: M = 1024 with leading offset 7 and trailing unused rows, segment at 411.
        let m2 = 1024usize;
        let head2 = 7i32;
        let mut counts2 = vec![0i32; e];
        for (ex, c) in counts2[..target_e].iter_mut().enumerate() {
            *c = if ex % 2 == 0 { 5 } else { 6 };
        }
        // Adjust expert 71 so offsets2[target_e] == 411 (411 % 16 == 11).
        let before: i32 = head2 + counts2[..target_e].iter().sum::<i32>();
        counts2[71] += 411 - before;
        counts2[target_e] = seg_len as i32;
        counts2[target_e + 1..].fill(3);
        let offsets2 = offsets_from_counts(head2, &counts2);
        let start2 = offsets2[target_e] as usize;
        assert_eq!(start2, 411);
        assert!((offsets2[e] as usize) < m2);
        let (mut x2, _) = gen_bf16(m2 * k, 7300 + k as u64, k);
        x2[start2 * k..(start2 + seg_len) * k].copy_from_slice(&x_seg);
        let (_d_x2, t_x2) = upload_bf16(&gpu, &x2, &[m2 as i64, k as i64]);
        let (_d_o2, t_o2) = gpu.upload_i32(&offsets2, &[(e + 1) as i64]);
        let (d_y2, t_y2) = gpu.empty(&[m2 as i64, n as i64], DType::BF16);
        gpu.run(&op, no_attrs(), &[t_x2, t_o2, t_w], &[t_y2]);
        let y2 = download_bf16(&gpu, &d_y2, m2 * n);
        assert_bitwise_eq(&format!("batch_inv_embed2 N={n} K={k}"), &y2[start2 * n..(start2 + seg_len) * n], &y_solo);
    }
}

// 5. E = 8 small cases (including K = 64 / 128 pipeline boundary), E = 1 plain GEMM, and M = 0 /
//    unsupported N, K checks.
#[test]
fn small_e8_and_single_expert_e1() {
    let mut gpu = Gpu::new();
    let op = moe_gemm_op(&mut gpu);

    // E = 8 across minimal K-tile counts (1 and 2) and both real (N, K) shapes.
    let e8 = 8usize;
    let counts8 = [0i32, 1, 15, 16, 17, 0, 7, 3];
    let offsets8 = offsets_from_counts(0, &counts8);
    let m8 = offsets8[e8] as usize;
    for &(n, k) in &[(64usize, 64usize), (64, 128), (1024, 2048), (2048, 512)] {
        let (w, max_w) = gen_bf16(e8 * n * k, 8000 + n as u64 + k as u64, k);
        let (x, max_x) = gen_bf16(m8 * k, 8100 + n as u64 + k as u64, k);
        let (_d_w, t_w) = upload_bf16(&gpu, &w, &[e8 as i64, n as i64, k as i64]);
        let (_d_x, t_x) = upload_bf16(&gpu, &x, &[m8 as i64, k as i64]);
        let (_d_off, t_off) = gpu.upload_i32(&offsets8, &[(e8 + 1) as i64]);
        let (d_y, t_y) = gpu.empty(&[m8 as i64, n as i64], DType::BF16);

        gpu.run(&op, no_attrs(), &[t_x, t_off, t_w], &[t_y]);
        let y = download_bf16(&gpu, &d_y, m8 * n);
        verify_active_outputs(&format!("e8 N={n} K={k}"), &y, &x, &w, &offsets8, n, k, max_x, max_w);
    }

    // E = 1 (single expert = plain GEMM).
    let m1 = 37usize;
    let offsets1 = vec![0i32, m1 as i32];
    for &(n, k) in &[(1024usize, 2048usize), (2048, 512)] {
        let (w, max_w) = gen_bf16(n * k, 8200 + n as u64, k);
        let (x, max_x) = gen_bf16(m1 * k, 8300 + k as u64, k);
        let (_d_w, t_w) = upload_bf16(&gpu, &w, &[1, n as i64, k as i64]);
        let (_d_x, t_x) = upload_bf16(&gpu, &x, &[m1 as i64, k as i64]);
        let (_d_off, t_off) = gpu.upload_i32(&offsets1, &[2]);
        let (d_y, t_y) = gpu.empty(&[m1 as i64, n as i64], DType::BF16);

        gpu.run(&op, no_attrs(), &[t_x, t_off, t_w], &[t_y]);
        let y = download_bf16(&gpu, &d_y, m1 * n);
        verify_active_outputs(&format!("e1 N={n} K={k}"), &y, &x, &w, &offsets1, n, k, max_x, max_w);
    }

    // M = 0 must launch nothing and succeed.
    {
        let (_d_x, t_x) = gpu.empty(&[0, 64], DType::BF16);
        let (_d_off, t_off) = gpu.upload_i32(&[0; 9], &[9]);
        let (_d_w, t_w) = gpu.empty(&[8, 64, 64], DType::BF16);
        let (_d_y, t_y) = gpu.empty(&[0, 64], DType::BF16);
        gpu.run(&op, no_attrs(), &[t_x, t_off, t_w], &[t_y]);
    }

    // N % 64 != 0 and K % 64 != 0 must return OI_ERR_UNSUPPORTED.
    {
        let inst = op.instantiate(0, no_attrs()).unwrap();
        for &(bad_n, bad_k) in &[(96i64, 64i64), (64i64, 96i64)] {
            let (_d_x, t_x) = gpu.empty(&[16, bad_k], DType::BF16);
            let (_d_off, t_off) = gpu.upload_i32(&[0, 8, 16], &[3]);
            let (_d_w, t_w) = gpu.empty(&[2, bad_n, bad_k], DType::BF16);
            let (_d_y, t_y) = gpu.empty(&[16, bad_n], DType::BF16);
            let mut outs = [t_y];
            let res = unsafe { inst.launch(&[t_x, t_off, t_w], &mut outs, None, &gpu.stream) };
            assert!(
                matches!(res, Err(OpError::Launch { code, .. }) if code == OI_ERR_UNSUPPORTED),
                "expected OI_ERR_UNSUPPORTED for N={bad_n} K={bad_k}, got {res:?}",
            );
        }
        gpu.stream.synchronize().unwrap();
    }
}

// 6. CUDA Graph capture once at M = 512, then replay after rewriting device offsets in place with
//    three very different routings; each replay must be bitwise equal to an eager launch.
#[test]
fn cuda_graph_replay_varying_offsets() {
    if !GRAPHS_RECORD_WORK {
        return;
    }

    let e = 256usize;
    let m = 512usize;
    let n = 1024usize;
    let k = 2048usize;
    let mut gpu = make_gpu(1152, 128);
    let op = moe_gemm_op(&mut gpu);
    let inst = op.instantiate(0, no_attrs()).unwrap();

    let (w, max_w) = gen_bf16(e * n * k, 9001, k);
    let (x, max_x) = gen_bf16(m * k, 9002, k);
    let init_offsets = random_offsets(e, m, 9003);

    let (_d_w, t_w) = upload_bf16(&gpu, &w, &[e as i64, n as i64, k as i64]);
    let (_d_x, t_x) = upload_bf16(&gpu, &x, &[m as i64, k as i64]);
    let (d_off, t_off) = gpu.upload_i32(&init_offsets, &[(e + 1) as i64]);
    let (d_y_graph, t_y_graph) = gpu.empty(&[m as i64, n as i64], DType::BF16);
    let (d_y_eager, t_y_eager) = gpu.empty(&[m as i64, n as i64], DType::BF16);

    gpu.stream.begin_capture().unwrap();
    {
        let mut outs = [t_y_graph];
        unsafe { inst.launch(&[t_x, t_off, t_w], &mut outs, None, &gpu.stream).unwrap() };
    }
    let graph = gpu.stream.end_capture().unwrap();

    // Three contrasting routings sharing the exact same captured graph and device offsets buffer.
    let spread = offsets_from_counts(0, &vec![2i32; e]);
    let mut all_in_one_counts = vec![0i32; e];
    all_in_one_counts[137] = m as i32;
    let all_in_one = offsets_from_counts(0, &all_in_one_counts);
    let alternating_counts: Vec<i32> = (0..e).map(|ex| if ex % 2 == 0 { 4 } else { 0 }).collect();
    let alternating = offsets_from_counts(0, &alternating_counts);

    let sentinel = vec![bf16::from_bits(0x7fc0); m * n];

    for (tag, offsets) in
        [("graph_spread", spread), ("graph_all_in_one", all_in_one), ("graph_alternating_empty", alternating)]
    {
        gpu.stream.synchronize().unwrap();
        overwrite_i32(&gpu, &d_off, &offsets);
        overwrite_bf16(&gpu, &d_y_graph, &sentinel);
        overwrite_bf16(&gpu, &d_y_eager, &sentinel);

        unsafe { graph.launch(&gpu.stream).unwrap() };
        gpu.stream.synchronize().unwrap();
        let got_graph = download_bf16(&gpu, &d_y_graph, m * n);

        {
            let mut outs = [t_y_eager];
            unsafe { inst.launch(&[t_x, t_off, t_w], &mut outs, None, &gpu.stream).unwrap() };
        }
        gpu.stream.synchronize().unwrap();
        let got_eager = download_bf16(&gpu, &d_y_eager, m * n);

        assert_bitwise_eq(tag, &got_graph, &got_eager);
        verify_active_outputs(tag, &got_graph, &x, &w, &offsets, n, k, max_x, max_w);
    }

    gpu.stream.synchronize().unwrap();
    drop(graph);
    drop(inst);
}

// 7. Rough timing report across M = 8, 512, 16384 for (N=1024, K=2048); print only, no assertion.
#[test]
fn timing_benchmark_print() {
    let e = 256usize;
    let n = 1024usize;
    let k = 2048usize;
    let iters = 20usize;

    let mut gpu = make_gpu(1280, 128);
    let op = moe_gemm_op(&mut gpu);
    let inst = op.instantiate(0, no_attrs()).unwrap();

    let (w, _) = gen_bf16(e * n * k, 9500, k);
    let (_d_w, t_w) = upload_bf16(&gpu, &w, &[e as i64, n as i64, k as i64]);

    let ev_start = Event::new(true).unwrap();
    let ev_end = Event::new(true).unwrap();

    for &m in &[8usize, 512, 16384] {
        let offsets = random_offsets(e, m, 9600 + m as u64);
        let (x, _) = gen_bf16(m * k, 9700 + m as u64, k);
        let (_d_x, t_x) = upload_bf16(&gpu, &x, &[m as i64, k as i64]);
        let (_d_off, t_off) = gpu.upload_i32(&offsets, &[(e + 1) as i64]);
        let (_d_y, t_y) = gpu.empty(&[m as i64, n as i64], DType::BF16);

        let mut outs = [t_y];
        for _ in 0..3 {
            unsafe { inst.launch(&[t_x, t_off, t_w], &mut outs, None, &gpu.stream).unwrap() };
        }
        gpu.stream.synchronize().unwrap();

        let wall_t0 = Instant::now();
        ev_start.record(&gpu.stream).unwrap();
        for _ in 0..iters {
            unsafe { inst.launch(&[t_x, t_off, t_w], &mut outs, None, &gpu.stream).unwrap() };
        }
        ev_end.record(&gpu.stream).unwrap();
        gpu.stream.synchronize().unwrap();
        let wall_ms = wall_t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
        let gpu_ms = Event::elapsed_ms(&ev_start, &ev_end).unwrap() as f64 / (iters as f64);
        let tflops = (2.0 * (m as f64) * (n as f64) * (k as f64)) / (gpu_ms * 1e9);

        println!("moe_gemm E={e} N={n} K={k} M={m:5}: gpu={gpu_ms:.4} ms, wall={wall_ms:.4} ms ({tflops:.2} TFLOPS)");
    }

    gpu.stream.synchronize().unwrap();
    drop(inst);
}
