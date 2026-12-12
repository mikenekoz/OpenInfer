//! GPU tests and f64 CPU reference for the in-graph sampler (`examples/qwen3_5/kernel/sample.cu`).
//!
//! Covers Random123 Philox4x32-10 KAT and GPU parity, greedy vs `argmax.cu`, well-separated and
//! random sampling across fast/radix/tile paths on V=64, 248320, 248321, chi-square goodness of
//! fit, ties/special values/3-pass low-mantissa paths, raw logprobs/top_logprobs, batch
//! invariance, inactive rows, and empty batches.
#![cfg(feature = "cuda")]

use std::cmp::Ordering;
use std::sync::Arc;

use openinfer_api::dtype::DType;
use openinfer_api::memory::DeviceRegion;
use openinfer_api::ops::{AttrScalar, AttrSchema, AttrType, AttrValue, TensorDesc};
use openinfer_core::ops::OpDef;

mod common;

use common::gpu::{no_attrs, values, values_in, Gpu};

const Q40_SCALE: f64 = (1u64 << 40) as f64;
const Q40_ONE: u64 = 1u64 << 40;
const TWO_POW_64: f64 = 18446744073709551616.0;

/// Per-row sampling parameters matching `sample.cu` input tensors 1..=8.
#[derive(Clone, Copy)]
struct RowCfg {
    temperature: f32,  // <= 0 selects greedy
    top_p: f32,        // < 1 enables nucleus filter
    top_k: i32,        // 1 selects greedy; <= 0 or >= V disables
    min_p: f32,        // > 0 enables min-p relative to max weight
    seed: i64,         // u64 bit pattern for Philox4x32-10 key
    seq_len: i32,      // u32 counter word c0 for Philox4x32-10
    sample_index: i32, // < 0 marks inactive row
    top_logprobs: i32, // -1: none; 0: chosen only; k > 0: also top k
}

impl RowCfg {
    fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
            seq_len: 0,
            sample_index: 0,
            top_logprobs: -1,
        }
    }

    fn inactive() -> Self {
        Self { sample_index: -1, ..Self::greedy() }
    }
}

/// Downloaded outputs of one `sample_f32` launch.
struct SampleOut {
    next_ids: Vec<i32>,
    logprobs: Vec<f32>,
    top_ids: Vec<i32>,
    top_values: Vec<f32>,
}

/// CPU reference result for one row, including diagnostic fields for boundary/chi-square checks.
struct CpuRowOut {
    next_id: i32,
    logprob: f32,
    top_ids: Vec<i32>,
    top_values: Vec<f32>,
    min_cdf_dist: f64, // minimum distance from u = r64 / 2^64 to any survivor CDF boundary
    probs: Vec<f64>,   // normalized Q.40 survivor distribution (empty if greedy/inactive/invalid)
}

// ---------- GPU launch helpers ----------

fn sample_op(gpu: &mut Gpu) -> Arc<OpDef> {
    gpu.op(
        "sample.cu",
        "sample_f32",
        &[DType::F32, DType::F32, DType::F32, DType::I32, DType::F32, DType::I64, DType::I32, DType::I32, DType::I32],
        &[DType::I32, DType::F32, DType::I32, DType::F32],
        AttrSchema::new([("top_n", AttrType::Scalar(AttrScalar::I32))]).unwrap(),
    )
}

fn argmax_op(gpu: &mut Gpu) -> Arc<OpDef> {
    gpu.op("argmax.cu", "argmax_f32", &[DType::F32], &[DType::I32], AttrSchema::empty())
}

fn upload_i64(gpu: &Gpu, vals: &[i64], shape: &[i64]) -> (DeviceRegion, TensorDesc) {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    gpu.upload_bytes(&bytes, shape, DType::I64)
}

fn run_sample_inner(
    gpu: &Gpu,
    op: &Arc<OpDef>,
    logits: &[f32],
    vocab: usize,
    cfgs: &[RowCfg],
    top_n: i32,
    fill_sentinels: bool,
) -> SampleOut {
    let b = cfgs.len();
    assert_eq!(logits.len(), b * vocab);
    let bi = b as i64;
    let vi = vocab as i64;
    let ni = top_n as i64;

    let temps: Vec<f32> = cfgs.iter().map(|c| c.temperature).collect();
    let top_ps: Vec<f32> = cfgs.iter().map(|c| c.top_p).collect();
    let top_ks: Vec<i32> = cfgs.iter().map(|c| c.top_k).collect();
    let min_ps: Vec<f32> = cfgs.iter().map(|c| c.min_p).collect();
    let seeds: Vec<i64> = cfgs.iter().map(|c| c.seed).collect();
    let seq_lens: Vec<i32> = cfgs.iter().map(|c| c.seq_len).collect();
    let sample_indices: Vec<i32> = cfgs.iter().map(|c| c.sample_index).collect();
    let top_lps: Vec<i32> = cfgs.iter().map(|c| c.top_logprobs).collect();

    let (_d_logits, t_logits) = gpu.upload::<f32>(logits, &[bi, vi]);
    let (_d_temp, t_temp) = gpu.upload::<f32>(&temps, &[bi]);
    let (_d_top_p, t_top_p) = gpu.upload::<f32>(&top_ps, &[bi]);
    let (_d_top_k, t_top_k) = gpu.upload_i32(&top_ks, &[bi]);
    let (_d_min_p, t_min_p) = gpu.upload::<f32>(&min_ps, &[bi]);
    let (_d_seed, t_seed) = upload_i64(gpu, &seeds, &[bi]);
    let (_d_seq, t_seq) = gpu.upload_i32(&seq_lens, &[bi]);
    let (_d_sidx, t_sidx) = gpu.upload_i32(&sample_indices, &[bi]);
    let (_d_tlp, t_tlp) = gpu.upload_i32(&top_lps, &[bi]);

    let top_len = b * (top_n as usize);
    let (d_next, t_next) =
        if fill_sentinels && b > 0 { gpu.upload_i32(&vec![777i32; b], &[bi]) } else { gpu.empty(&[bi], DType::I32) };
    let (d_lp, t_lp) = if fill_sentinels && b > 0 {
        gpu.upload::<f32>(&vec![99.5f32; b], &[bi])
    } else {
        gpu.empty(&[bi], DType::F32)
    };
    let (d_tids, t_tids) = if fill_sentinels && top_len > 0 {
        gpu.upload_i32(&vec![888i32; top_len], &[bi, ni])
    } else {
        gpu.empty(&[bi, ni], DType::I32)
    };
    let (d_tvals, t_tvals) = if fill_sentinels && top_len > 0 {
        gpu.upload::<f32>(&vec![-42.25f32; top_len], &[bi, ni])
    } else {
        gpu.empty(&[bi, ni], DType::F32)
    };

    gpu.run(
        op,
        [("top_n", AttrValue::Int(top_n as i64))],
        &[t_logits, t_temp, t_top_p, t_top_k, t_min_p, t_seed, t_seq, t_sidx, t_tlp],
        &[t_next, t_lp, t_tids, t_tvals],
    );

    SampleOut {
        next_ids: if b == 0 { Vec::new() } else { gpu.download::<i32>(&d_next, b) },
        logprobs: if b == 0 { Vec::new() } else { gpu.download::<f32>(&d_lp, b) },
        top_ids: if top_len == 0 { Vec::new() } else { gpu.download::<i32>(&d_tids, top_len) },
        top_values: if top_len == 0 { Vec::new() } else { gpu.download::<f32>(&d_tvals, top_len) },
    }
}

fn run_sample(gpu: &Gpu, op: &Arc<OpDef>, logits: &[f32], vocab: usize, cfgs: &[RowCfg], top_n: i32) -> SampleOut {
    run_sample_inner(gpu, op, logits, vocab, cfgs, top_n, false)
}

// ---------- CPU reference (f64 + Random123 Philox4x32-10 + Q.40 draw) ----------

fn philox4x32_10(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    for _ in 0..10 {
        let p0 = (M0 as u64) * (c[0] as u64);
        let p1 = (M1 as u64) * (c[2] as u64);
        let lo0 = p0 as u32;
        let hi0 = (p0 >> 32) as u32;
        let lo1 = p1 as u32;
        let hi1 = (p1 >> 32) as u32;
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
        k[0] = k[0].wrapping_add(W0);
        k[1] = k[1].wrapping_add(W1);
    }
    c
}

fn philox_u64(seed: i64, seq_len: i32) -> u64 {
    let bits = seed as u64;
    let k = [bits as u32, (bits >> 32) as u32];
    let r = philox4x32_10([seq_len as u32, 0, 0, 0], k);
    ((r[1] as u64) << 32) | (r[0] as u64)
}

fn sanitize(x: f32) -> f32 {
    if x.is_nan() {
        f32::NEG_INFINITY
    } else if x == 0.0 {
        0.0f32
    } else {
        x
    }
}

fn cmp_desc_logit_asc_id(a: &(f32, usize), b: &(f32, usize)) -> Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

fn w_to_q40(w: f64) -> u64 {
    if w.is_nan() || w <= 0.0 {
        0
    } else if w >= 1.0 {
        Q40_ONE
    } else {
        (w * Q40_SCALE) as u64
    }
}

fn compute_weight(val: f32, max_val: f32, temp: f64) -> f64 {
    if max_val == f32::INFINITY {
        if val == f32::INFINITY {
            1.0
        } else {
            0.0
        }
    } else if val == f32::NEG_INFINITY {
        0.0
    } else if val == max_val {
        1.0
    } else {
        let w = (((val as f64) - (max_val as f64)) / temp).exp();
        if w.is_nan() || w <= 0.0 {
            0.0
        } else if w > 1.0 {
            1.0
        } else {
            w
        }
    }
}

fn raw_log_softmax(sanitized: &[f32]) -> Option<Vec<f32>> {
    let mut max_v = f32::NEG_INFINITY;
    let mut inf_count = 0usize;
    for &x in sanitized {
        if x == f32::INFINITY {
            inf_count += 1;
        }
        if x > max_v {
            max_v = x;
        }
    }
    if max_v == f32::NEG_INFINITY {
        return None;
    }
    if inf_count > 0 {
        let lp_inf = if inf_count == 1 { 0.0f32 } else { -(inf_count as f64).ln() as f32 };
        return Some(sanitized.iter().map(|&x| if x == f32::INFINITY { lp_inf } else { f32::NEG_INFINITY }).collect());
    }
    let m = max_v as f64;
    let sum: f64 = sanitized.iter().map(|&x| if x == f32::NEG_INFINITY { 0.0 } else { ((x as f64) - m).exp() }).sum();
    let log_sum = sum.ln();
    Some(
        sanitized
            .iter()
            .map(
                |&x| {
                    if x == f32::NEG_INFINITY {
                        f32::NEG_INFINITY
                    } else {
                        (((x as f64) - m) - log_sum).min(0.0) as f32
                    }
                },
            )
            .collect(),
    )
}

/// Exact f64 CPU reference for one row matching the op contract.
fn sample_row_ref(row: &[f32], cfg: RowCfg, top_n: usize, need_probs: bool) -> CpuRowOut {
    let mut top_ids = vec![-1i32; top_n];
    let mut top_values = vec![0.0f32; top_n];

    if cfg.sample_index < 0 {
        return CpuRowOut { next_id: 0, logprob: 0.0, top_ids, top_values, min_cdf_dist: 1.0, probs: Vec::new() };
    }

    let v = row.len();
    let sanitized: Vec<f32> = row.iter().map(|&x| sanitize(x)).collect();
    let mut ranked: Vec<(f32, usize)> = sanitized.iter().enumerate().map(|(i, &val)| (val, i)).collect();
    ranked.sort_by(cmp_desc_logit_asc_id);

    let (max_val, argmax_id) = ranked[0];
    if max_val == f32::NEG_INFINITY {
        return CpuRowOut { next_id: -1, logprob: 0.0, top_ids, top_values, min_cdf_dist: 1.0, probs: Vec::new() };
    }

    let raw_lps = if cfg.top_logprobs >= 0 { raw_log_softmax(&sanitized) } else { None };
    let k_lp = if cfg.top_logprobs > 0 { (cfg.top_logprobs as usize).min(top_n).min(v) } else { 0 };
    if let Some(ref lps) = raw_lps {
        for j in 0..k_lp {
            let id = ranked[j].1;
            top_ids[j] = id as i32;
            top_values[j] = lps[id];
        }
    }

    let is_greedy = cfg.temperature <= 0.0 || cfg.top_k == 1;
    if is_greedy {
        let lp = raw_lps.as_ref().map_or(0.0, |lps| lps[argmax_id]);
        return CpuRowOut {
            next_id: argmax_id as i32,
            logprob: lp,
            top_ids,
            top_values,
            min_cdf_dist: 1.0,
            probs: Vec::new(),
        };
    }

    let temp = cfg.temperature as f64;
    let k_keep = if cfg.top_k > 0 && (cfg.top_k as usize) < v { cfg.top_k as usize } else { v };
    let mut surv: Vec<(usize, f64)> =
        ranked[..k_keep].iter().map(|&(val, id)| (id, compute_weight(val, max_val, temp))).collect();

    if cfg.top_p < 1.0 {
        if cfg.top_p <= 0.0 {
            surv.truncate(1);
        } else {
            let total_w: f64 = surv.iter().map(|&(_, w)| w).sum();
            let thresh = (cfg.top_p as f64) * total_w;
            let mut cum = 0.0f64;
            let mut keep = 1usize;
            for (idx, &(_, w)) in surv.iter().enumerate() {
                cum += w;
                keep = idx + 1;
                if cum >= thresh {
                    break;
                }
            }
            surv.truncate(keep);
        }
    }

    if cfg.min_p > 0.0 {
        let eff_min_p = (cfg.min_p as f64).min(1.0);
        surv.retain(|&(_, w)| w >= eff_min_p);
    }

    surv.sort_by_key(|&(id, _)| id);
    let q_surv: Vec<(usize, u64)> = surv.iter().map(|&(id, w)| (id, w_to_q40(w))).collect();
    let total_q: u64 = q_surv.iter().map(|&(_, q)| q).sum();

    let mut probs = Vec::new();
    if need_probs {
        probs = vec![0.0f64; v];
        if total_q > 0 {
            for &(id, q) in &q_surv {
                probs[id] = (q as f64) / (total_q as f64);
            }
        } else {
            probs[argmax_id] = 1.0;
        }
    }

    let (chosen_id, min_cdf_dist) = if total_q == 0 {
        (argmax_id, 1.0)
    } else {
        let r64 = philox_u64(cfg.seed, cfg.seq_len);
        let target = (((r64 as u128) * (total_q as u128)) >> 64) as u64;
        let u = (r64 as f64) / TWO_POW_64;
        let mut cum = 0u64;
        let mut chosen = argmax_id;
        let mut picked = false;
        let mut min_dist = 1.0f64;
        for &(id, q) in &q_surv {
            cum += q;
            if q > 0 {
                let boundary = (cum as f64) / (total_q as f64);
                min_dist = min_dist.min((u - boundary).abs());
            }
            if !picked && cum > target {
                chosen = id;
                picked = true;
            }
        }
        (chosen, min_dist)
    };

    let lp = raw_lps.as_ref().map_or(0.0, |lps| lps[chosen_id]);
    CpuRowOut { next_id: chosen_id as i32, logprob: lp, top_ids, top_values, min_cdf_dist, probs }
}

fn well_separated_row(vocab: usize, offset: usize) -> Vec<f32> {
    let mut row = vec![-50.0f32; vocab];
    let n_active = vocab.min(30);
    let stride = if vocab >= 4096 { 4099 } else { 7 };
    let mut pos = offset % vocab;
    let mut placed = 0usize;
    while placed < n_active {
        if row[pos] == -50.0 {
            row[pos] = 10.0 - 0.5 * (placed as f32);
            placed += 1;
        }
        pos = (pos + stride) % vocab;
    }
    row
}

fn assert_lp_close(what: &str, got: f32, want: f32) {
    assert!(!got.is_nan() && got != f32::INFINITY, "{what}: illegal non-finite got={got}");
    if want.is_infinite() && want.is_sign_negative() {
        assert!(got.is_infinite() && got.is_sign_negative(), "{what}: got={got} want=-inf");
    } else {
        assert!((got - want).abs() <= 1e-5, "{what}: got={got} want={want}");
    }
}

// ---------- Tests ----------

#[test]
fn philox_kat_and_cuda_match() {
    assert_eq!(philox4x32_10([0, 0, 0, 0], [0, 0]), [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);
    assert_eq!(philox4x32_10([0xffff_ffff; 4], [0xffff_ffff; 2]), [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]);
    assert_eq!(
        philox4x32_10([0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344], [0xa409_3822, 0x299f_31d0]),
        [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
    );

    let mut gpu = Gpu::new();
    let op = sample_op(&mut gpu);

    let test_seeds: Vec<(i64, i32)> = (0..512)
        .map(|i| match i {
            0 => (0i64, 0i32),
            1 => (-1i64, -1i32),
            2 => (0x299f_31d0_a409_3822u64 as i64, 0x243f_6a88u32 as i32),
            3 => (i64::MIN, i32::MAX),
            _ => ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as i64, ((i as u32).wrapping_mul(2654435761)) as i32),
        })
        .collect();

    // V=2 equal logits reveals MSB of r64; V=256 equal logits reveals top 8 bits of r64.
    for &vocab in &[2usize, 256] {
        let b = test_seeds.len();
        let logits = vec![0.0f32; b * vocab];
        let cfgs: Vec<RowCfg> = test_seeds
            .iter()
            .map(|&(seed, seq_len)| RowCfg {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                seed,
                seq_len,
                sample_index: 0,
                top_logprobs: -1,
            })
            .collect();
        let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, 0);
        for (i, &cfg) in cfgs.iter().enumerate() {
            let r64 = philox_u64(cfg.seed, cfg.seq_len);
            let want = if vocab == 2 { (r64 >> 63) as i32 } else { (r64 >> 56) as i32 };
            assert_eq!(out.next_ids[i], want, "Philox V={vocab} row {i}");
        }
    }

    // V=17 non-uniform logits exercises all 64 bits of r64 through umul64hi.
    let vocab = 17usize;
    let base_row: Vec<f32> = (0..vocab).map(|j| -0.17 * (j as f32)).collect();
    let b = 256usize;
    let mut logits = Vec::with_capacity(b * vocab);
    let mut cfgs = Vec::with_capacity(b);
    for &(seed, seq_len) in &test_seeds[..b] {
        logits.extend_from_slice(&base_row);
        cfgs.push(RowCfg {
            temperature: 0.85,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed,
            seq_len,
            sample_index: 0,
            top_logprobs: -1,
        });
    }
    let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, 0);
    for i in 0..b {
        let cpu = sample_row_ref(&base_row, cfgs[i], 0, false);
        assert_eq!(out.next_ids[i], cpu.next_id, "Philox V=17 row {i}");
    }
}

#[test]
fn greedy_matches_argmax() {
    let mut gpu = Gpu::new();
    let s_op = sample_op(&mut gpu);
    let a_op = argmax_op(&mut gpu);

    for &(vocab, n_rows) in &[(248_320usize, 6usize), (5usize, 8usize), (248_321usize, 4usize)] {
        let mut logits = values::<f32>(n_rows * vocab, 100 + vocab as u64);
        // Inject explicit max ties and -0.0 / +0.0 ties.
        logits[vocab - 1] = 10.0;
        logits[vocab / 2] = 10.0;
        if n_rows >= 2 {
            let r1 = &mut logits[vocab..2 * vocab];
            for x in r1.iter_mut() {
                *x = -5.0;
            }
            r1[vocab - 1] = 0.0;
            r1[1] = -0.0;
        }

        let (_dl, tl) = gpu.upload::<f32>(&logits, &[n_rows as i64, vocab as i64]);
        let (da, ta) = gpu.empty(&[n_rows as i64], DType::I32);
        gpu.run(&a_op, no_attrs(), &[tl], &[ta]);
        let want = gpu.download::<i32>(&da, n_rows);

        let cfgs: Vec<RowCfg> =
            (0..n_rows)
                .map(|r| {
                    if r % 2 == 0 {
                        RowCfg::greedy()
                    } else {
                        RowCfg { temperature: 0.9, top_k: 1, ..RowCfg::greedy() }
                    }
                })
                .collect();
        let out = run_sample(&gpu, &s_op, &logits, vocab, &cfgs, 0);
        assert_eq!(out.next_ids, want, "greedy vs argmax mismatch on V={vocab}");
    }
}

#[test]
fn sampling_matches_cpu_ref_v64_and_v248320() {
    let mut gpu = Gpu::new();
    let op = sample_op(&mut gpu);

    // Well-separated rows: exact equality on V=64, V=248320, and V=248321 (non-multiple of 4).
    for &vocab in &[64usize, 248_320, 248_321] {
        let mut cfgs = vec![
            RowCfg {
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                seed: 11,
                seq_len: 3,
                sample_index: 0,
                top_logprobs: 0,
            },
            RowCfg {
                temperature: 0.8,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                seed: 22,
                seq_len: 7,
                sample_index: 1,
                top_logprobs: -1,
            },
            RowCfg {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 0,
                min_p: 0.0,
                seed: 33,
                seq_len: 13,
                sample_index: 2,
                top_logprobs: 0,
            },
            RowCfg {
                temperature: 0.8,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.1,
                seed: 44,
                seq_len: 19,
                sample_index: 3,
                top_logprobs: -1,
            },
            RowCfg {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 50,
                min_p: 0.05,
                seed: 55,
                seq_len: 29,
                sample_index: 4,
                top_logprobs: 5,
            },
        ];
        if vocab > 4096 {
            cfgs.push(RowCfg {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 3000,
                min_p: 0.0,
                seed: 66,
                seq_len: 41,
                sample_index: 5,
                top_logprobs: 5,
            });
        }
        let mut logits = Vec::with_capacity(cfgs.len() * vocab);
        for (i, _) in cfgs.iter().enumerate() {
            logits.extend_from_slice(&well_separated_row(vocab, i * 131 + 17));
        }
        let top_n = 5;
        let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, top_n);
        for (i, &cfg) in cfgs.iter().enumerate() {
            let row = &logits[i * vocab..(i + 1) * vocab];
            let cpu = sample_row_ref(row, cfg, top_n as usize, false);
            assert_eq!(out.next_ids[i], cpu.next_id, "well-separated V={vocab} row {i}");
            if cfg.top_logprobs >= 0 {
                assert_lp_close(&format!("V={vocab} row {i} lp"), out.logprobs[i], cpu.logprob);
            }
        }
    }

    // Random logits on V=64 (16 rows) and V=248320 (8 rows): equal unless u is within 1e-6 of a CDF boundary.
    for &(vocab, n_rows) in &[(64usize, 16usize), (248_320usize, 8usize)] {
        let logits = values_in::<f32>(n_rows * vocab, 900 + vocab as u64, -8.0, 8.0);
        let modes = [
            (0.6f32, 0.95f32, 20i32, 0.0f32),
            (0.9, 1.0, 0, 0.0),
            (0.8, 0.9, 0, 0.0),
            (0.85, 1.0, 0, 0.08),
            (0.75, 0.92, 40, 0.03),
        ];
        let cfgs: Vec<RowCfg> = (0..n_rows)
            .map(|r| {
                let (t, p, k, mp) = modes[r % modes.len()];
                RowCfg {
                    temperature: t,
                    top_p: p,
                    top_k: k,
                    min_p: mp,
                    seed: (1000 + r as i64) * 7919,
                    seq_len: (r as i32) * 11 + 5,
                    sample_index: r as i32,
                    top_logprobs: -1,
                }
            })
            .collect();
        let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, 0);
        let mut checked = 0usize;
        for (i, &cfg) in cfgs.iter().enumerate() {
            let row = &logits[i * vocab..(i + 1) * vocab];
            let cpu = sample_row_ref(row, cfg, 0, false);
            if cpu.min_cdf_dist < 1e-6 {
                continue;
            }
            checked += 1;
            assert_eq!(out.next_ids[i], cpu.next_id, "random V={vocab} row {i}");
        }
        assert!(checked >= n_rows / 2, "too many rows skipped near CDF boundary on V={vocab}");
    }
}

#[test]
fn chi_square_distribution() {
    let mut gpu = Gpu::new();
    let op = sample_op(&mut gpu);

    let vocab = 32usize;
    let n_draws = 50_000usize;
    let mut row = vec![0.0f32; vocab];
    for rank in 0..vocab {
        let id = (rank * 7 + 5) % vocab;
        row[id] = -0.1 * (rank as f32);
    }

    let base_cfg = RowCfg {
        temperature: 0.7,
        top_p: 0.8,
        top_k: 10,
        min_p: 0.0,
        seed: 0,
        seq_len: 0,
        sample_index: 0,
        top_logprobs: -1,
    };
    let cpu = sample_row_ref(&row, base_cfg, 0, true);
    let mut logits = Vec::with_capacity(n_draws * vocab);
    let mut cfgs = Vec::with_capacity(n_draws);
    for i in 0..n_draws {
        logits.extend_from_slice(&row);
        cfgs.push(RowCfg { seed: (i / 100) as i64 + 12345, seq_len: (i % 100) as i32, ..base_cfg });
    }

    let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, 0);
    let mut counts = vec![0usize; vocab];
    for &id in &out.next_ids {
        assert!(id >= 0 && (id as usize) < vocab);
        counts[id as usize] += 1;
    }

    let mut chi2 = 0.0f64;
    let mut survivors = 0usize;
    for tok in 0..vocab {
        if cpu.probs[tok] == 0.0 {
            assert_eq!(counts[tok], 0, "dropped token {tok} was sampled {} times", counts[tok]);
        } else {
            survivors += 1;
            let expected = (n_draws as f64) * cpu.probs[tok];
            let diff = (counts[tok] as f64) - expected;
            chi2 += (diff * diff) / expected;
        }
    }
    assert!(survivors >= 5, "expected at least 5 survivors, got {survivors}");
    let df = (survivors - 1) as f64;
    let crit = df + 6.0 * (2.0 * df).sqrt() + 10.0;
    assert!(chi2 < crit, "chi2={chi2:.2} exceeded crit={crit:.2} (df={df})");
}

#[test]
fn ties_special_values_and_3pass_path() {
    let mut gpu = Gpu::new();
    let op = sample_op(&mut gpu);

    // 1. All-equal row (V=5000 > K_SMEM): greedy -> 0, k=20 -> only 0..19, top_logprobs 20 -> 0..19 and -ln(V).
    {
        let vocab = 5000usize;
        let top_n = 20i32;
        let mut cfgs = Vec::new();
        cfgs.push(RowCfg { top_logprobs: 20, ..RowCfg::greedy() });
        for s in 0..16 {
            cfgs.push(RowCfg {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 20,
                min_p: 0.0,
                seed: 700 + s,
                seq_len: s as i32,
                sample_index: 0,
                top_logprobs: -1,
            });
        }
        let logits = vec![1.25f32; cfgs.len() * vocab];
        let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, top_n);
        assert_eq!(out.next_ids[0], 0);
        let want_lp = -(vocab as f64).ln() as f32;
        assert_lp_close("all-equal greedy lp", out.logprobs[0], want_lp);
        for j in 0..20 {
            assert_eq!(out.top_ids[j], j as i32);
            assert_lp_close(&format!("all-equal top[{j}]"), out.top_values[j], want_lp);
        }
        for i in 1..cfgs.len() {
            assert!((0..20).contains(&out.next_ids[i]), "k=20 drew {}", out.next_ids[i]);
            let cpu = sample_row_ref(&logits[0..vocab], cfgs[i], 0, false);
            assert_eq!(out.next_ids[i], cpu.next_id, "all-equal k=20 row {i}");
        }
    }

    // 2. 5000 logits differing only in low mantissa bits (forces 3-pass count/mass radix + id threshold).
    {
        let vocab = 6000usize;
        let top_n = 12i32;
        let mut row_distinct = vec![-10.0f32; vocab];
        for r in 0..5000usize {
            let idx = (r * 997 + 13) % 5000;
            row_distinct[idx] = f32::from_bits(0x4000_0000u32 + r as u32);
        }
        let mut row_tied_low = vec![-10.0f32; vocab];
        for (r, x) in row_tied_low.iter_mut().take(5000).enumerate() {
            *x = f32::from_bits(0x4000_0000u32 + (r % 1000) as u32);
        }

        let mut logits = Vec::with_capacity(3 * vocab);
        logits.extend_from_slice(&row_distinct);
        logits.extend_from_slice(&row_tied_low);
        logits.extend_from_slice(&row_tied_low);

        let cfgs = vec![
            RowCfg {
                temperature: 0.6,
                top_p: 0.92,
                top_k: 20,
                min_p: 0.0,
                seed: 314,
                seq_len: 1,
                sample_index: 0,
                top_logprobs: 10,
            },
            RowCfg {
                temperature: 0.8,
                top_p: 1.0,
                top_k: 17,
                min_p: 0.0,
                seed: 271,
                seq_len: 2,
                sample_index: 1,
                top_logprobs: 12,
            },
            RowCfg {
                temperature: 0.8,
                top_p: 0.4307,
                top_k: 0,
                min_p: 0.0,
                seed: 161,
                seq_len: 3,
                sample_index: 2,
                top_logprobs: 0,
            },
        ];
        let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, top_n);
        for (i, &cfg) in cfgs.iter().enumerate() {
            let row = &logits[i * vocab..(i + 1) * vocab];
            let cpu = sample_row_ref(row, cfg, top_n as usize, false);
            assert_eq!(out.next_ids[i], cpu.next_id, "3-pass row {i}");
            assert_lp_close(&format!("3-pass row {i} lp"), out.logprobs[i], cpu.logprob);
            let base = i * (top_n as usize);
            assert_eq!(&out.top_ids[base..base + top_n as usize], &cpu.top_ids[..], "3-pass row {i} top_ids");
            for j in 0..top_n as usize {
                assert_lp_close(&format!("3-pass row {i} top[{j}]"), out.top_values[base + j], cpu.top_values[j]);
            }
        }
    }

    // 3. -0.0 vs +0.0 tie, NaN, -inf, all -inf, all NaN, +inf, multiple +inf, and T = 1e-6.
    {
        let vocab = 32usize;
        let top_n = 4i32;
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut cfgs: Vec<RowCfg> = Vec::new();

        // Row 0: -0.0 at 3, +0.0 at 7
        let mut r0 = vec![-10.0f32; vocab];
        r0[3] = -0.0;
        r0[7] = 0.0;
        rows.push(r0);
        cfgs.push(RowCfg { top_logprobs: 2, ..RowCfg::greedy() });

        // Row 1: mixed NaN, -inf, and finite
        let mut r1 = vec![f32::NAN; vocab];
        r1[4] = f32::NEG_INFINITY;
        r1[11] = -3.0;
        r1[25] = -1.5;
        rows.push(r1);
        cfgs.push(RowCfg {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 9,
            seq_len: 2,
            sample_index: 0,
            top_logprobs: 4,
        });

        // Row 2: all -inf
        rows.push(vec![f32::NEG_INFINITY; vocab]);
        cfgs.push(RowCfg {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 5,
            min_p: 0.0,
            seed: 1,
            seq_len: 1,
            sample_index: 0,
            top_logprobs: 4,
        });

        // Row 3: all NaN / -inf mix
        let mut r3 = vec![f32::NAN; vocab];
        r3[0] = f32::NEG_INFINITY;
        rows.push(r3);
        cfgs.push(RowCfg { top_logprobs: 4, ..RowCfg::greedy() });

        // Row 4: single +inf
        let mut r4 = vec![1.0f32; vocab];
        r4[19] = f32::INFINITY;
        rows.push(r4);
        cfgs.push(RowCfg {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.1,
            seed: 5,
            seq_len: 3,
            sample_index: 0,
            top_logprobs: 4,
        });

        // Row 5: three +inf entries
        let mut r5 = vec![2.0f32; vocab];
        r5[2] = f32::INFINITY;
        r5[9] = f32::INFINITY;
        r5[27] = f32::INFINITY;
        rows.push(r5);
        cfgs.push(RowCfg {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            min_p: 0.0,
            seed: 77,
            seq_len: 8,
            sample_index: 0,
            top_logprobs: 4,
        });

        // Row 6: T = 1e-6 with distinct max
        let mut r6 = vec![0.0f32; vocab];
        r6[14] = 3.5;
        r6[22] = 3.0;
        rows.push(r6);
        cfgs.push(RowCfg {
            temperature: 1e-6,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 88,
            seq_len: 4,
            sample_index: 0,
            top_logprobs: 2,
        });

        // Row 7: T = 1e-6 with tied max at 5 and 18
        let mut r7 = vec![-2.0f32; vocab];
        r7[5] = 4.0;
        r7[18] = 4.0;
        rows.push(r7);
        cfgs.push(RowCfg {
            temperature: 1e-6,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 99,
            seq_len: 6,
            sample_index: 0,
            top_logprobs: 2,
        });

        let logits: Vec<f32> = rows.iter().flatten().copied().collect();
        let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, top_n);
        for (i, (&cfg, row)) in cfgs.iter().zip(&rows).enumerate() {
            let cpu = sample_row_ref(row, cfg, top_n as usize, false);
            assert_eq!(out.next_ids[i], cpu.next_id, "special row {i}");
            assert_lp_close(&format!("special row {i} lp"), out.logprobs[i], cpu.logprob);
            let base = i * (top_n as usize);
            assert_eq!(&out.top_ids[base..base + top_n as usize], &cpu.top_ids[..], "special row {i} top_ids");
            for j in 0..top_n as usize {
                assert_lp_close(&format!("special row {i} top[{j}]"), out.top_values[base + j], cpu.top_values[j]);
            }
        }
        assert_eq!(out.next_ids[0], 3);
        assert_eq!(&out.top_ids[0..2], &[3, 7]);
        assert_eq!(out.next_ids[2], -1);
        assert_eq!(out.next_ids[3], -1);
        assert_eq!(out.next_ids[4], 19);
        assert!(matches!(out.next_ids[5], 2 | 9 | 27));
        assert_eq!(out.next_ids[6], 14);
        assert!(matches!(out.next_ids[7], 5 | 18));
    }
}

#[test]
fn logprobs_and_top_logprobs() {
    let mut gpu = Gpu::new();
    let op = sample_op(&mut gpu);

    // V=248320 with top_n=20 covering top_logprobs = -1, 0, 5, 20 across greedy and sampling paths.
    {
        let vocab = 248_320usize;
        let top_n = 20i32;
        let cfgs = vec![
            RowCfg { top_logprobs: -1, ..RowCfg::greedy() },
            RowCfg { top_logprobs: 0, ..RowCfg::greedy() },
            RowCfg { top_logprobs: 5, ..RowCfg::greedy() },
            RowCfg {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.0,
                seed: 42,
                seq_len: 1,
                sample_index: 0,
                top_logprobs: 20,
            },
            RowCfg {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 0,
                min_p: 0.0,
                seed: 43,
                seq_len: 2,
                sample_index: 1,
                top_logprobs: 20,
            },
        ];
        let mut logits = Vec::with_capacity(cfgs.len() * vocab);
        for i in 0..cfgs.len() {
            let mut row = well_separated_row(vocab, i * 97 + 11);
            // Insert ties among top logits to verify ascending id tie-break.
            row[100] = 9.5;
            row[5000] = 9.5;
            row[240_000] = 9.5;
            logits.extend_from_slice(&row);
        }
        let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, top_n);
        for (i, &cfg) in cfgs.iter().enumerate() {
            let row = &logits[i * vocab..(i + 1) * vocab];
            let cpu = sample_row_ref(row, cfg, top_n as usize, false);
            assert_eq!(out.next_ids[i], cpu.next_id, "lp V=248320 row {i}");
            assert_lp_close(&format!("lp V=248320 row {i}"), out.logprobs[i], cpu.logprob);
            let base = i * (top_n as usize);
            let tids = &out.top_ids[base..base + top_n as usize];
            let tvals = &out.top_values[base..base + top_n as usize];
            assert_eq!(tids, &cpu.top_ids[..], "top_ids V=248320 row {i}");
            for j in 0..top_n as usize {
                assert_lp_close(&format!("top_vals V=248320 row {i} slot {j}"), tvals[j], cpu.top_values[j]);
            }
            let k = cfg.top_logprobs.max(0) as usize;
            for j in 1..k {
                assert!(tvals[j - 1] >= tvals[j], "top_values not sorted on row {i}");
                if tvals[j - 1] == tvals[j] && row[tids[j - 1] as usize] == row[tids[j] as usize] {
                    assert!(tids[j - 1] < tids[j], "ties not ascending id on row {i}");
                }
            }
            for j in k..top_n as usize {
                assert_eq!(tids[j], -1);
                assert_eq!(tvals[j].to_bits(), 0.0f32.to_bits());
            }
        }
    }

    // V=5 with top_n=10 and top_logprobs=8 (clamps to V=5, pads 5..10 with -1 / 0).
    {
        let vocab = 5usize;
        let top_n = 10i32;
        let logits = vec![1.0f32, 2.0, 2.0, -1.0, 0.5];
        let cfgs = vec![RowCfg { top_logprobs: 8, ..RowCfg::greedy() }];
        let out = run_sample(&gpu, &op, &logits, vocab, &cfgs, top_n);
        let cpu = sample_row_ref(&logits, cfgs[0], top_n as usize, false);
        assert_eq!(out.next_ids[0], 1);
        assert_eq!(out.top_ids, cpu.top_ids);
        for j in 0..top_n as usize {
            assert_lp_close(&format!("V=5 slot {j}"), out.top_values[j], cpu.top_values[j]);
        }
        assert_eq!(&out.top_ids[5..10], &[-1; 5]);
    }
}

#[test]
fn batch_invariance_and_inactive_rows() {
    let mut gpu = Gpu::new();
    let op = sample_op(&mut gpu);

    // 1. B=1 vs B=32 (at index 7 and index 19) on V=248320 with mixed rows and inactive rows.
    {
        let vocab = 248_320usize;
        let top_n = 10i32;
        let target_row_a = values::<f32>(vocab, 4242);
        let target_cfg_a = RowCfg {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.02,
            seed: 0x1234_5678_9abc_def0u64 as i64,
            seq_len: 17,
            sample_index: 7,
            top_logprobs: 10,
        };
        let target_row_b = values::<f32>(vocab, 7373);
        let target_cfg_b = RowCfg {
            temperature: 0.85,
            top_p: 0.9,
            top_k: 0,
            min_p: 0.0,
            seed: -987654321i64,
            seq_len: 42,
            sample_index: 19,
            top_logprobs: 10,
        };

        let solo_a = run_sample(&gpu, &op, &target_row_a, vocab, &[target_cfg_a], top_n);
        let solo_b = run_sample(&gpu, &op, &target_row_b, vocab, &[target_cfg_b], top_n);

        let b = 32usize;
        let mut batch_logits = Vec::with_capacity(b * vocab);
        let mut batch_cfgs = Vec::with_capacity(b);
        let inactive_slots = [0usize, 3, 15, 31];
        for r in 0..b {
            if r == 7 {
                batch_logits.extend_from_slice(&target_row_a);
                batch_cfgs.push(target_cfg_a);
            } else if r == 19 {
                batch_logits.extend_from_slice(&target_row_b);
                batch_cfgs.push(target_cfg_b);
            } else if inactive_slots.contains(&r) {
                batch_logits.extend(std::iter::repeat_n(f32::NAN, vocab));
                batch_cfgs.push(RowCfg::inactive());
            } else if r == 12 {
                batch_logits.extend(std::iter::repeat_n(f32::NEG_INFINITY, vocab));
                batch_cfgs.push(RowCfg { top_logprobs: 5, ..RowCfg::greedy() });
            } else {
                batch_logits.extend_from_slice(&values::<f32>(vocab, 500 + r as u64));
                let cfg = match r % 4 {
                    0 => RowCfg { top_logprobs: -1, ..RowCfg::greedy() },
                    1 => RowCfg {
                        temperature: 0.6,
                        top_p: 0.9,
                        top_k: 40,
                        min_p: 0.0,
                        seed: r as i64,
                        seq_len: r as i32,
                        sample_index: r as i32,
                        top_logprobs: 0,
                    },
                    2 => RowCfg {
                        temperature: 0.9,
                        top_p: 1.0,
                        top_k: 0,
                        min_p: 0.05,
                        seed: r as i64 + 99,
                        seq_len: 3,
                        sample_index: r as i32,
                        top_logprobs: 5,
                    },
                    _ => RowCfg { top_logprobs: 10, ..RowCfg::greedy() },
                };
                batch_cfgs.push(cfg);
            }
        }

        let batch = run_sample_inner(&gpu, &op, &batch_logits, vocab, &batch_cfgs, top_n, true);
        let tn = top_n as usize;

        for (idx, solo) in [(7usize, &solo_a), (19usize, &solo_b)] {
            assert_eq!(batch.next_ids[idx], solo.next_ids[0], "batch invariance next_id row {idx}");
            assert_eq!(batch.logprobs[idx].to_bits(), solo.logprobs[0].to_bits(), "batch invariance lp row {idx}");
            assert_eq!(
                &batch.top_ids[idx * tn..(idx + 1) * tn],
                &solo.top_ids[..],
                "batch invariance top_ids row {idx}"
            );
            let got_bits: Vec<u32> = batch.top_values[idx * tn..(idx + 1) * tn].iter().map(|x| x.to_bits()).collect();
            let want_bits: Vec<u32> = solo.top_values.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got_bits, want_bits, "batch invariance top_values row {idx}");
        }

        for &idx in &inactive_slots {
            assert_eq!(batch.next_ids[idx], 0, "inactive row {idx} next_id");
            assert_eq!(batch.logprobs[idx].to_bits(), 0.0f32.to_bits(), "inactive row {idx} lp");
            assert_eq!(&batch.top_ids[idx * tn..(idx + 1) * tn], &vec![-1i32; tn][..], "inactive row {idx} top_ids");
            for j in 0..tn {
                assert_eq!(
                    batch.top_values[idx * tn + j].to_bits(),
                    0.0f32.to_bits(),
                    "inactive row {idx} top_val[{j}]"
                );
            }
        }
    }

    // 2. Non-multiple-of-4 vocab (V=248321) batch invariance (row 0 of B=1 vs row 7 of B=10) + B=0 no-op.
    {
        let vocab = 248_321usize;
        let top_n = 5i32;
        let row = values::<f32>(vocab, 8888);
        let cfg = RowCfg {
            temperature: 0.75,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            seed: 555,
            seq_len: 9,
            sample_index: 0,
            top_logprobs: 5,
        };
        let solo = run_sample(&gpu, &op, &row, vocab, &[cfg], top_n);
        let b = 10usize;
        let mut batch_logits = Vec::with_capacity(b * vocab);
        let mut batch_cfgs = Vec::with_capacity(b);
        for r in 0..b {
            if r == 7 {
                batch_logits.extend_from_slice(&row);
                batch_cfgs.push(cfg);
            } else {
                batch_logits.extend_from_slice(&values::<f32>(vocab, 10 + r as u64));
                batch_cfgs.push(RowCfg::greedy());
            }
        }
        let batch = run_sample(&gpu, &op, &batch_logits, vocab, &batch_cfgs, top_n);
        let tn = top_n as usize;
        assert_eq!(batch.next_ids[7], solo.next_ids[0]);
        assert_eq!(batch.logprobs[7].to_bits(), solo.logprobs[0].to_bits());
        assert_eq!(&batch.top_ids[7 * tn..8 * tn], &solo.top_ids[..]);
        let got_bits: Vec<u32> = batch.top_values[7 * tn..8 * tn].iter().map(|x| x.to_bits()).collect();
        let want_bits: Vec<u32> = solo.top_values.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_bits, want_bits);

        let empty = run_sample(&gpu, &op, &[], 64, &[], 0);
        assert!(empty.next_ids.is_empty());
    }
}
