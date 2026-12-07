// a box of a 1-D tensor is a one-element array of ranges
#![allow(clippy::single_range_in_vec_init)]

//! Tests for safetensors checkpoint parsing, box reads, coalescing, and error handling.

use super::*;

use std::fs;

use serde_json::{json, Map};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

/// Unique temporary directory under `std::env::temp_dir()`, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("openinfer_checkpoint_{}_{}_{}", std::process::id(), tag, id,));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct TensorSpec<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: &'a [i64],
    data: &'a [u8],
}

fn write_safetensors(path: &Path, tensors: &[TensorSpec<'_>], include_metadata: bool) {
    let mut header = Map::new();
    if include_metadata {
        header.insert("__metadata__".into(), json!({ "format": "pt" }));
    }
    let mut data = Vec::new();
    for t in tensors {
        let begin = data.len();
        data.extend_from_slice(t.data);
        let end = data.len();
        header.insert(
            t.name.to_owned(),
            json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [begin, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    fs::write(path, out).expect("write safetensors");
}

fn write_raw_safetensors(path: &Path, header: &str, data: &[u8]) {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    fs::write(path, out).expect("write raw safetensors");
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_bf16(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

#[test]
fn checkpoint_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Checkpoint>();
}

#[test]
fn single_file_and_dir_f32_bf16_exact() {
    let dir = TempDir::new("single");
    let shard = dir.path().join("model.safetensors");

    let f32_vals = [0.0f32, 1.5, -2.25, 3.75, 4.0, -5.5];
    let bf16_vals = [
        f32_to_bf16_bits(0.5),
        f32_to_bf16_bits(-1.0),
        f32_to_bf16_bits(2.0),
        f32_to_bf16_bits(3.5),
        f32_to_bf16_bits(-4.25),
        f32_to_bf16_bits(8.0),
    ];
    let scalar_val = [42.5f32];

    let f32_bytes = f32_to_bytes(&f32_vals);
    let bf16_bytes = bf16_to_bytes(&bf16_vals);
    let scalar_bytes = f32_to_bytes(&scalar_val);

    write_safetensors(
        &shard,
        &[
            TensorSpec { name: "w_f32", dtype: "F32", shape: &[2, 3], data: &f32_bytes },
            TensorSpec { name: "w_bf16", dtype: "BF16", shape: &[3, 2], data: &bf16_bytes },
            TensorSpec { name: "scalar", dtype: "F32", shape: &[], data: &scalar_bytes },
        ],
        true,
    );

    for open_path in [shard.as_path(), dir.path()] {
        let ckpt = Checkpoint::open(open_path).expect("open checkpoint");
        assert_eq!(ckpt.shards(), std::slice::from_ref(&shard));
        assert_eq!(ckpt.tensors().count(), 3);
        assert_eq!(ckpt.stats(), ReadStats::default());

        let e_f32 = ckpt.get("w_f32").expect("w_f32 entry");
        assert_eq!(e_f32.shard, 0);
        assert_eq!(e_f32.dtype, DType::F32);
        assert_eq!(e_f32.shape, vec![2, 3]);
        assert_eq!(e_f32.bytes, 24);

        let e_bf16 = ckpt.get("w_bf16").expect("w_bf16 entry");
        assert_eq!(e_bf16.dtype, DType::BF16);
        assert_eq!(e_bf16.shape, vec![3, 2]);
        assert_eq!(e_bf16.bytes, 12);

        let got_f32 = bytes_to_f32(&ckpt.read_box("w_f32", &[0..2, 0..3]).unwrap());
        assert_eq!(got_f32, f32_vals);

        let got_bf16 = bytes_to_bf16(&ckpt.read_box("w_bf16", &[0..3, 0..2]).unwrap());
        assert_eq!(got_bf16, bf16_vals);

        let got_scalar = bytes_to_f32(&ckpt.read_box("scalar", &[]).unwrap());
        assert_eq!(got_scalar, scalar_val);

        assert_eq!(ckpt.stats(), ReadStats { reads: 3, bytes: 40 });
    }
}

#[test]
fn indexed_two_shards() {
    let dir = TempDir::new("indexed");
    let s1_name = "model-00001-of-00002.safetensors";
    let s2_name = "model-00002-of-00002.safetensors";
    let s1_path = dir.path().join(s1_name);
    let s2_path = dir.path().join(s2_name);

    let a_vals = [1.0f32, -2.0, 3.5, 4.25];
    let c_vals = [f32_to_bf16_bits(1.0), f32_to_bf16_bits(2.0), f32_to_bf16_bits(-3.0), f32_to_bf16_bits(4.5)];
    let b_vals = [-1.5f32, 0.25, 9.0];

    let a_bytes = f32_to_bytes(&a_vals);
    let c_bytes = bf16_to_bytes(&c_vals);
    let b_bytes = f32_to_bytes(&b_vals);

    write_safetensors(
        &s1_path,
        &[
            TensorSpec { name: "a", dtype: "F32", shape: &[2, 2], data: &a_bytes },
            TensorSpec { name: "c", dtype: "BF16", shape: &[2, 2], data: &c_bytes },
        ],
        true,
    );
    write_safetensors(&s2_path, &[TensorSpec { name: "b", dtype: "F32", shape: &[3], data: &b_bytes }], false);

    let index = json!({
        "metadata": { "total_size": 36 },
        "weight_map": {
            "b": s2_name,
            "c": s1_name,
            "a": s1_name,
        }
    });
    fs::write(dir.path().join("model.safetensors.index.json"), serde_json::to_vec(&index).unwrap()).unwrap();

    let ckpt = Checkpoint::open(dir.path()).expect("open indexed checkpoint");
    assert_eq!(ckpt.shards(), &[s1_path, s2_path]);
    let names: Vec<&str> = ckpt.tensors().map(|(k, _)| k).collect();
    assert_eq!(names, vec!["a", "b", "c"]);
    assert_eq!(ckpt.get("a").unwrap().shard, 0);
    assert_eq!(ckpt.get("b").unwrap().shard, 1);
    assert_eq!(ckpt.get("c").unwrap().shard, 0);

    assert_eq!(bytes_to_f32(&ckpt.read_box("a", &[0..2, 0..2]).unwrap()), a_vals);
    assert_eq!(bytes_to_f32(&ckpt.read_box("b", &[0..3]).unwrap()), b_vals);
    assert_eq!(bytes_to_bf16(&ckpt.read_box("c", &[0..2, 0..2]).unwrap()), c_vals);
}

#[test]
fn boxes_whole_rows_cols_3d_empty() {
    let dir = TempDir::new("boxes");
    let shard = dir.path().join("tensors.safetensors");

    let mat: Vec<f32> = (0..20).map(|i| i as f32).collect();
    let cube: Vec<f32> = (0..60).map(|i| i as f32).collect();
    let mat_bytes = f32_to_bytes(&mat);
    let cube_bytes = f32_to_bytes(&cube);

    write_safetensors(
        &shard,
        &[
            TensorSpec { name: "mat", dtype: "F32", shape: &[4, 5], data: &mat_bytes },
            TensorSpec { name: "cube", dtype: "F32", shape: &[3, 4, 5], data: &cube_bytes },
        ],
        false,
    );

    let ckpt = Checkpoint::open(&shard).unwrap();

    // Whole tensor.
    assert_eq!(bytes_to_f32(&ckpt.read_box("mat", &[0..4, 0..5]).unwrap()), mat);

    // Row range (single contiguous run).
    let before = ckpt.stats();
    let rows = bytes_to_f32(&ckpt.read_box("mat", &[1..3, 0..5]).unwrap());
    let expected_rows: Vec<f32> = (5..15).map(|i| i as f32).collect();
    assert_eq!(rows, expected_rows);
    assert_eq!(ckpt.stats().reads - before.reads, 1);
    assert_eq!(ckpt.stats().bytes - before.bytes, 40);

    // Column range (strided).
    let cols = bytes_to_f32(&ckpt.read_box("mat", &[0..4, 1..4]).unwrap());
    assert_eq!(cols, vec![1.0, 2.0, 3.0, 6.0, 7.0, 8.0, 11.0, 12.0, 13.0, 16.0, 17.0, 18.0]);

    // Inner box of a 3-D tensor.
    let inner = bytes_to_f32(&ckpt.read_box("cube", &[1..3, 1..3, 2..5]).unwrap());
    let mut expected_inner = Vec::new();
    for i in 1..3 {
        for j in 1..3 {
            for k in 2..5 {
                expected_inner.push((i * 20 + j * 5 + k) as f32);
            }
        }
    }
    assert_eq!(inner, expected_inner);

    // 3-D slice with full innermost dimension.
    let slab = bytes_to_f32(&ckpt.read_box("cube", &[0..2, 2..4, 0..5]).unwrap());
    let mut expected_slab = Vec::new();
    for i in 0..2 {
        for j in 2..4 {
            for k in 0..5 {
                expected_slab.push((i * 20 + j * 5 + k) as f32);
            }
        }
    }
    assert_eq!(slab, expected_slab);

    // Empty boxes perform no reads.
    let before_empty = ckpt.stats();
    assert!(ckpt.read_box("mat", &[2..2, 0..5]).unwrap().is_empty());
    assert!(ckpt.read_box("mat", &[0..4, 3..3]).unwrap().is_empty());
    assert!(ckpt.read_box("cube", &[1..2, 0..0, 2..4]).unwrap().is_empty());
    assert_eq!(ckpt.stats(), before_empty);
}

#[test]
fn coalescing_small_gap_vs_large_gap() {
    let dir = TempDir::new("coalesce");

    // Small gap: [512, 1024] f32 (4 KiB row stride); column slice coalesces into one read.
    let small_path = dir.path().join("small_gap.safetensors");
    let rows = 512usize;
    let cols = 1024usize;
    let vals: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    let raw = f32_to_bytes(&vals);
    write_safetensors(
        &small_path,
        &[TensorSpec { name: "m", dtype: "F32", shape: &[rows as i64, cols as i64], data: &raw }],
        false,
    );

    let ckpt = Checkpoint::open(&small_path).unwrap();
    let got = bytes_to_f32(&ckpt.read_box("m", &[0..512, 10..18]).unwrap());
    let mut expected = Vec::with_capacity(rows * 8);
    for r in 0..rows {
        for c in 10..18 {
            expected.push((r * cols + c) as f32);
        }
    }
    assert_eq!(got, expected);
    let stats = ckpt.stats();
    assert_eq!(stats.reads, 1);
    assert_eq!(stats.bytes, 511 * 4096 + 32);

    // Large gap: row stride exceeds COALESCE_GAP; each row is read separately.
    let large_path = dir.path().join("large_gap.safetensors");
    let big_rows = 4usize;
    let big_cols = (COALESCE_GAP as usize / 4) + 64;
    let big_vals: Vec<f32> = (0..big_rows * big_cols).map(|i| i as f32).collect();
    let big_raw = f32_to_bytes(&big_vals);
    write_safetensors(
        &large_path,
        &[TensorSpec { name: "wide", dtype: "F32", shape: &[big_rows as i64, big_cols as i64], data: &big_raw }],
        false,
    );

    let big_ckpt = Checkpoint::open(&large_path).unwrap();
    let big_got = bytes_to_f32(&big_ckpt.read_box("wide", &[0..4, 2..6]).unwrap());
    let mut big_expected = Vec::with_capacity(big_rows * 4);
    for r in 0..big_rows {
        for c in 2..6 {
            big_expected.push((r * big_cols + c) as f32);
        }
    }
    assert_eq!(big_got, big_expected);
    assert_eq!(big_ckpt.stats(), ReadStats { reads: 4, bytes: 4 * 16 });
}

#[test]
fn large_single_run_reads_in_batch_chunks() {
    let dir = TempDir::new("large_run");
    let shard = dir.path().join("large.safetensors");

    let n_elems = (COALESCE_BATCH as usize / 4) + 1024;
    let vals: Vec<f32> = (0..n_elems).map(|i| (i & 0xFFFF) as f32).collect();
    let raw = f32_to_bytes(&vals);
    write_safetensors(&shard, &[TensorSpec { name: "big", dtype: "F32", shape: &[n_elems as i64], data: &raw }], false);

    let ckpt = Checkpoint::open(&shard).unwrap();
    let got = ckpt.read_box("big", &[0..n_elems as i64]).unwrap();
    assert_eq!(got, raw);
    assert_eq!(ckpt.stats(), ReadStats { reads: 2, bytes: raw.len() as u64 });
}

#[test]
fn packed_4bit_box_alignment() {
    let dir = TempDir::new("packed4");
    let shard = dir.path().join("packed.safetensors");
    let data: Vec<u8> = (0u8..12u8).collect();
    write_safetensors(&shard, &[TensorSpec { name: "q", dtype: "I4", shape: &[4, 6], data: &data }], false);

    let ckpt = Checkpoint::open(&shard).unwrap();
    assert_eq!(ckpt.read_box("q", &[0..4, 0..6]).unwrap(), data);
    assert_eq!(ckpt.read_box("q", &[1..3, 2..6]).unwrap(), vec![4, 5, 7, 8]);
    assert!(matches!(ckpt.read_box("q", &[1..3, 1..5]), Err(CheckpointError::Box { .. })));
    assert!(matches!(ckpt.read_box("q", &[1..3, 2..5]), Err(CheckpointError::Box { .. })));
}

#[test]
fn packed_4bit_odd_element_count() {
    let dir = TempDir::new("packed4_odd");
    let shard = dir.path().join("odd.safetensors");
    // 5 and 4 x 3 elements: 3 and 6 bytes, the last byte of the first padded
    let odd = [0x21u8, 0x43, 0x05];
    let rows: Vec<u8> = (0u8..6).collect();
    write_safetensors(
        &shard,
        &[
            TensorSpec { name: "v", dtype: "I4", shape: &[5], data: &odd },
            TensorSpec { name: "m", dtype: "U4", shape: &[4, 3], data: &rows },
        ],
        false,
    );
    let ckpt = Checkpoint::open(&shard).unwrap();
    // a single run may end mid-byte: the whole tensor, or one that ends where it does
    assert_eq!(ckpt.read_box("v", &[0..5]).unwrap(), odd);
    assert_eq!(ckpt.read_box("v", &[2..5]).unwrap(), vec![0x43, 0x05]);
    assert_eq!(ckpt.read_box("m", &[2..4, 0..3]).unwrap(), vec![3, 4, 5]);
    // but not start mid-byte, and several runs each start on a byte
    assert!(matches!(ckpt.read_box("v", &[1..5]), Err(CheckpointError::Box { .. })));
    assert!(matches!(ckpt.read_box("m", &[1..2, 0..3]), Err(CheckpointError::Box { .. })));
    assert!(matches!(ckpt.read_box("m", &[0..4, 0..2]), Err(CheckpointError::Box { .. })));
    // a single run ending mid-byte before the tensor's end would carry the next element's nibble
    assert!(matches!(ckpt.read_box("v", &[0..3]), Err(CheckpointError::Box { .. })));
    assert!(matches!(ckpt.read_box("m", &[0..1, 0..3]), Err(CheckpointError::Box { .. })));
    assert!(matches!(ckpt.read_box("m", &[2..3, 0..3]), Err(CheckpointError::Box { .. })));
}

#[test]
fn error_missing_tensor_and_bad_box() {
    let dir = TempDir::new("bad_box");
    let shard = dir.path().join("t.safetensors");
    let raw = f32_to_bytes(&[0.0f32; 16]);
    write_safetensors(&shard, &[TensorSpec { name: "m", dtype: "F32", shape: &[4, 4], data: &raw }], false);
    let ckpt = Checkpoint::open(&shard).unwrap();

    assert!(matches!(
        ckpt.read_box("missing", &[0..1]),
        Err(CheckpointError::NoTensor(ref k)) if k == "missing"
    ));
    assert!(matches!(ckpt.read_box("m", &[0..4]), Err(CheckpointError::Box { .. })));
    assert!(matches!(ckpt.read_box("m", &[-1..2, 0..2]), Err(CheckpointError::Box { .. })));
    // a reversed range
    let reversed = Range { start: 3, end: 1 };
    assert!(matches!(ckpt.read_box("m", &[reversed, 0..2]), Err(CheckpointError::Box { .. })));
    assert!(matches!(ckpt.read_box("m", &[0..5, 0..2]), Err(CheckpointError::Box { .. })));
}

#[test]
fn error_corrupt_header_length() {
    let dir = TempDir::new("corrupt_hdr");

    let too_big = dir.path().join("too_big.safetensors");
    let mut buf = Vec::new();
    buf.extend_from_slice(&(MAX_HEADER + 1).to_le_bytes());
    buf.extend_from_slice(b"{}");
    fs::write(&too_big, buf).unwrap();
    assert!(matches!(Checkpoint::open(&too_big), Err(CheckpointError::Format { .. })));

    let past_eof = dir.path().join("past_eof.safetensors");
    let mut buf = Vec::new();
    buf.extend_from_slice(&1000u64.to_le_bytes());
    buf.extend_from_slice(b"{}");
    fs::write(&past_eof, buf).unwrap();
    assert!(matches!(Checkpoint::open(&past_eof), Err(CheckpointError::Format { .. })));

    let truncated = dir.path().join("truncated.safetensors");
    fs::write(&truncated, b"short").unwrap();
    assert!(matches!(Checkpoint::open(&truncated), Err(CheckpointError::Format { .. })));
}

#[test]
fn error_offsets_and_byte_count() {
    let dir = TempDir::new("bad_offsets");

    let past_file = dir.path().join("past_file.safetensors");
    write_raw_safetensors(&past_file, r#"{"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#, &[0u8; 8]);
    assert!(matches!(Checkpoint::open(&past_file), Err(CheckpointError::Format { .. })));

    let reversed = dir.path().join("reversed.safetensors");
    write_raw_safetensors(&reversed, r#"{"t":{"dtype":"F32","shape":[4],"data_offsets":[16,0]}}"#, &[0u8; 16]);
    assert!(matches!(Checkpoint::open(&reversed), Err(CheckpointError::Format { .. })));

    let mismatch = dir.path().join("mismatch.safetensors");
    write_raw_safetensors(&mismatch, r#"{"t":{"dtype":"F32","shape":[4],"data_offsets":[0,12]}}"#, &[0u8; 16]);
    assert!(matches!(Checkpoint::open(&mismatch), Err(CheckpointError::Format { .. })));
}

#[test]
fn error_index_missing_shard_and_missing_tensor() {
    let dir1 = TempDir::new("missing_shard");
    let index1 = json!({ "weight_map": { "w": "does-not-exist.safetensors" } });
    fs::write(dir1.path().join("model.safetensors.index.json"), serde_json::to_vec(&index1).unwrap()).unwrap();
    assert!(matches!(Checkpoint::open(dir1.path()), Err(CheckpointError::Io { .. })));

    let dir2 = TempDir::new("missing_tensor_in_shard");
    let shard_name = "shard-0.safetensors";
    let raw = f32_to_bytes(&[1.0f32, 2.0]);
    write_safetensors(
        &dir2.path().join(shard_name),
        &[TensorSpec { name: "present", dtype: "F32", shape: &[2], data: &raw }],
        false,
    );
    let index2 = json!({ "weight_map": { "absent": shard_name } });
    fs::write(dir2.path().join("model.safetensors.index.json"), serde_json::to_vec(&index2).unwrap()).unwrap();
    assert!(matches!(Checkpoint::open(dir2.path()), Err(CheckpointError::Format { .. })));
}

#[test]
fn unknown_dtype_is_kept_aside() {
    let dir = TempDir::new("unknown_dtype");
    let shard = dir.path().join("bad_dtype.safetensors");
    write_raw_safetensors(
        &shard,
        r#"{"mystery_weight":{"dtype":"FP6","shape":[2],"data_offsets":[0,2]},"w":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#,
        &[0u8; 4],
    );
    // a checkpoint with a tensor this build cannot read still opens; that tensor is set aside
    let ckpt = Checkpoint::open(&shard).unwrap();
    assert!(ckpt.get("mystery_weight").is_none());
    assert_eq!(ckpt.unsupported("mystery_weight"), Some("FP6"));
    assert_eq!(ckpt.unsupported_tensors().collect::<Vec<_>>(), [("mystery_weight", "FP6")]);
    assert_eq!(ckpt.tensors().map(|(n, _)| n).collect::<Vec<_>>(), ["w"]);
    // its byte range is still checked against the file
    let past = dir.path().join("past.safetensors");
    write_raw_safetensors(&past, r#"{"m":{"dtype":"FP6","shape":[2],"data_offsets":[0,9]}}"#, &[0u8; 2]);
    match Checkpoint::open(&past) {
        Err(CheckpointError::Format { message, .. }) => assert!(message.contains("\"m\""), "{message}"),
        other => panic!("expected a Format error, got {other:?}"),
    }
}
