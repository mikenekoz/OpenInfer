//! Safetensors checkpoints: headers, and reading boxes of tensors (docs/design.md 7.2.3).
//!
//! A checkpoint is a directory with `model.safetensors.index.json` (its `weight_map` names the
//! shard of every tensor), a directory with a single `model.safetensors`, or one `.safetensors`
//! file. A shard file is `u64_le header_len`, a JSON header of `name -> {dtype, shape,
//! data_offsets: [begin, end]}` (offsets relative to the byte after the header; an optional
//! `__metadata__` entry is ignored), then the data.
//!
//! [`Checkpoint::read_box`] reads one box of a row-major tensor with positional reads (`pread`).
//! The box is cut into contiguous runs: the longest suffix of dimensions the box covers fully,
//! times the box's extent in the dimension before it. Runs separated by a gap of at most
//! [`COALESCE_GAP`] bytes are read together in batches of at most [`COALESCE_BATCH`] bytes and the
//! wanted runs are picked out of them; farther runs are read one by one.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use openinfer_api::dtype::DType;
use serde_json::Value;

/// Runs this close are read in one batch.
pub const COALESCE_GAP: u64 = 128 << 10;
/// The largest batched read.
pub const COALESCE_BATCH: u64 = 4 << 20;
/// Headers larger than this are rejected (a corrupt length).
pub const MAX_HEADER: u64 = 128 << 20;

#[derive(Debug, thiserror::Error)]
pub enum CheckpointError {
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("{path}: {message}")]
    Format { path: PathBuf, message: String },
    #[error("tensor {0:?} is not in the checkpoint")]
    NoTensor(String),
    #[error("tensor {key:?}: box {region:?} does not fit shape {shape:?}")]
    Box { key: String, region: Vec<Range<i64>>, shape: Vec<i64> },
}

/// Where one tensor is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    /// Index into the checkpoint's shard files.
    pub shard: usize,
    pub shape: Vec<i64>,
    pub dtype: DType,
    /// Absolute byte offset of the tensor's data in its shard file.
    pub start: u64,
    pub bytes: u64,
}

/// Counters, for tests and load reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadStats {
    pub reads: u64,
    pub bytes: u64,
}

/// Open safetensors checkpoint with parsed shard metadata and `read_box` I/O counters.
#[derive(Debug)]
pub struct Checkpoint {
    /// Paths of opened shard files, indexed by `TensorEntry::shard`.
    shard_paths: Vec<PathBuf>,
    /// Open file handles matching `shard_paths`.
    shard_files: Vec<File>,
    /// Tensor metadata keyed by tensor name.
    tensors: BTreeMap<String, TensorEntry>,
    /// Tensors of a dtype this build does not support, with that dtype: an error only if used.
    unsupported: BTreeMap<String, String>,
    /// Count of `read_exact_at` calls performed by `read_box`.
    reads: AtomicU64,
    /// Total bytes read by `read_exact_at` calls in `read_box`.
    bytes: AtomicU64,
}

/// Pending coalesced runs awaiting a single `read_exact_at` (or chunked read for oversized runs).
struct RunBatch {
    /// Absolute file offsets where each run in this batch begins.
    starts: Vec<u64>,
    /// Exclusive end file offset of the last run in this batch.
    end: u64,
    /// Byte length shared by every run of the current box.
    run_bytes: u64,
    /// Reusable buffer for multi-run coalesced reads.
    scratch: Vec<u8>,
}

impl Checkpoint {
    /// Open a checkpoint (see the module docs) and parse every shard header. Checks offsets
    /// against the file sizes and byte counts against shapes and dtypes (`DType::storage_bytes`).
    pub fn open(path: &Path) -> Result<Self, CheckpointError> {
        let meta = std::fs::metadata(path).map_err(|e| io_err(path, e))?;
        if meta.is_dir() {
            let index_path = path.join("model.safetensors.index.json");
            if index_path.exists() {
                return Self::open_indexed(path, &index_path);
            }
            let single_path = path.join("model.safetensors");
            if single_path.exists() {
                return Self::open_single(&single_path);
            }
            return Err(format_err(
                path,
                "directory contains neither model.safetensors.index.json nor model.safetensors",
            ));
        }
        if path.extension() != Some(OsStr::new("safetensors")) {
            return Err(format_err(path, "expected a .safetensors file or checkpoint directory"));
        }
        Self::open_single(path)
    }

    fn open_single(shard_path: &Path) -> Result<Self, CheckpointError> {
        let (file, tensors, unsupported) = parse_shard(shard_path, 0)?;
        Ok(Self {
            shard_paths: vec![shard_path.to_path_buf()],
            shard_files: vec![file],
            tensors,
            unsupported,
            reads: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        })
    }

    /// Parse `model.safetensors.index.json`, open each distinct shard once in sorted order,
    /// and verify every indexed tensor exists in its declared shard.
    fn open_indexed(dir: &Path, index_path: &Path) -> Result<Self, CheckpointError> {
        let raw = std::fs::read(index_path).map_err(|e| io_err(index_path, e))?;
        let root: Value =
            serde_json::from_slice(&raw).map_err(|e| format_err(index_path, format!("invalid index JSON: {e}")))?;
        let weight_map = root
            .as_object()
            .and_then(|obj| obj.get("weight_map"))
            .and_then(Value::as_object)
            .ok_or_else(|| format_err(index_path, "missing or invalid \"weight_map\" object"))?;

        let mut distinct_names = BTreeSet::new();
        let mut mapped = Vec::with_capacity(weight_map.len());
        for (tensor_name, shard_val) in weight_map {
            let shard_name = shard_val.as_str().ok_or_else(|| {
                format_err(index_path, format!("tensor {tensor_name:?}: shard name must be a string"))
            })?;
            if shard_name.is_empty() {
                return Err(format_err(index_path, format!("tensor {tensor_name:?}: empty shard name")));
            }
            distinct_names.insert(shard_name);
            mapped.push((tensor_name.as_str(), shard_name));
        }

        let mut shard_paths = Vec::with_capacity(distinct_names.len());
        let mut shard_files = Vec::with_capacity(distinct_names.len());
        let mut shard_maps = Vec::with_capacity(distinct_names.len());
        let mut shard_idx_by_name = BTreeMap::new();

        for (shard_idx, shard_name) in distinct_names.into_iter().enumerate() {
            let shard_path = dir.join(shard_name);
            let (file, shard_tensors, shard_unsupported) = parse_shard(&shard_path, shard_idx)?;
            shard_idx_by_name.insert(shard_name, shard_idx);
            shard_paths.push(shard_path);
            shard_files.push(file);
            shard_maps.push((shard_tensors, shard_unsupported));
        }

        let mut tensors = BTreeMap::new();
        let mut unsupported = BTreeMap::new();
        for (tensor_name, shard_name) in mapped {
            let shard_idx = shard_idx_by_name[shard_name];
            if let Some(dtype) = shard_maps[shard_idx].1.remove(tensor_name) {
                unsupported.insert(tensor_name.to_owned(), dtype);
                continue;
            }
            let entry = shard_maps[shard_idx].0.remove(tensor_name).ok_or_else(|| {
                format_err(index_path, format!("tensor {tensor_name:?} not found in shard {shard_name:?}"))
            })?;
            tensors.insert(tensor_name.to_owned(), entry);
        }

        Ok(Self { shard_paths, shard_files, tensors, unsupported, reads: AtomicU64::new(0), bytes: AtomicU64::new(0) })
    }

    /// Every tensor, by name.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorEntry)> {
        self.tensors.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn get(&self, key: &str) -> Option<&TensorEntry> {
        self.tensors.get(key)
    }

    /// The dtype of a tensor this build cannot read (it is not among [`Checkpoint::tensors`]).
    pub fn unsupported(&self, key: &str) -> Option<&str> {
        self.unsupported.get(key).map(String::as_str)
    }

    /// Every tensor of an unsupported dtype, with that dtype.
    pub fn unsupported_tensors(&self) -> impl Iterator<Item = (&str, &str)> {
        self.unsupported.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn shards(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// The bytes of box `region` (one range per dimension) of tensor `key`, row-major and packed.
    /// Packed 4-bit dtypes: the innermost range must start and end on a whole byte.
    pub fn read_box(&self, key: &str, region: &[Range<i64>]) -> Result<Vec<u8>, CheckpointError> {
        let entry = self.tensors.get(key).ok_or_else(|| CheckpointError::NoTensor(key.to_owned()))?;

        let bad_box =
            || CheckpointError::Box { key: key.to_owned(), region: region.to_vec(), shape: entry.shape.clone() };

        let rank = entry.shape.len();
        if region.len() != rank {
            return Err(bad_box());
        }
        let mut empty = false;
        for (r, &dim) in region.iter().zip(&entry.shape) {
            if r.start < 0 || r.start > r.end || r.end > dim {
                return Err(bad_box());
            }
            if r.start == r.end {
                empty = true;
            }
        }
        if empty {
            return Ok(Vec::new());
        }

        let mut strides = vec![1u64; rank];
        for d in (0..rank.saturating_sub(1)).rev() {
            strides[d] = strides[d + 1] * (entry.shape[d + 1] as u64);
        }

        let mut full_suffix = rank;
        while full_suffix > 0
            && region[full_suffix - 1].start == 0
            && region[full_suffix - 1].end == entry.shape[full_suffix - 1]
        {
            full_suffix -= 1;
        }

        let (outer_dims, run_elems, first_elem) = if full_suffix == 0 {
            let total = if rank == 0 { 1 } else { (entry.shape[0] as u64) * strides[0] };
            (0, total, 0u64)
        } else {
            let run_dim = full_suffix - 1;
            let run_elems = ((region[run_dim].end - region[run_dim].start) as u64) * strides[run_dim];
            let mut first = 0u64;
            for d in 0..=run_dim {
                first += (region[d].start as u64) * strides[d];
            }
            (run_dim, run_elems, first)
        };

        let bits = entry.dtype.bits() as u64;
        let elem_align = if bits < 8 { 8 / bits } else { 1 };
        if first_elem % elem_align != 0 {
            return Err(bad_box());
        }
        let first_byte = entry.start + (first_elem * bits) / 8;

        let mut outer = Vec::with_capacity(outer_dims);
        let mut total_runs = 1u64;
        for d in 0..outer_dims {
            let extent = (region[d].end - region[d].start) as u64;
            if extent > 1 {
                if strides[d] % elem_align != 0 {
                    return Err(bad_box());
                }
                outer.push((extent, (strides[d] * bits) / 8));
                total_runs *= extent;
            }
        }

        // runs start on a whole byte and end on one, except a single run that ends where the
        // tensor does (a packed tensor of an odd element count: its last byte is padded as stored)
        let numel: u64 = entry.shape.iter().map(|&d| d as u64).product();
        let at_the_end = total_runs == 1 && first_elem + run_elems == numel;
        if run_elems % elem_align != 0 && !at_the_end {
            return Err(bad_box());
        }
        let run_bytes = (run_elems * bits).div_ceil(8);
        let total_bytes = usize::try_from(total_runs * run_bytes).map_err(|_| bad_box())?;
        let mut out = vec![0u8; total_bytes];
        let mut out_pos = 0usize;
        let mut batch = RunBatch { starts: Vec::new(), end: 0, run_bytes, scratch: Vec::new() };

        let mut coords = vec![0u64; outer.len()];
        let mut cur_offset = first_byte;

        loop {
            if !batch.starts.is_empty() {
                let gap = cur_offset - batch.end;
                let new_span = (cur_offset + run_bytes) - batch.starts[0];
                if gap > COALESCE_GAP || new_span > COALESCE_BATCH {
                    self.flush_batch(entry.shard, &mut batch, &mut out, &mut out_pos)?;
                }
            }
            batch.starts.push(cur_offset);
            batch.end = cur_offset + run_bytes;

            let mut advanced = false;
            for dim in (0..outer.len()).rev() {
                let (extent, stride) = outer[dim];
                if coords[dim] + 1 < extent {
                    coords[dim] += 1;
                    cur_offset += stride;
                    advanced = true;
                    break;
                }
                cur_offset -= coords[dim] * stride;
                coords[dim] = 0;
            }
            if !advanced {
                break;
            }
        }

        self.flush_batch(entry.shard, &mut batch, &mut out, &mut out_pos)?;
        debug_assert_eq!(out_pos, total_bytes);
        Ok(out)
    }

    /// Reads and bytes read by [`Checkpoint::read_box`] so far (header reads in [`Checkpoint::open`]
    /// are not counted).
    pub fn stats(&self) -> ReadStats {
        ReadStats { reads: self.reads.load(Ordering::Relaxed), bytes: self.bytes.load(Ordering::Relaxed) }
    }

    /// Execute one batched positional read and copy its wanted runs into `out`.
    fn flush_batch(
        &self,
        shard: usize,
        batch: &mut RunBatch,
        out: &mut [u8],
        out_pos: &mut usize,
    ) -> Result<(), CheckpointError> {
        if batch.starts.is_empty() {
            return Ok(());
        }
        let batch_start = batch.starts[0];
        if batch.starts.len() == 1 {
            let mut remaining = batch.run_bytes;
            let mut file_off = batch_start;
            while remaining > 0 {
                let chunk = remaining.min(COALESCE_BATCH) as usize;
                self.read_at(shard, file_off, &mut out[*out_pos..*out_pos + chunk])?;
                file_off += chunk as u64;
                *out_pos += chunk;
                remaining -= chunk as u64;
            }
        } else {
            let span = (batch.end - batch_start) as usize;
            if batch.scratch.len() < span {
                batch.scratch.resize(span, 0);
            }
            self.read_at(shard, batch_start, &mut batch.scratch[..span])?;
            let run_len = batch.run_bytes as usize;
            for &run_start in &batch.starts {
                let rel = (run_start - batch_start) as usize;
                out[*out_pos..*out_pos + run_len].copy_from_slice(&batch.scratch[rel..rel + run_len]);
                *out_pos += run_len;
            }
        }
        batch.starts.clear();
        Ok(())
    }

    fn read_at(&self, shard: usize, offset: u64, buf: &mut [u8]) -> Result<(), CheckpointError> {
        self.shard_files[shard]
            .read_exact_at(buf, offset)
            .map_err(|source| io_err(&self.shard_paths[shard], source))?;
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(())
    }
}

/// Open one `.safetensors` shard and validate its header and tensor entries.
type Shard = (File, BTreeMap<String, TensorEntry>, BTreeMap<String, String>);

fn parse_shard(path: &Path, shard_idx: usize) -> Result<Shard, CheckpointError> {
    let file = File::open(path).map_err(|e| io_err(path, e))?;
    let file_len = file.metadata().map_err(|e| io_err(path, e))?.len();
    if file_len < 8 {
        return Err(format_err(path, format!("file too small ({file_len} bytes) for header length")));
    }

    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0).map_err(|e| io_err(path, e))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > MAX_HEADER {
        return Err(format_err(path, format!("header length {header_len} exceeds max {MAX_HEADER}")));
    }
    let data_base = 8u64.checked_add(header_len).ok_or_else(|| format_err(path, "header length overflow"))?;
    if data_base > file_len {
        return Err(format_err(path, format!("header end {data_base} exceeds file size {file_len}")));
    }

    let header_usize = usize::try_from(header_len)
        .map_err(|_| format_err(path, format!("header length {header_len} exceeds memory limit")))?;
    let mut header_buf = vec![0u8; header_usize];
    file.read_exact_at(&mut header_buf, 8).map_err(|e| io_err(path, e))?;

    let root: Value =
        serde_json::from_slice(&header_buf).map_err(|e| format_err(path, format!("invalid JSON header: {e}")))?;
    let obj = root.as_object().ok_or_else(|| format_err(path, "header must be a JSON object"))?;

    let mut tensors = BTreeMap::new();
    let mut unsupported = BTreeMap::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        match parse_tensor_entry(path, shard_idx, data_base, file_len, name, val)? {
            Ok(entry) => {
                tensors.insert(name.clone(), entry);
            }
            Err(dtype) => {
                unsupported.insert(name.clone(), dtype);
            }
        }
    }

    Ok((file, tensors, unsupported))
}

/// Validate and decode one tensor entry from a safetensors JSON header: `Err(dtype)` for a dtype
/// this build does not support (only its byte range is checked).
fn parse_tensor_entry(
    path: &Path,
    shard: usize,
    data_base: u64,
    file_len: u64,
    name: &str,
    val: &Value,
) -> Result<Result<TensorEntry, String>, CheckpointError> {
    let obj =
        val.as_object().ok_or_else(|| format_err(path, format!("tensor {name:?}: header entry must be an object")))?;

    let dtype_str = obj
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| format_err(path, format!("tensor {name:?}: missing or invalid dtype")))?;
    let dtype: Option<DType> = dtype_str.parse().ok();

    let shape_arr = obj
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format_err(path, format!("tensor {name:?}: missing or invalid shape")))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    let mut numel = 1u64;
    for dim_val in shape_arr {
        let dim_u64 =
            dim_val.as_u64().ok_or_else(|| format_err(path, format!("tensor {name:?}: invalid shape dimension")))?;
        let dim = i64::try_from(dim_u64)
            .map_err(|_| format_err(path, format!("tensor {name:?}: shape dimension {dim_u64} too large")))?;
        numel = numel
            .checked_mul(dim_u64)
            .ok_or_else(|| format_err(path, format!("tensor {name:?}: shape overflows element count")))?;
        shape.push(dim);
    }

    let offsets = obj
        .get("data_offsets")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| format_err(path, format!("tensor {name:?}: missing or invalid data_offsets")))?;
    let begin =
        offsets[0].as_u64().ok_or_else(|| format_err(path, format!("tensor {name:?}: invalid data_offsets[0]")))?;
    let end =
        offsets[1].as_u64().ok_or_else(|| format_err(path, format!("tensor {name:?}: invalid data_offsets[1]")))?;
    if begin > end {
        return Err(format_err(path, format!("tensor {name:?}: data_offsets begin ({begin}) > end ({end})")));
    }

    let bytes = end - begin;
    let Some(dtype) = dtype else {
        let in_file = data_base.checked_add(end).is_some_and(|e| e <= file_len);
        if !in_file {
            return Err(format_err(path, format!("tensor {name:?}: data range exceeds file size {file_len}")));
        }
        return Ok(Err(dtype_str.to_owned()));
    };
    let expected =
        dtype.storage_bytes(numel).ok_or_else(|| format_err(path, format!("tensor {name:?}: byte size overflow")))?;
    if bytes != expected {
        return Err(format_err(
            path,
            format!("tensor {name:?}: byte count {bytes} does not match expected {expected}"),
        ));
    }

    let start = data_base
        .checked_add(begin)
        .ok_or_else(|| format_err(path, format!("tensor {name:?}: data offset overflow")))?;
    let abs_end =
        start.checked_add(bytes).ok_or_else(|| format_err(path, format!("tensor {name:?}: data end overflow")))?;
    if abs_end > file_len {
        return Err(format_err(
            path,
            format!("tensor {name:?}: data range {start}..{abs_end} exceeds file size {file_len}"),
        ));
    }

    Ok(Ok(TensorEntry { shard, shape, dtype, start, bytes }))
}

fn io_err(path: &Path, source: std::io::Error) -> CheckpointError {
    CheckpointError::Io { path: path.to_path_buf(), source }
}

fn format_err(path: &Path, message: impl Into<String>) -> CheckpointError {
    CheckpointError::Format { path: path.to_path_buf(), message: message.into() }
}

#[cfg(test)]
mod tests;
