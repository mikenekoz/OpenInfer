//! The serving worker (`python -m openinfer._worker`, started by `oi.serve`): reads the config the
//! main process wrote, builds the engine and serves HTTP until SIGINT / SIGTERM.

use std::path::PathBuf;
use std::time::Duration;

use openinfer_core::engine::build::{build_engine, BuildConfig};
use openinfer_core::engine::CheckpointPolicy;
use openinfer_core::trace::{CaptureSpec, GpuDetail};
use openinfer_server::http::{serve, ServeConfig};
use openinfer_server::protocol::SamplingDefaults;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::{parse, parse_cache, parse_manifest};

#[derive(Deserialize)]
struct WorkerConfig {
    parent_pid: u32,
    graph: String,
    cache: String,
    manifest: String,
    checkpoint: PathBuf,
    engine: EngineConfig,
    serve: Serve,
    /// Armed right after the build, before the server reports ready, so building is not traced.
    trace: Option<CaptureSpec>,
}

#[derive(Deserialize)]
struct EngineConfig {
    memory: u64,
    max_seq_len: u32,
    max_tokens: u32,
    max_rows: u32,
    decode_buckets: Option<Vec<i64>>,
    state_units: Option<u32>,
    prefix_cache: bool,
    checkpoints_per_request: u32,
    checkpoint_spacing: u32,
    device: u32,
}

#[derive(Deserialize)]
struct Serve {
    host: String,
    port: u16,
    model: String,
    sampling_defaults: Map<String, Value>,
    max_pending: usize,
    timeout: f64,
}

/// Run the worker; returns when the server stopped.
#[pyfunction]
pub fn serve_worker(py: Python<'_>, config: &str) -> PyResult<()> {
    let cfg: WorkerConfig = serde_json::from_str(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
    exit_with_parent(cfg.parent_pid);
    let graph = parse(&cfg.graph)?;
    let defaults = sampling_defaults(&cfg.checkpoint, &cfg.serve.sampling_defaults)?;
    let e = cfg.engine;
    let build = BuildConfig {
        graph,
        cache: parse_cache(&cfg.cache)?,
        manifest: parse_manifest(&cfg.manifest)?,
        checkpoint: cfg.checkpoint.clone(),
        memory: e.memory,
        max_seq_len: e.max_seq_len,
        max_tokens: e.max_tokens,
        max_rows: e.max_rows,
        decode_buckets: e.decode_buckets,
        state_units: e.state_units,
        prefix_cache: e.prefix_cache,
        checkpoint_policy: CheckpointPolicy {
            max_per_request: e.checkpoints_per_request,
            min_spacing: e.checkpoint_spacing,
        },
        device: e.device,
        // the startup capture's detail is prepared; step always is
        gpu_timing: cfg.trace.as_ref().map_or(GpuDetail::Step, |t| t.gpu.max(GpuDetail::Step)),
    };
    let trace = cfg.trace;
    let s = cfg.serve;
    let serve_cfg = ServeConfig {
        host: s.host,
        port: s.port,
        model: s.model,
        checkpoint: cfg.checkpoint,
        defaults,
        max_seq_len: e.max_seq_len,
        max_pending: s.max_pending,
        timeout: Duration::try_from_secs_f64(s.timeout).ok().filter(|t| !t.is_zero()).ok_or_else(|| {
            PyValueError::new_err(format!("timeout must be a positive number of seconds, got {}", s.timeout))
        })?,
    };
    py.detach(move || {
        serve(serve_cfg, move || {
            let (mut engine, report) = build_engine(build).map_err(|e| e.to_string())?;
            eprintln!(
                "openinfer: weights {:.2} GiB, activations {:.0} MiB, caches {:?}, decode buckets {:?}",
                report.weight_bytes as f64 / (1u64 << 30) as f64,
                report.activation_bytes as f64 / (1u64 << 20) as f64,
                report.cache_groups.iter().map(|(name, _, units)| (name.as_str(), *units)).collect::<Vec<_>>(),
                report.decode_buckets,
            );
            if let Some(spec) = &trace {
                engine.arm(spec).map_err(|e| e.to_string())?;
                eprintln!("openinfer: tracing to {}", spec.path.display());
            }
            Ok(engine)
        })
    })
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// OpenAI's defaults, under the checkpoint's `generation_config.json`, under what `oi.serve` got.
fn sampling_defaults(checkpoint: &std::path::Path, given: &Map<String, Value>) -> PyResult<SamplingDefaults> {
    let mut d = SamplingDefaults::default();
    let path = checkpoint.join("generation_config.json");
    let generation: Map<String, Value> = match std::fs::read(&path) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))?
        }
        Err(_) => Map::new(),
    };
    for (key, v) in given {
        if !["temperature", "top_p", "top_k", "min_p"].contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!("sampling_defaults: unknown key {key:?}")));
        }
        if !v.is_number() {
            return Err(PyValueError::new_err(format!("sampling_defaults: {key} must be a number, got {v}")));
        }
    }
    for source in [&generation, given] {
        let f = |key: &str| source.get(key).and_then(Value::as_f64);
        if let Some(v) = f("temperature") {
            d.temperature = v as f32;
        }
        if let Some(v) = f("top_p") {
            d.top_p = v as f32;
        }
        if let Some(v) = f("top_k") {
            d.top_k = v as i32;
        }
        if let Some(v) = f("min_p") {
            d.min_p = v as f32;
        }
        if source.get("do_sample") == Some(&Value::Bool(false)) {
            d.temperature = 0.0;
        }
    }
    d.validate().map_err(PyValueError::new_err)?;
    Ok(d)
}

/// The worker dies with the process that started it (Linux), even if that one was killed.
fn exit_with_parent(parent: u32) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
        // the parent may have died before prctl
        if libc::getppid() as u32 != parent {
            std::process::exit(1);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = parent;
}
