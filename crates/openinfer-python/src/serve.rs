//! The serving worker (`python -m openinfer._worker`, started by `oi.Engine.serve`): resolves the
//! archive the main process wrote, builds the engine and serves HTTP until SIGINT / SIGTERM.

use std::path::{Path, PathBuf};
use std::time::Duration;

use openinfer_core::api::registry::{parse_value, ConfigError, Registry};
use openinfer_core::config::{resolve, Resolved};
use openinfer_core::engine::build_engine;
use openinfer_server::http::{serve, ServeConfig};
use openinfer_server::protocol::SamplingDefaults;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::engine::value_err;

/// The `serve` block of an archive: the HTTP server's settings.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ServeSpec {
    #[serde(default = "default_host")]
    host: String,
    #[serde(default = "default_port")]
    port: u16,
    /// The name clients use; `None` (null): the checkpoint directory's name.
    #[serde(default)]
    model: Option<String>,
    /// Over the checkpoint's `generation_config.json`, under the request.
    #[serde(default)]
    sampling_defaults: Map<String, Value>,
    /// Requests in flight at once; more get HTTP 503.
    #[serde(default = "default_max_pending")]
    max_pending: usize,
    /// Seconds per request.
    #[serde(default = "default_timeout")]
    timeout: f64,
}

fn default_host() -> String {
    "0.0.0.0".into()
}

fn default_port() -> u16 {
    8000
}

fn default_max_pending() -> usize {
    256
}

fn default_timeout() -> f64 {
    600.0
}

impl ServeSpec {
    /// Parse and check an archive's `serve` block (null: all defaults).
    fn parse(value: Option<&Value>) -> Result<Self, ConfigError> {
        let empty = Value::Object(Map::new());
        let at = |path: &str, message: String| ConfigError { path: path.to_owned(), message };
        let spec: Self = parse_value(&Registry::new(), value.unwrap_or(&empty).clone()).map_err(|e| {
            let path = if e.path.is_empty() { "serve".to_owned() } else { format!("serve.{}", e.path) };
            at(&path, e.message)
        })?;
        for (key, v) in &spec.sampling_defaults {
            let path = format!("serve.sampling_defaults.{key}");
            if !["temperature", "top_p", "top_k", "min_p"].contains(&key.as_str()) {
                return Err(at(&path, "unknown key (temperature, top_p, top_k, min_p)".into()));
            }
            if !v.is_number() {
                return Err(at(&path, format!("must be a number, got {v}")));
            }
        }
        spec.timeout().ok_or_else(|| {
            at("serve.timeout", format!("must be a positive number of seconds, got {}", spec.timeout))
        })?;
        Ok(spec)
    }

    fn timeout(&self) -> Option<Duration> {
        Duration::try_from_secs_f64(self.timeout).ok().filter(|t| !t.is_zero())
    }
}

/// Resolve an archive (see `openinfer_core::config`) and its `serve` block, if it has one, and
/// return it as compact JSON with every default filled in.
pub fn resolve_archive(text: &str) -> Result<String, ConfigError> {
    let Resolved { mut archive, .. } = resolve(text)?;
    if archive.serve.is_some() {
        let spec = ServeSpec::parse(archive.serve.as_ref())?;
        archive.serve = Some(serde_json::to_value(spec).expect("plain data"));
    }
    Ok(serde_json::to_string(&archive).expect("a parsed archive serializes"))
}

/// Run the worker; returns when the server stopped. With `parent_pid`, the worker dies with that
/// process.
#[pyfunction]
#[pyo3(signature = (archive_json, *, parent_pid=None, device=0))]
pub fn serve_worker(py: Python<'_>, archive_json: &str, parent_pid: Option<u32>, device: u32) -> PyResult<()> {
    if let Some(pid) = parent_pid {
        exit_with_parent(pid);
    }
    let resolved = resolve(archive_json).map_err(value_err)?;
    let s = ServeSpec::parse(resolved.archive.serve.as_ref()).map_err(value_err)?;
    let checkpoint: PathBuf = resolved.model.checkpoint.clone();
    let serve_cfg = ServeConfig {
        defaults: sampling_defaults(&checkpoint, &s.sampling_defaults)?,
        timeout: s.timeout().expect("checked by ServeSpec::parse"),
        model: s.model.unwrap_or_else(|| {
            checkpoint.file_name().map_or_else(|| "model".into(), |n| n.to_string_lossy().into_owned())
        }),
        host: s.host,
        port: s.port,
        checkpoint,
        max_seq_len: resolved.archive.engine.max_seq_len,
        max_pending: s.max_pending,
    };
    py.detach(move || {
        serve(serve_cfg, move || {
            let trace = resolved.trace.clone();
            let (mut engine, report) = build_engine(resolved, device).map_err(|e| e.to_string())?;
            eprintln!(
                "openinfer: weights {:.2} GiB, activations {:.0} MiB, caches {:?}, decode buckets {:?}",
                report.weight_bytes as f64 / (1u64 << 30) as f64,
                report.activation_bytes as f64 / (1u64 << 20) as f64,
                report.cache_groups.iter().map(|(name, _, units)| (name.as_str(), *units)).collect::<Vec<_>>(),
                report.decode_buckets,
            );
            // armed after the build, before the server reports ready: building is not traced
            if let Some(spec) = &trace {
                engine.arm(spec).map_err(|e| e.to_string())?;
                eprintln!("openinfer: tracing to {}", spec.path.display());
            }
            Ok(engine)
        })
    })
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// OpenAI's defaults, under the checkpoint's `generation_config.json`, under the archive's
/// (checked by [`ServeSpec::parse`]).
fn sampling_defaults(checkpoint: &Path, given: &Map<String, Value>) -> PyResult<SamplingDefaults> {
    let mut d = SamplingDefaults::default();
    let path = checkpoint.join("generation_config.json");
    let generation: Map<String, Value> = match std::fs::read(&path) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))?
        }
        Err(_) => Map::new(),
    };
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
