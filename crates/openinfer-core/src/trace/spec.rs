//! [`CaptureSpec`]: which window, which categories, which GPU detail, where and how much to write.

use std::path::PathBuf;
use std::time::Duration;

use openinfer_api::trace::{self, category_mask};
use serde::de;
use serde::{Deserialize, Deserializer};

use super::TraceError;

/// Smallest accepted `max_bytes`: room for the header, the status event and a few events.
pub const MIN_MAX_BYTES: u64 = 4096;
/// `oi.Trace`'s default `max_bytes`.
pub const DEFAULT_MAX_BYTES: u64 = 256 << 20;

/// GPU timing detail (docs/design.md 7.8). Prepared at engine startup; a capture cannot ask for
/// more than the engine prepared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum GpuDetail {
    /// CPU timeline only.
    #[default]
    None,
    /// H2D, graph and D2H of each step, from stamps outside the graph.
    Step,
    /// Each graph stage (layer).
    Layer,
    /// Each graph node.
    Op,
}

/// When a capture records. Always bounded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Window {
    /// Skip `skip` device steps, then record `count` (at least 1). Counts every step submitted to
    /// the device, graph or eager. The window opens when the last skipped step returns (at arm
    /// time when `skip` is 0) and closes when the last recorded one returns.
    Steps { skip: u64, count: u64 },
    /// Open `delay` after arming, close `duration` (positive) after opening.
    Seconds { delay: Duration, duration: Duration },
}

/// What `oi.Trace` describes.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureSpec {
    /// The output file (created or truncated when the capture is armed; its directory must exist).
    pub path: PathBuf,
    pub window: Window,
    pub gpu: GpuDetail,
    /// Category names to turn on (built-in names, or external ones with a dot); `None`: all.
    pub categories: Option<Vec<String>>,
    /// The whole file stays within this many bytes (at least [`MIN_MAX_BYTES`]).
    pub max_bytes: u64,
}

impl CaptureSpec {
    /// Parse the JSON object `oi.Trace` produces and validate it:
    ///
    /// ```json
    /// {"path": "out/trace.json", "steps": [16, 8], "seconds": null, "gpu": "none",
    ///  "categories": null, "max_bytes": 268435456}
    /// ```
    ///
    /// Exactly one of `steps` (`[skip, count]`, integers) and `seconds` (`[delay, duration]`,
    /// numbers) is non-null. `gpu` is one of `"none" | "step" | "layer" | "op"` and defaults to
    /// `"none"`; `categories` defaults to null and `max_bytes` to [`DEFAULT_MAX_BYTES`]. Unknown
    /// fields are an error. Errors are [`TraceError::Spec`] and name the offending field.
    pub fn from_json(text: &str) -> Result<Self, TraceError> {
        serde_json::from_str(text).map_err(|e| TraceError::Spec(e.to_string()))
    }

    /// `count >= 1`; `delay` finite and `>= 0`, `duration` finite and `> 0` (checked when
    /// parsing, since `Duration` cannot hold anything else); `max_bytes >= MIN_MAX_BYTES`;
    /// every category name accepted by `openinfer_api::trace::category_mask`; `path` not empty.
    pub fn validate(&self) -> Result<(), TraceError> {
        self.validated_mask().map(|_| ()).map_err(TraceError::Spec)
    }

    /// The bits of the categories to turn on: the named ones (every bit but the GPU ones for
    /// `None`), plus [`trace::GPU`] when `gpu` asks for GPU timing and [`trace::GPU_DETAIL`] when it
    /// asks for layer or op detail.
    pub fn mask(&self) -> Result<u64, TraceError> {
        self.category_bits().map_err(TraceError::Spec)
    }

    fn category_bits(&self) -> Result<u64, String> {
        let named = match &self.categories {
            None => !(trace::GPU.mask() | trace::GPU_DETAIL.mask()),
            Some(names) => names.iter().try_fold(0, |mask, name| {
                let bit = category_mask(name).map_err(|e| format!("categories: {name:?}: {e}"))?;
                Ok::<_, String>(mask | bit)
            })?,
        };
        let gpu = if self.gpu >= GpuDetail::Step { trace::GPU.mask() } else { 0 };
        let detail = if self.gpu >= GpuDetail::Layer { trace::GPU_DETAIL.mask() } else { 0 };
        Ok(named | gpu | detail)
    }

    pub(super) fn validated_mask(&self) -> Result<u64, String> {
        if self.path.as_os_str().is_empty() {
            return Err("path must not be empty".into());
        }
        match self.window {
            Window::Steps { count: 0, .. } => return Err("steps count must be positive".into()),
            Window::Seconds { duration: Duration::ZERO, .. } => return Err("seconds duration must be positive".into()),
            _ => {}
        }
        if self.max_bytes < MIN_MAX_BYTES {
            return Err(format!("max_bytes must be at least {MIN_MAX_BYTES}"));
        }
        self.category_bits()
    }

    fn from_raw(raw: RawSpec) -> Result<Self, String> {
        let window = match (raw.steps, raw.seconds) {
            (Some([skip, count]), None) => Window::Steps { skip, count },
            (None, Some([delay, duration])) => Window::Seconds {
                delay: Duration::try_from_secs_f64(delay).map_err(|e| format!("seconds delay: {e}"))?,
                duration: Duration::try_from_secs_f64(duration).map_err(|e| format!("seconds duration: {e}"))?,
            },
            _ => return Err("exactly one of steps and seconds must be non-null".into()),
        };
        let spec = Self { path: raw.path, window, gpu: raw.gpu, categories: raw.categories, max_bytes: raw.max_bytes };
        spec.validated_mask()?;
        Ok(spec)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSpec {
    #[serde(deserialize_with = "path")]
    path: PathBuf,
    #[serde(default, deserialize_with = "steps")]
    steps: Option<[u64; 2]>,
    #[serde(default, deserialize_with = "seconds")]
    seconds: Option<[f64; 2]>,
    #[serde(default, deserialize_with = "gpu")]
    gpu: GpuDetail,
    #[serde(default, deserialize_with = "categories")]
    categories: Option<Vec<String>>,
    #[serde(default = "default_max_bytes", deserialize_with = "max_bytes")]
    max_bytes: u64,
}

fn default_max_bytes() -> u64 {
    DEFAULT_MAX_BYTES
}

// Serde's type and syntax errors otherwise omit the enclosing field.
macro_rules! field_readers {
    ($($name:ident),*) => {
        $(
            fn $name<'de, D: Deserializer<'de>, T: Deserialize<'de>>(input: D) -> Result<T, D::Error> {
                T::deserialize(input).map_err(|e| de::Error::custom(format_args!("{}: {e}", stringify!($name))))
            }
        )*
    };
}
field_readers!(path, steps, seconds, categories, max_bytes);

fn gpu<'de, D: Deserializer<'de>>(input: D) -> Result<GpuDetail, D::Error> {
    let value = String::deserialize(input).map_err(|e| de::Error::custom(format_args!("gpu: {e}")))?;
    match value.as_str() {
        "none" => Ok(GpuDetail::None),
        "step" => Ok(GpuDetail::Step),
        "layer" => Ok(GpuDetail::Layer),
        "op" => Ok(GpuDetail::Op),
        _ => Err(de::Error::custom(format_args!("gpu must be none, step, layer or op, got {value:?}"))),
    }
}

/// So a config that embeds the spec (the serving worker's) can deserialize it directly, with the
/// same rules as [`CaptureSpec::from_json`].
impl<'de> serde::Deserialize<'de> for CaptureSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::from_raw(RawSpec::deserialize(deserializer)?).map_err(de::Error::custom)
    }
}
