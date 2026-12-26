//! What the GPU tests share: the example ops' directory, the device, deterministic data.

use std::path::PathBuf;
use std::sync::Arc;

use openinfer_core::device::{DeviceArena, HostArena, Stream};
use openinfer_core::ops::{Compiler, OpRegistry};

pub const KERNELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/qwen3_5/kernel");

/// An op that only tests need, or one of the example.
pub fn kernel(file: &str) -> String {
    let own = format!("{}/tests/kernel/{file}", env!("CARGO_MANIFEST_DIR"));
    match std::path::Path::new(&own).exists() {
        true => own,
        false => format!("{KERNELS}/{file}"),
    }
}

pub struct Gpu {
    pub compiler: Compiler,
    pub reg: OpRegistry,
    pub dev: Arc<DeviceArena>,
    pub host: Arc<HostArena>,
    pub stream: Stream,
}

impl Gpu {
    pub fn new() -> Self {
        let cache = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("op-cache");
        Self {
            compiler: Compiler::detect().unwrap().with_cache_dir(cache),
            reg: OpRegistry::new(),
            dev: DeviceArena::with_capacity(0, 256 << 20).unwrap(),
            host: HostArena::reserve(256 << 20).unwrap(),
            stream: Stream::new(0).unwrap(),
        }
    }
}

/// Deterministic values in [-2, 2).
pub fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
        })
        .collect()
}

pub fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs() / (1.0 + w.abs());
        assert!(err <= 1e-5, "{what}: element {i}: got {g} want {w}");
    }
}
