//! Shared by the integration tests: the CPU fixture ops (tests/fixtures/ops/*.c), built with
//! the system C compiler, so tests run without a GPU.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

pub const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

pub fn source(op: &str) -> PathBuf {
    PathBuf::from(format!("{ROOT}/crates/openinfer-core/tests/fixtures/ops/{op}.c"))
}

/// Build a fixture op (with optional -D defines) once per test process.
pub fn fixture(op: &str, define: Option<&str>) -> PathBuf {
    static BUILT: Mutex<Option<HashMap<String, PathBuf>>> = Mutex::new(None);
    let key = format!("{op}_{}", define.unwrap_or("ok"));
    let mut built = BUILT.lock().unwrap();
    let built = built.get_or_insert_with(HashMap::new);
    if let Some(p) = built.get(&key) {
        return p.clone();
    }
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("fixture_{key}_{}.so", std::process::id()));
    let mut cmd = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    cmd.args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&out)
        .arg(source(op))
        .arg(format!("-I{ROOT}/backends/cuda/include"));
    if let Some(d) = define {
        cmd.arg(format!("-D{d}"));
    }
    let status = cmd.status().expect("failed to run the C compiler");
    assert!(status.success(), "failed to build fixture {key}");
    built.insert(key, out.clone());
    out
}

#[cfg(feature = "cuda")]
pub mod gpu;
