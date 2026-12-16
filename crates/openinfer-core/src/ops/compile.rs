//! Compiling op source files with nvcc.
//!
//! One source file becomes one shared library, built for the local GPU architecture only. The
//! result is cached under `<cache>/ops/<stem>-<hash>.so`, where the hash covers the nvcc
//! version, the arguments and the contents of every file the source includes (as reported by
//! `nvcc -M`), so editing a shared header rebuilds the ops that use it and nothing else.
//!
//! Environment overrides: `OPENINFER_NVCC` (the nvcc binary), `OPENINFER_CUDA_ARCH` (e.g.
//! `120a`), `OPENINFER_CACHE_DIR` (default `$XDG_CACHE_HOME/openinfer` or `~/.cache/openinfer`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use super::OpError;

/// The kernel ABI header, written into the cache so op sources can include it.
const ABI_HEADER: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../backends/cuda/include/openinfer/kernel_abi.h"));

/// Bumped when the way ops are built changes, to invalidate old cache entries.
const CACHE_FORMAT: &str = "openinfer-op-v1";

/// Why an op that links NCCL is refused before NCCL is loaded ([`crate::comm::nccl`]).
pub(super) const NCCL_FIRST: &str =
    "it links NCCL, which must be loaded first (comm::nccl::load), so that the op uses the same copy";

#[derive(Clone, Debug)]
pub struct Compiler {
    nvcc: PathBuf,
    nvcc_version: String,
    arch: String,
    cache_dir: PathBuf,
}

impl Compiler {
    /// Find nvcc, the local GPU architecture and the cache directory.
    pub fn detect() -> Result<Self, OpError> {
        let nvcc = find_nvcc().ok_or_else(|| {
            OpError::Toolchain(
                "cannot find nvcc (set OPENINFER_NVCC or CUDA_HOME, or put nvcc on PATH); \
                 it is needed to compile ops"
                    .into(),
            )
        })?;
        let arch = match std::env::var("OPENINFER_CUDA_ARCH") {
            Ok(a) => a.trim_start_matches("sm_").to_owned(),
            Err(_) => detect_arch()?,
        };
        Self::new(nvcc, &arch, default_cache_dir()?)
    }

    /// `arch`: the number after `sm_`, e.g. `"120a"` or `"89"`.
    pub fn new(nvcc: PathBuf, arch: &str, cache_dir: PathBuf) -> Result<Self, OpError> {
        let out = Command::new(&nvcc)
            .arg("--version")
            .output()
            .map_err(|e| OpError::Toolchain(format!("cannot run {}: {e}", nvcc.display())))?;
        if !out.status.success() {
            return Err(OpError::Toolchain(format!("{} --version failed", nvcc.display())));
        }
        let nvcc_version = String::from_utf8_lossy(&out.stdout).into_owned();
        Ok(Self { nvcc, nvcc_version, arch: arch.to_owned(), cache_dir })
    }

    /// The same compiler with another cache directory.
    pub fn with_cache_dir(mut self, dir: PathBuf) -> Self {
        self.cache_dir = dir;
        self
    }

    pub fn arch(&self) -> &str {
        &self.arch
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Compile `source` linked against the libraries `link` (`cublasLt` for `-lcublasLt`; looked
    /// up in the CUDA toolkit first), or find it in the cache, and return the shared library's
    /// path. `nccl` is the loaded copy of NCCL, with its header.
    pub fn compile(&self, source: &Path, link: &[String]) -> Result<PathBuf, OpError> {
        let fail = |message: String| OpError::Compile { file: source.to_owned(), message };
        if let Some(bad) = link.iter().find(|l| !openinfer_api::ops::valid_link_name(l)) {
            return Err(fail(format!("link library {bad:?} is not a library name")));
        }
        let source = source.canonicalize().map_err(|e| fail(e.to_string()))?;
        let fail = |message: String| OpError::Compile { file: source.clone(), message };

        let include = self.cache_dir.join("include");
        let header = include.join("openinfer/kernel_abi.h");
        write_if_changed(&header, ABI_HEADER).map_err(|e| fail(format!("{}: {e}", header.display())))?;

        let gencode = format!("arch=compute_{a},code=sm_{a}", a = self.arch);
        let mut args: Vec<String> =
            vec!["-x".into(), "cu".into(), "-std=c++17".into(), "-O3".into(), "-lineinfo".into()];
        args.extend(["-gencode".into(), gencode]);
        args.push(format!("-I{}", include.display()));
        args.push(format!("-I{}", source.parent().unwrap_or(Path::new("/")).display()));
        let mut libs: Vec<String> = Vec::new();
        let (nccl, link): (Vec<&String>, Vec<&String>) = link.iter().partition(|l| *l == "nccl");
        if !nccl.is_empty() {
            let nccl = crate::comm::nccl::loaded().ok_or_else(|| fail(NCCL_FIRST.into()))?;
            args.push(format!("-I{}", nccl.include_dir().display()));
            // no rpath: at load time the linker must find the copy already in the process
            libs.push(format!("-L{}", nccl.lib_dir().display()));
            libs.push("-l:libnccl.so.2".into());
        }
        if !link.is_empty() {
            // the toolkit's libraries, found again at load time without LD_LIBRARY_PATH
            let lib_dir = self.nvcc.parent().and_then(Path::parent).map(|root| root.join("lib64"));
            if let Some(dir) = lib_dir.filter(|d| d.is_dir()) {
                libs.push(format!("-L{}", dir.display()));
                libs.push(format!("-Xlinker=-rpath,{}", dir.display()));
            }
            libs.extend(link.iter().map(|l| format!("-l{l}")));
        }
        let link: [&str; 6] = ["-shared", "-Xcompiler", "-fPIC,-fvisibility=hidden", "-cudart", "shared", "-o"];

        // every file the source depends on, for the cache key
        let deps = Command::new(&self.nvcc)
            .args(&args)
            .args(["-M", "-MT", DEP_TARGET])
            .arg(&source)
            .output()
            .map_err(|e| fail(format!("cannot run {}: {e}", self.nvcc.display())))?;
        if !deps.status.success() {
            return Err(fail(String::from_utf8_lossy(&deps.stderr).into_owned()));
        }
        let mut h = Sha256::new();
        for part in [CACHE_FORMAT, &self.nvcc_version, &args.join("\u{1}"), &link.join("\u{1}"), &libs.join("\u{1}")] {
            h.update(part.as_bytes());
            h.update([0]);
        }
        let deps = parse_deps(&String::from_utf8_lossy(&deps.stdout))
            .map_err(|e| fail(format!("reading nvcc -M output: {e}")))?;
        for dep in deps {
            let bytes = std::fs::read(&dep).map_err(|e| fail(format!("{}: {e}", dep.display())))?;
            h.update(dep.as_os_str().as_encoded_bytes());
            h.update([0]);
            h.update((bytes.len() as u64).to_le_bytes());
            h.update(&bytes);
        }
        let hash: String = h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect();
        let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("op");
        let out = self.cache_dir.join("ops").join(format!("{stem}-{hash}.so"));
        if out.exists() {
            return Ok(out);
        }

        std::fs::create_dir_all(out.parent().unwrap()).map_err(|e| fail(e.to_string()))?;
        // build next to the target and rename, so concurrent builds never see a partial file
        let tmp = temp_path(&out);
        let built = Command::new(&self.nvcc)
            .args(&args)
            .args(link)
            .arg(&tmp)
            .arg(&source)
            .args(&libs)
            .output()
            .map_err(|e| fail(format!("cannot run {}: {e}", self.nvcc.display())))?;
        if !built.status.success() {
            let _ = std::fs::remove_file(&tmp);
            return Err(fail(String::from_utf8_lossy(&built.stderr).into_owned()));
        }
        std::fs::rename(&tmp, &out).map_err(|e| fail(format!("{}: {e}", out.display())))?;
        Ok(out)
    }
}

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("OPENINFER_NVCC") {
        return Some(p.into());
    }
    let cuda_home = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    let candidate = Path::new(&cuda_home).join("bin/nvcc");
    if candidate.is_file() {
        return Some(candidate);
    }
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join("nvcc")).find(|p| p.is_file())
}

fn default_cache_dir() -> Result<PathBuf, OpError> {
    if let Ok(p) = std::env::var("OPENINFER_CACHE_DIR") {
        return Ok(p.into());
    }
    if let Ok(p) = std::env::var("XDG_CACHE_HOME") {
        return Ok(Path::new(&p).join("openinfer"));
    }
    let home = std::env::var("HOME")
        .map_err(|_| OpError::Toolchain("cannot find a cache directory: set OPENINFER_CACHE_DIR".into()))?;
    Ok(Path::new(&home).join(".cache/openinfer"))
}

/// The architecture of the local GPUs, from nvidia-smi (which does not initialize CUDA in this
/// process). All GPUs must have the same one.
fn detect_arch() -> Result<String, OpError> {
    let out = Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"]).output().map_err(
        |e| {
            OpError::Toolchain(format!(
                "cannot run nvidia-smi to find the GPU architecture ({e}); set OPENINFER_CUDA_ARCH"
            ))
        },
    )?;
    if !out.status.success() {
        return Err(OpError::Toolchain(format!(
            "nvidia-smi failed: {}; set OPENINFER_CUDA_ARCH",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    parse_compute_caps(&String::from_utf8_lossy(&out.stdout)).map_err(OpError::Toolchain)
}

/// `"12.0\n12.0\n"` -> `"120a"`. Architecture-specific features (the `a` targets) exist from
/// 9.0 on; code built for them runs only on that exact architecture, which is all we need.
fn parse_compute_caps(text: &str) -> Result<String, String> {
    let caps: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let first = *caps.first().ok_or("no GPU found")?;
    if let Some(other) = caps.iter().find(|c| **c != first) {
        return Err(format!("GPUs of different architectures ({first} and {other}) are not supported"));
    }
    let (major, minor) = first.split_once('.').ok_or_else(|| format!("unexpected compute capability {first:?}"))?;
    let (major, minor): (u32, u32) = match (major.parse(), minor.parse()) {
        (Ok(a), Ok(b)) => (a, b),
        _ => return Err(format!("unexpected compute capability {first:?}")),
    };
    Ok(format!("{}{}{}", major, minor, if major >= 9 { "a" } else { "" }))
}

/// Target name given to `nvcc -M` (`-MT`), so the rule's separator is easy to find.
const DEP_TARGET: &str = "openinfer_op";

/// Paths in `nvcc -M -MT openinfer_op` output, a make rule: `openinfer_op: a.cu b.h ...`,
/// possibly continued over lines with `\`, with spaces in paths escaped as `\ ` and `$` as
/// `$$`. Fails rather than returning nothing, since an empty list would make the cache key
/// ignore the sources.
fn parse_deps(text: &str) -> Result<Vec<PathBuf>, String> {
    let body =
        text.trim_start().strip_prefix(DEP_TARGET).and_then(|rest| rest.trim_start().strip_prefix(':')).ok_or_else(
            || format!("expected a rule for {DEP_TARGET:?}, got {:?}", text.lines().next().unwrap_or("")),
        )?;

    let mut paths = Vec::new();
    let mut cur = String::new();
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.peek() {
                // line continuation
                Some('\n') | Some('\r') => {
                    chars.next();
                    push(&mut paths, &mut cur);
                }
                Some(' ') | Some('#') | Some('\\') => cur.push(chars.next().unwrap()),
                _ => cur.push('\\'),
            },
            '$' if chars.peek() == Some(&'$') => {
                chars.next();
                cur.push('$');
            }
            c if c.is_whitespace() => push(&mut paths, &mut cur),
            c => cur.push(c),
        }
    }
    push(&mut paths, &mut cur);
    if paths.is_empty() {
        return Err("no dependencies listed".into());
    }
    Ok(paths)
}

fn push(paths: &mut Vec<PathBuf>, cur: &mut String) {
    if !cur.is_empty() {
        paths.push(PathBuf::from(std::mem::take(cur)));
    }
}

/// A temporary path next to `path`, unique across processes and threads.
fn temp_path(path: &Path) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(format!(".tmp{}-{n}", std::process::id()));
    path.with_file_name(name)
}

fn write_if_changed(path: &Path, content: &str) -> std::io::Result<()> {
    if std::fs::read_to_string(path).is_ok_and(|c| c == content) {
        return Ok(());
    }
    std::fs::create_dir_all(path.parent().unwrap())?;
    let tmp = temp_path(path);
    std::fs::write(&tmp, content)?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_caps() {
        assert_eq!(parse_compute_caps("12.0\n12.0\n").unwrap(), "120a");
        assert_eq!(parse_compute_caps("9.0").unwrap(), "90a");
        assert_eq!(parse_compute_caps("8.9\n").unwrap(), "89");
        assert!(parse_compute_caps("9.0\n8.0\n").unwrap_err().contains("different architectures"));
        assert!(parse_compute_caps("").is_err());
        assert!(parse_compute_caps("x").is_err());
    }

    #[test]
    fn deps() {
        let p = |v: &[&str]| v.iter().map(PathBuf::from).collect::<Vec<_>>();
        let text = "openinfer_op : /k/rmsnorm.cu \\\n    /k/common.cuh /c/include/openinfer/kernel_abi.h\n";
        assert_eq!(
            parse_deps(text).unwrap(),
            p(&["/k/rmsnorm.cu", "/k/common.cuh", "/c/include/openinfer/kernel_abi.h"])
        );
        // no space before the colon, CRLF continuation
        assert_eq!(parse_deps("openinfer_op:/k/a.cu \\\r\n /k/b.h").unwrap(), p(&["/k/a.cu", "/k/b.h"]));
        // escaped spaces, `$$` and `\#`
        assert_eq!(
            parse_deps("openinfer_op: /my\\ kernels/a\\ b.cu /x/$$y/\\#z.h").unwrap(),
            p(&["/my kernels/a b.cu", "/x/$y/#z.h"])
        );
        assert!(parse_deps("other.o: /k/a.cu").unwrap_err().contains("expected a rule"));
        assert!(parse_deps("openinfer_op:\n").unwrap_err().contains("no dependencies"));
        assert!(parse_deps("").is_err());
    }
}
