//! The collective library of the CUDA backend, NCCL: the `backend` of [`super`]. No other Rust
//! code names it; the Python side only finds the directory.
//!
//! NCCL is loaded at run time, once per process, and before any op library that links it.
//! Only jobs whose graph has a communicating op need NCCL, so nothing links it at build time.
//! Order matters: the dynamic linker gives an op library the `libnccl.so.2` that is already in the
//! process. Were an op loaded first, it could bring another copy (a system package, say), and the
//! communicators made here would be garbage to it. So an op that communicates is neither compiled
//! nor loaded until [`load`] has succeeded ([`loaded`]), and it is built against that same copy.
//!
//! `OPENINFER_NCCL` names the directory: `include/nccl.h` and `lib/libnccl.so.2`, as in the
//! `nvidia-nccl-cu13` pip package. The Python side sets it.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The oldest NCCL supported, as `ncclGetVersion` counts: several ranks on one GPU and
/// communicator memory statistics came with 2.30.
const MIN_VERSION: c_int = 23000;

#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Load(String),
    #[error("{call} failed (error {code}): {message}")]
    Call { call: &'static str, code: c_int, message: String },
}

pub(super) const ID_BYTES: usize = 128;

/// `ncclUniqueId`: made by one rank of a communicator, given to all of them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct UniqueId(pub [u8; ID_BYTES]);

/// A communicator, `ncclComm_t`.
pub(super) type RawComm = *mut c_void;

type Code = c_int;
const SUCCESS: Code = 0;
/// `ncclInt8`, `ncclSum`, `ncclStatGpuMemTotal`
const INT8: c_int = 0;
const SUM: c_int = 0;
const MEM_TOTAL: c_int = 3;

/// The loaded library. Never unloaded.
#[derive(Debug)]
pub struct Library {
    root: PathBuf,
    version: c_int,
    get_unique_id: unsafe extern "C" fn(*mut UniqueId) -> Code,
    comm_init_rank: unsafe extern "C" fn(*mut RawComm, c_int, UniqueId, c_int) -> Code,
    comm_abort: unsafe extern "C" fn(RawComm) -> Code,
    comm_mem_stats: unsafe extern "C" fn(RawComm, c_int, *mut u64) -> Code,
    all_reduce: unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, c_int, RawComm, *mut c_void) -> Code,
    last_error: unsafe extern "C" fn(RawComm) -> *const c_char,
}

static NCCL: OnceLock<Library> = OnceLock::new();

/// Load NCCL from `OPENINFER_NCCL`, or return the copy already loaded.
pub fn load() -> Result<&'static Library, Error> {
    if let Some(nccl) = NCCL.get() {
        return Ok(nccl);
    }
    let root = std::env::var_os("OPENINFER_NCCL").ok_or_else(|| {
        Error::Load(
            "the graph has communicating ops, which need NCCL: set OPENINFER_NCCL to the directory with \
             include/nccl.h and lib/libnccl.so.2 (pip install nvidia-nccl-cu13; it is the package's nvidia/nccl)"
                .into(),
        )
    })?;
    let nccl = open(Path::new(&root))?;
    Ok(NCCL.get_or_init(|| nccl))
}

/// The copy [`load`] loaded, if it did.
pub fn loaded() -> Option<&'static Library> {
    NCCL.get()
}

fn open(root: &Path) -> Result<Library, Error> {
    let path = root.join("lib/libnccl.so.2");
    let fail = |message: String| Error::Load(format!("cannot load NCCL from {}: {message}", path.display()));
    if !root.join("include/nccl.h").is_file() {
        return Err(Error::Load(format!(
            "OPENINFER_NCCL={}: no include/nccl.h there, which ops are compiled with",
            root.display()
        )));
    }
    // SAFETY: the symbols are NCCL's C API with the signatures of nccl.h; the version is checked
    // before any symbol that not every version has is looked up
    unsafe {
        let lib = libloading::Library::new(&path).map_err(|e| fail(e.to_string()))?;
        macro_rules! symbol {
            ($name:literal) => {
                *lib.get(concat!($name, "\0").as_bytes()).map_err(|e| fail(e.to_string()))?
            };
        }
        let get_version: unsafe extern "C" fn(*mut c_int) -> Code = symbol!("ncclGetVersion");
        let mut version = 0;
        if get_version(&mut version) != SUCCESS || version < MIN_VERSION {
            return Err(fail(format!("it is version {}, {} or newer is needed", dotted(version), dotted(MIN_VERSION))));
        }
        let nccl = Library {
            root: root.to_owned(),
            version,
            get_unique_id: symbol!("ncclGetUniqueId"),
            comm_init_rank: symbol!("ncclCommInitRank"),
            comm_abort: symbol!("ncclCommAbort"),
            comm_mem_stats: symbol!("ncclCommMemStats"),
            all_reduce: symbol!("ncclAllReduce"),
            last_error: symbol!("ncclGetLastError"),
        };
        std::mem::forget(lib); // the function pointers point into it
        Ok(nccl)
    }
}

/// `23007` -> `2.30.7`
fn dotted(version: c_int) -> String {
    format!("{}.{}.{}", version / 10000, version / 100 % 100, version % 100)
}

impl Library {
    /// Name and version; the ranks of a job must have the same.
    pub fn version(&self) -> String {
        format!("NCCL {}", dotted(self.version))
    }

    /// Arguments an op that communicates is compiled with.
    pub fn compile_args(&self) -> Vec<String> {
        vec![format!("-I{}", self.root.join("include").display())]
    }

    /// Arguments it is linked with. No rpath: at load time the linker must find the copy already in
    /// the process.
    pub fn link_args(&self) -> Vec<String> {
        vec![format!("-L{}", self.root.join("lib").display()), "-l:libnccl.so.2".into()]
    }

    fn check(&self, call: &'static str, code: Code) -> Result<(), Error> {
        if code == SUCCESS {
            return Ok(());
        }
        // SAFETY: returns a C string NCCL owns; it takes a null communicator
        let message = unsafe { CStr::from_ptr((self.last_error)(std::ptr::null_mut())) };
        Err(Error::Call { call, code, message: message.to_string_lossy().trim().to_owned() })
    }

    pub(super) fn unique_id(&self) -> Result<UniqueId, Error> {
        let mut id = UniqueId([0; 128]);
        self.check("ncclGetUniqueId", unsafe { (self.get_unique_id)(&mut id) })?;
        Ok(id)
    }

    /// Create a communicator on the current device. Returns once all `size` ranks called it.
    pub(super) fn init_rank(&self, id: UniqueId, rank: u32, size: u32) -> Result<RawComm, Error> {
        let mut comm = std::ptr::null_mut();
        let code = unsafe { (self.comm_init_rank)(&mut comm, size as c_int, id, rank as c_int) };
        self.check("ncclCommInitRank", code)?;
        Ok(comm)
    }

    /// # Safety
    /// `comm` must be live, with no work of it queued and no CUDA graph holding such work (the
    /// call would wait for the graph forever), and must not be used afterwards.
    pub(super) unsafe fn destroy(&self, comm: RawComm) -> Result<(), Error> {
        // not ncclCommDestroy, which waits until the other ranks destroy theirs: when this one gives up
        // they may be waiting for it somewhere else, and the reason would never be told
        self.check("ncclCommAbort", (self.comm_abort)(comm))
    }

    /// Device bytes the communicator has allocated.
    ///
    /// # Safety
    /// `comm` must be live.
    pub(super) unsafe fn memory(&self, comm: RawComm) -> Result<u64, Error> {
        let mut bytes = 0;
        self.check("ncclCommMemStats", (self.comm_mem_stats)(comm, MEM_TOTAL, &mut bytes))?;
        Ok(bytes)
    }

    /// Queue the communicator's first collective on `stream`, an in-place sum of `bytes` i8 at device
    /// address `data`: NCCL then connects and allocates its buffers.
    ///
    /// # Safety
    /// `comm` and `stream` must be live, `data` valid until the work has run.
    pub(super) unsafe fn warm_up(
        &self,
        comm: RawComm,
        data: u64,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        let p = data as *mut c_void;
        self.check("ncclAllReduce", (self.all_reduce)(p, p, bytes, INT8, SUM, comm, stream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_what_is_wrong_with_the_directory() {
        let dir = std::env::temp_dir().join(format!("openinfer-nccl-{}", std::process::id()));
        let err = open(&dir).unwrap_err().to_string();
        assert!(err.contains("no include/nccl.h"), "{err}");
        std::fs::create_dir_all(dir.join("include")).unwrap();
        std::fs::write(dir.join("include/nccl.h"), "").unwrap();
        let err = open(&dir).unwrap_err().to_string();
        assert!(err.contains("cannot load NCCL from") && err.contains("libnccl.so.2"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(dotted(23007), "2.30.7");
    }
}
