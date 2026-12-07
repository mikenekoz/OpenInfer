//! Loading one compiled op: dlopen, ABI version check, look up its functions.

use std::path::{Path, PathBuf};

use super::abi::{self, DestroyFn, InitFn, OpFn, PrepareFn, WorkspaceFn};
use super::OpError;

/// A loaded op library. Libraries are never unloaded, so the function pointers stay valid for
/// the life of the process.
#[derive(Debug)]
pub(crate) struct OpLibrary {
    pub path: PathBuf,
    pub run: OpFn,
    pub workspace: Option<WorkspaceFn>,
    pub init: Option<InitFn>,
    pub prepare: Option<PrepareFn>,
    pub destroy: Option<DestroyFn>,
}

impl OpLibrary {
    /// `path` should already be canonical.
    pub fn load(path: &Path) -> Result<Self, OpError> {
        let bad = |message: String| OpError::BadLibrary { path: path.to_owned(), message };

        let lib = open(path).map_err(|e| OpError::Load { path: path.to_owned(), message: e.to_string() })?;
        // SAFETY: the symbols are declared by the kernel C ABI with these signatures
        unsafe {
            let version = lib
                .get::<abi::AbiVersionFn>(b"oi_abi_version\0")
                .map_err(|_| bad("missing oi_abi_version (does the source include openinfer/kernel_abi.h?)".into()))?;
            let found = version();
            if found != abi::ABI_VERSION {
                return Err(OpError::AbiVersion { path: path.to_owned(), found, expected: abi::ABI_VERSION });
            }
            let run = *lib.get::<OpFn>(b"oi_run\0").map_err(|_| bad("missing oi_run".into()))?;
            let workspace = lib.get::<WorkspaceFn>(b"oi_workspace\0").ok().map(|f| *f);
            let init = lib.get::<InitFn>(b"oi_init\0").ok().map(|f| *f);
            let prepare = lib.get::<PrepareFn>(b"oi_prepare\0").ok().map(|f| *f);
            let destroy = lib.get::<DestroyFn>(b"oi_destroy\0").ok().map(|f| *f);
            // Never unload: the function pointers point into the library.
            std::mem::forget(lib);
            Ok(Self { path: path.to_owned(), run, workspace, init, prepare, destroy })
        }
    }
}

#[cfg(unix)]
fn open(path: &Path) -> Result<libloading::Library, libloading::Error> {
    use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
    // RTLD_NOW: report missing symbols at load time, not at the first kernel call.
    // RTLD_LOCAL: every op exports the same names (oi_run, ...); keep them apart.
    unsafe { Library::open(Some(path), RTLD_NOW | RTLD_LOCAL) }.map(Into::into)
}

#[cfg(not(unix))]
fn open(path: &Path) -> Result<libloading::Library, libloading::Error> {
    unsafe { libloading::Library::new(path) }
}
