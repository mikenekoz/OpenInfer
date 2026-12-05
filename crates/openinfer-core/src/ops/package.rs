//! Loading a kernel package: dlopen, ABI version check, read the name -> function table.

use std::collections::HashMap;
use std::ffi::CStr;
use std::path::Path;

use super::abi::{self, DestroyFn, InitFn, OpEntry, OpFn, WorkspaceFn};
use super::OpError;

/// The functions of one kernel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    pub run: OpFn,
    pub workspace: Option<WorkspaceFn>,
    pub init: Option<InitFn>,
    pub destroy: Option<DestroyFn>,
}

/// A loaded kernel package. Packages are never unloaded, so function pointers stay valid for
/// the life of the process.
#[derive(Debug)]
pub(crate) struct KernelPackage {
    pub entries: HashMap<String, Entry>,
}

impl KernelPackage {
    /// `path` should already be canonical.
    pub fn load(path: &Path) -> Result<Self, OpError> {
        let bad = |message: String| OpError::BadPackage { package: path.to_owned(), message };

        let lib = open(path).map_err(|e| OpError::Load { package: path.to_owned(), message: e.to_string() })?;
        // SAFETY: the symbols are declared by the kernel C ABI with these signatures
        let (version, package) = unsafe {
            let version = lib
                .get::<abi::AbiVersionFn>(b"oi_abi_version\0")
                .map_err(|e| bad(format!("missing oi_abi_version: {e}")))?;
            let package = lib
                .get::<abi::PackageFn>(b"oi_kernel_package\0")
                .map_err(|e| bad(format!("missing oi_kernel_package: {e}")))?;
            (*version, *package)
        };

        let found = unsafe { version() };
        if found != abi::ABI_VERSION {
            return Err(OpError::AbiVersion { package: path.to_owned(), found, expected: abi::ABI_VERSION });
        }

        let mut count = 0i32;
        let first = unsafe { package(abi::ABI_VERSION, &mut count) };
        if count < 0 || (count > 0 && first.is_null()) {
            return Err(bad(format!("oi_kernel_package returned {count} entries at {first:p}")));
        }

        let mut entries = HashMap::with_capacity(count as usize);
        if count > 0 {
            // A newer package may have a larger entry struct: step by its struct_size.
            let stride = unsafe { (*first).struct_size } as usize;
            if stride < std::mem::size_of::<OpEntry>() {
                return Err(bad(format!(
                    "entry struct_size {stride} is smaller than {}",
                    std::mem::size_of::<OpEntry>()
                )));
            }
            for i in 0..count as usize {
                // SAFETY: the package promises `count` entries of `stride` bytes each
                let e = unsafe { &*first.cast::<u8>().add(i * stride).cast::<OpEntry>() };
                if e.struct_size as usize != stride {
                    return Err(bad(format!("entry {i} has struct_size {}, expected {stride}", e.struct_size)));
                }
                if e.name.is_null() {
                    return Err(bad(format!("entry {i} has no name")));
                }
                let name = unsafe { CStr::from_ptr(e.name) }
                    .to_str()
                    .map_err(|_| bad(format!("entry {i} has a name that is not UTF-8")))?
                    .to_owned();
                let run = e.run.ok_or_else(|| bad(format!("op {name:?} has no run function")))?;
                let entry = Entry { run, workspace: e.workspace, init: e.init, destroy: e.destroy };
                if entries.insert(name.clone(), entry).is_some() {
                    return Err(bad(format!("op {name:?} appears twice")));
                }
            }
        }

        // Never unload: entries point into the library.
        std::mem::forget(lib);
        Ok(Self { entries })
    }

    /// Names in the package, sorted; used in error messages.
    pub fn names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.entries.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }
}

#[cfg(unix)]
fn open(path: &Path) -> Result<libloading::Library, libloading::Error> {
    use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
    // RTLD_NOW: report missing symbols at load time, not at the first kernel call
    unsafe { Library::open(Some(path), RTLD_NOW | RTLD_LOCAL) }.map(Into::into)
}

#[cfg(not(unix))]
fn open(path: &Path) -> Result<libloading::Library, libloading::Error> {
    unsafe { libloading::Library::new(path) }
}
