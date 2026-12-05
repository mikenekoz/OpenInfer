//! Kernel invocation primitive: resolve Python-side op declarations against kernel packages,
//! create op instances and launch them.
//!
//! ```text
//! OpDecl (from Python) ──► OpRegistry::register ──► OpDef (declaration + functions)
//!                                                     │ instantiate(attrs)
//!                                                     ▼
//!                                                  OpInstance ──► launch(tensors, stream)
//! ```

mod abi;
mod package;

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use openinfer_api::dtype::DType;
use openinfer_api::memory::DeviceRegion;
use openinfer_api::ops::{AttrBytes, AttrError, AttrValue, OpDecl, TensorDesc};

use crate::device::{BackendError, Stream};
use package::{Entry, KernelPackage};

#[derive(Debug, thiserror::Error)]
pub enum OpError {
    #[error("failed to load kernel package {}: {message}", .package.display())]
    Load { package: PathBuf, message: String },
    #[error("kernel package {} uses kernel ABI v{found}, this framework supports v{expected}", .package.display())]
    AbiVersion { package: PathBuf, found: u32, expected: u32 },
    #[error("kernel package {} is malformed: {message}", .package.display())]
    BadPackage { package: PathBuf, message: String },
    #[error("op {name:?} not found in {} (available: {available})", .package.display())]
    NotFound { name: String, package: PathBuf, available: String },
    #[error("op {name:?} in {} is declared twice with different signatures", .package.display())]
    ConflictingDecl { name: String, package: PathBuf },
    #[error("op {name:?}: expected {expected} {what}, got {got}")]
    Arity { name: String, what: &'static str, expected: usize, got: usize },
    #[error("op {name:?}: {what} {index} is declared {expected}, got {got}")]
    DType { name: String, what: &'static str, index: usize, expected: DType, got: DType },
    #[error("op {name:?}: {source}")]
    Attr { name: String, source: AttrError },
    #[error("op {name:?}: init returned {code} ({})", abi::code_name(*.code))]
    Init { name: String, code: i32 },
    #[error("op {name:?}: launch returned {code} ({})", abi::code_name(*.code))]
    Launch { name: String, code: i32 },
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// Holds every declared op and the packages they come from.
#[derive(Debug, Default)]
pub struct OpRegistry {
    packages: HashMap<PathBuf, Arc<KernelPackage>>,
    ops: HashMap<(PathBuf, String), Arc<OpDef>>,
}

impl OpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolve a declaration: load its package (once per path), find the op by name.
    /// Declaring the same op again with the same signature returns the existing definition.
    pub fn register(&mut self, decl: OpDecl) -> Result<Arc<OpDef>, OpError> {
        let path = decl
            .package
            .canonicalize()
            .map_err(|e| OpError::Load { package: decl.package.clone(), message: e.to_string() })?;

        let key = (path.clone(), decl.name.clone());
        if let Some(def) = self.ops.get(&key) {
            let same = def.decl.inputs == decl.inputs && def.decl.outputs == decl.outputs && def.decl.attrs == decl.attrs;
            return if same {
                Ok(def.clone())
            } else {
                Err(OpError::ConflictingDecl { name: decl.name, package: path })
            };
        }

        let package = match self.packages.get(&path) {
            Some(p) => p.clone(),
            None => {
                let p = Arc::new(KernelPackage::load(&path)?);
                self.packages.insert(path.clone(), p.clone());
                p
            }
        };
        let entry = *package.entries.get(&decl.name).ok_or_else(|| OpError::NotFound {
            name: decl.name.clone(),
            package: path.clone(),
            available: package.names().join(", "),
        })?;

        let def = Arc::new(OpDef { decl, entry, _package: package });
        self.ops.insert(key, def.clone());
        Ok(def)
    }

    /// A registered op, by package path and name.
    pub fn get(&self, package: &Path, name: &str) -> Option<Arc<OpDef>> {
        let path = package.canonicalize().ok()?;
        self.ops.get(&(path, name.to_owned())).cloned()
    }

    /// Number of registered ops.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

/// A resolved op: the Python-side declaration plus the kernel's functions.
#[derive(Debug)]
pub struct OpDef {
    decl: OpDecl,
    entry: Entry,
    _package: Arc<KernelPackage>,
}

impl OpDef {
    pub fn decl(&self) -> &OpDecl {
        &self.decl
    }

    pub fn name(&self) -> &str {
        &self.decl.name
    }

    /// Check tensors against the declaration: counts and dtypes. Done once, when an
    /// execution plan is built; [`OpInstance::launch`] does not repeat it.
    pub fn check(&self, inputs: &[TensorDesc], outputs: &[TensorDesc]) -> Result<(), OpError> {
        let check = |what, declared: &[DType], got: &[TensorDesc]| {
            if declared.len() != got.len() {
                return Err(OpError::Arity { name: self.decl.name.clone(), what, expected: declared.len(), got: got.len() });
            }
            for (index, (&expected, t)) in declared.iter().zip(got).enumerate() {
                if t.dtype() != expected {
                    return Err(OpError::DType { name: self.decl.name.clone(), what, index, expected, got: t.dtype() });
                }
            }
            Ok(())
        };
        check("input", &self.decl.inputs, inputs)?;
        check("output", &self.decl.outputs, outputs)
    }

    /// Create an instance with these attrs values on `device`, calling the kernel's init.
    pub fn instantiate<K: AsRef<str>>(
        self: &Arc<Self>,
        device: u32,
        attrs: impl IntoIterator<Item = (K, AttrValue)>,
    ) -> Result<OpInstance, OpError> {
        let attrs = self
            .decl
            .attrs
            .pack(attrs)
            .map_err(|source| OpError::Attr { name: self.decl.name.clone(), source })?;

        crate::device::debug_assert_current(device);
        let mut state: *mut c_void = std::ptr::null_mut();
        if let Some(init) = self.entry.init {
            let args = abi::InitArgs {
                struct_size: std::mem::size_of::<abi::InitArgs>() as u32,
                device: device as i32,
                attrs: attrs.as_ptr(),
                attrs_len: attrs.len(),
            };
            let code = unsafe { init(&args, &mut state) };
            if code != abi::OI_OK {
                return Err(OpError::Init { name: self.decl.name.clone(), code });
            }
        }
        Ok(OpInstance { def: self.clone(), attrs, state })
    }
}

/// One use of an op: fixed attrs and the kernel's private state. Destroyed on drop.
///
/// `!Send`: created, launched and destroyed on the device thread (design doc 3.2).
///
/// ```compile_fail
/// fn needs_send<T: Send>() {}
/// needs_send::<openinfer_core::ops::OpInstance>();
/// ```
#[derive(Debug)]
pub struct OpInstance {
    def: Arc<OpDef>,
    attrs: AttrBytes,
    state: *mut c_void,
}

impl OpInstance {
    pub fn def(&self) -> &Arc<OpDef> {
        &self.def
    }

    pub fn attrs(&self) -> &AttrBytes {
        &self.attrs
    }

    /// Workspace the kernel needs for inputs of at most these shapes (0 if it declares none).
    pub fn workspace_bytes(&self, max_inputs: &[TensorDesc]) -> u64 {
        match self.def.entry.workspace {
            Some(f) => unsafe { f(max_inputs.as_ptr(), max_inputs.len() as i32, self.attrs.as_ptr(), self.attrs.len()) as u64 },
            None => 0,
        }
    }

    /// Enqueue the kernel on `stream`. Does not wait for it.
    ///
    /// # Safety
    /// The tensors must describe live memory of the right size, accessible from the device the
    /// stream belongs to, with the dtypes the op declares ([`OpDef::check`]); outputs must not
    /// alias memory other work on the GPU is using.
    pub unsafe fn launch(
        &self,
        inputs: &[TensorDesc],
        outputs: &mut [TensorDesc],
        workspace: Option<&DeviceRegion>,
        stream: &Stream,
    ) -> Result<(), OpError> {
        let decl = &self.def.decl;
        if inputs.len() != decl.inputs.len() || outputs.len() != decl.outputs.len() {
            let (what, expected, got) = if inputs.len() != decl.inputs.len() {
                ("input", decl.inputs.len(), inputs.len())
            } else {
                ("output", decl.outputs.len(), outputs.len())
            };
            return Err(OpError::Arity { name: decl.name.clone(), what, expected, got });
        }
        let ctx = abi::Context {
            struct_size: std::mem::size_of::<abi::Context>() as u32,
            comm: std::ptr::null_mut(),
            op_state: self.state,
        };
        let (ws_ptr, ws_len) = match workspace {
            Some(r) => (r.ptr() as *mut c_void, r.len() as usize),
            None => (std::ptr::null_mut(), 0),
        };
        let code = (self.def.entry.run)(
            &ctx,
            inputs.as_ptr(),
            inputs.len() as i32,
            outputs.as_mut_ptr(),
            outputs.len() as i32,
            self.attrs.as_ptr(),
            self.attrs.len(),
            ws_ptr,
            ws_len,
            stream.as_raw(),
        );
        if code == abi::OI_OK {
            Ok(())
        } else {
            Err(OpError::Launch { name: decl.name.clone(), code })
        }
    }
}

impl Drop for OpInstance {
    fn drop(&mut self) {
        if let (Some(destroy), false) = (self.def.entry.destroy, self.state.is_null()) {
            unsafe { destroy(self.state) };
        }
    }
}
