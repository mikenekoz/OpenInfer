//! Kernel invocation primitive: compile and load the ops the Python side declares, create op
//! instances and launch them.
//!
//! ```text
//! OpDecl (from Python) ──► Compiler::compile(source) ──► one .so per op source file
//!                                                          │ OpRegistry::register
//!                                                          ▼
//!                                         OpDef (declaration + functions)
//!                                                          │ instantiate(attrs)
//!                                                          ▼
//!                                         OpInstance ──► launch(tensors, stream)
//! ```

pub(crate) mod abi;
mod compile;
mod library;

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use openinfer_api::dtype::DType;
use openinfer_api::memory::DeviceRegion;
use openinfer_api::ops::{AttrBytes, AttrError, AttrValue, OpDecl, TensorDesc};

use crate::comm::{backend, Comm};
use crate::device::{BackendError, Stream};
use library::OpLibrary;

pub use compile::Compiler;

#[derive(Debug, thiserror::Error)]
pub enum OpError {
    #[error("{0}")]
    Toolchain(String),
    #[error("failed to compile {}:\n{message}", .file.display())]
    Compile { file: PathBuf, message: String },
    #[error("failed to load op library {}: {message}", .path.display())]
    Load { path: PathBuf, message: String },
    #[error("op library {} uses kernel ABI v{found}, this framework supports v{expected}", .path.display())]
    AbiVersion { path: PathBuf, found: u32, expected: u32 },
    #[error("op library {} is malformed: {message}", .path.display())]
    BadLibrary { path: PathBuf, message: String },
    #[error("op {name:?} from {} is declared twice with different signatures", .path.display())]
    ConflictingDecl { name: String, path: PathBuf },
    #[error("op {name:?}: expected {expected} {what}, got {got}")]
    Arity { name: String, what: &'static str, expected: usize, got: usize },
    #[error("op {name:?}: {what} {index} is declared {expected}, got {got}")]
    DType { name: String, what: &'static str, index: usize, expected: DType, got: DType },
    #[error("op {name:?}: {source}")]
    Attr { name: String, source: AttrError },
    #[error("op {name:?}: init returned {code} ({})", abi::code_name(*.code))]
    Init { name: String, code: i32 },
    #[error("op {name:?}: prepare returned {code} ({})", abi::code_name(*.code))]
    Prepare { name: String, code: i32 },
    #[error("op {name:?}: launch returned {code} ({})", abi::code_name(*.code))]
    Launch { name: String, code: i32 },
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// Holds every declared op and the libraries they come from.
#[derive(Debug, Default)]
pub struct OpRegistry {
    libraries: HashMap<PathBuf, Arc<OpLibrary>>,
    ops: HashMap<(PathBuf, String), Arc<OpDef>>,
}

impl OpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Compile the declaration's source (cached) and register the op.
    pub fn register(&mut self, decl: OpDecl, compiler: &Compiler) -> Result<Arc<OpDef>, OpError> {
        let library = compiler.compile(&decl.source, &decl.link, decl.comm)?;
        self.register_library(decl, &library)
    }

    /// Register an op from an already compiled library. Each library is loaded once; the same
    /// name and library declared again with the same signature returns the existing definition.
    /// One library may be declared under several names (e.g. one per dtype it handles).
    pub fn register_library(&mut self, decl: OpDecl, library: &Path) -> Result<Arc<OpDef>, OpError> {
        let path =
            library.canonicalize().map_err(|e| OpError::Load { path: library.to_owned(), message: e.to_string() })?;

        let key = (path.clone(), decl.name.clone());
        if let Some(def) = self.ops.get(&key) {
            let d = &def.decl;
            let same = d.inputs == decl.inputs
                && d.outputs == decl.outputs
                && d.attrs == decl.attrs
                && d.inplace == decl.inplace
                && d.link == decl.link
                && d.comm == decl.comm;
            return if same { Ok(def.clone()) } else { Err(OpError::ConflictingDecl { name: decl.name, path }) };
        }

        if decl.comm && backend::loaded().is_none() {
            return Err(OpError::Load { path, message: compile::LIBRARY_FIRST.into() });
        }
        let lib = match self.libraries.get(&path) {
            Some(l) => l.clone(),
            None => {
                let l = Arc::new(OpLibrary::load(&path)?);
                self.libraries.insert(path.clone(), l.clone());
                l
            }
        };
        let def = Arc::new(OpDef { decl, lib });
        self.ops.insert(key, def.clone());
        Ok(def)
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
    lib: Arc<OpLibrary>,
}

impl OpDef {
    pub fn decl(&self) -> &OpDecl {
        &self.decl
    }

    pub fn name(&self) -> &str {
        &self.decl.name
    }

    /// The compiled library the op runs from.
    pub fn library(&self) -> &Path {
        &self.lib.path
    }

    /// Check tensors against the declaration: counts and dtypes. Done once, when an
    /// execution plan is built; [`OpInstance::launch`] does not repeat it.
    pub fn check(&self, inputs: &[TensorDesc], outputs: &[TensorDesc]) -> Result<(), OpError> {
        let check = |what, declared: &[DType], got: &[TensorDesc]| {
            if declared.len() != got.len() {
                return Err(OpError::Arity {
                    name: self.decl.name.clone(),
                    what,
                    expected: declared.len(),
                    got: got.len(),
                });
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
        let attrs =
            self.decl.attrs.pack(attrs).map_err(|source| OpError::Attr { name: self.decl.name.clone(), source })?;

        crate::device::debug_assert_current(device);
        let mut state: *mut c_void = std::ptr::null_mut();
        if let Some(init) = self.lib.init {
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
        Ok(OpInstance { def: self.clone(), attrs, state, comm: None })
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
    comm: Option<Rc<Comm>>,
}

impl OpInstance {
    /// Give the kernel the communicator of the group it was called with (`ctx->comm`).
    pub fn with_comm(mut self, comm: Rc<Comm>) -> Self {
        self.comm = Some(comm);
        self
    }

    pub fn def(&self) -> &Arc<OpDef> {
        &self.def
    }

    pub fn attrs(&self) -> &AttrBytes {
        &self.attrs
    }

    /// Workspace the kernel needs for inputs of at most these shapes (0 if it declares none).
    pub fn workspace_bytes(&self, max_inputs: &[TensorDesc]) -> u64 {
        match self.def.lib.workspace {
            Some(f) => unsafe {
                f(max_inputs.as_ptr(), max_inputs.len() as i32, self.attrs.as_ptr(), self.attrs.len()) as u64
            },
            None => 0,
        }
    }

    fn context(&self) -> abi::Context {
        abi::Context {
            struct_size: std::mem::size_of::<abi::Context>() as u32,
            comm: self.comm.as_ref().map_or(std::ptr::null(), |c| c.abi()),
            op_state: self.state,
        }
    }

    /// Let the kernel prepare for launching with these tensors (`oi_prepare`; nothing when it
    /// defines none). Outside capture, on the device thread.
    pub fn prepare(&self, inputs: &[TensorDesc], outputs: &[TensorDesc], workspace_bytes: u64) -> Result<(), OpError> {
        let Some(prepare) = self.def.lib.prepare else { return Ok(()) };
        let code = unsafe {
            prepare(
                &self.context(),
                inputs.as_ptr(),
                inputs.len() as i32,
                outputs.as_ptr(),
                outputs.len() as i32,
                self.attrs.as_ptr(),
                self.attrs.len(),
                workspace_bytes as usize,
            )
        };
        if code == abi::OI_OK {
            Ok(())
        } else {
            Err(OpError::Prepare { name: self.def.decl.name.clone(), code })
        }
    }

    /// Enqueue the kernel on `stream`. Does not wait for it.
    ///
    /// # Safety
    /// The tensors must describe live memory of the right size, accessible from the device the
    /// stream belongs to, with the dtypes the op declares ([`OpDef::check`]); outputs must not
    /// alias memory other work on the GPU is using. The memory and this instance must outlive
    /// the queued kernel: dropping the instance runs `oi_destroy` at once, so synchronize the
    /// stream first.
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
        let (ws_ptr, ws_len) = match workspace {
            Some(r) => (r.ptr() as *mut c_void, r.len() as usize),
            None => (std::ptr::null_mut(), 0),
        };
        let code = (self.def.lib.run)(
            &self.context(),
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
        if let (Some(destroy), false) = (self.def.lib.destroy, self.state.is_null()) {
            unsafe { destroy(self.state) };
        }
    }
}
