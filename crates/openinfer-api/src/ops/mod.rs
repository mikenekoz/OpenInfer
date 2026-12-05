//! Kernel invocation primitive: what an op is (declared on the Python side) and how tensors
//! and attrs are described to it.
//!
//! The framework ships no kernels. A model author writes a kernel package (a shared library
//! exporting the kernel C ABI) and declares each kernel they use: its name in the package, the
//! package path, input / output dtypes and the attrs layout. The kernel loader in
//! openinfer-core resolves these declarations against the packages.

mod attrs;
mod tensor;

use std::path::PathBuf;

use crate::dtype::DType;

pub use attrs::{AttrBytes, AttrError, AttrScalar, AttrSchema, AttrType, AttrValue};
pub use tensor::{TensorDesc, TensorError, MAX_DIMS};

/// The declaration of one kernel, written by the model author.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpDecl {
    /// Name of the kernel inside its package.
    pub name: String,
    /// Path of the kernel package (shared library).
    pub package: PathBuf,
    /// Dtype of each input, by position.
    pub inputs: Vec<DType>,
    /// Dtype of each output, by position.
    pub outputs: Vec<DType>,
    /// Layout of the kernel's attrs struct.
    pub attrs: AttrSchema,
}
