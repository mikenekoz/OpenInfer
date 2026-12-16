//! Kernel invocation primitive: what an op is (declared on the Python side) and how tensors
//! and attrs are described to it.
//!
//! The framework ships no kernels. A model author writes each op as one source file
//! implementing the kernel C ABI and declares it: a name (a label), the source file, input /
//! output dtypes and the attrs layout. openinfer-core compiles the file and loads it.

mod attrs;
mod tensor;

use std::path::PathBuf;

use crate::dtype::DType;

pub use attrs::{AttrBytes, AttrError, AttrScalar, AttrSchema, AttrType, AttrValue};
pub use tensor::{TensorDesc, TensorError, MAX_DIMS};

/// The declaration of one op, written by the model author.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpDecl {
    /// A label for errors and traces. The framework does not check it against the code.
    pub name: String,
    /// The op's source file.
    pub source: PathBuf,
    /// Dtype of each input, by position.
    pub inputs: Vec<DType>,
    /// Dtype of each output, by position.
    pub outputs: Vec<DType>,
    /// Layout of the kernel's attrs struct.
    pub attrs: AttrSchema,
    /// `(output, input)` pairs: the kernel still computes the right result when that output
    /// is the same memory as that input. The memory planner may then give both one slot (it
    /// does when the input is not needed afterwards); it never has to.
    pub inplace: Vec<(usize, usize)>,
    /// Libraries the op links against (`cublasLt` for `-lcublasLt`): names of letters, digits,
    /// `_`, `+`, `-` and `.` only.
    pub link: Vec<String>,
    /// The op communicates: each call names a communication group ([`crate::graph::Node::comm`])
    /// and the kernel gets that group's communicator in its context.
    pub comm: bool,
}

impl OpDecl {
    /// Whether the op calls NCCL, which must be loaded before the op is compiled or loaded.
    pub fn links_nccl(&self) -> bool {
        self.link.iter().any(|l| l == "nccl")
    }
}

/// Whether `name` may be given to the linker as `-l<name>`: it cannot be read as another flag.
pub fn valid_link_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('-')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '+' | '-' | '.'))
}
