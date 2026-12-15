//! `openinfer._core` with `my-index` compiled in.

use pyo3::prelude::*;

// link the component crates, which registers their components
use my_index as _;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    openinfer_python::init_module(m)
}
