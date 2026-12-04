use pyo3::prelude::*;

/// openinfer._core：Rust 侧的 Python 扩展模块。
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
