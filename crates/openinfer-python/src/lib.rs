//! openinfer._core: the Rust-side Python extension module.
//!
//! Graphs cross the boundary as JSON strings (see `openinfer_api::graph`).

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use openinfer_core::api::graph::{Bindings, Graph};
use openinfer_core::graph::resolve_ops;
use openinfer_core::ops::{Compiler, OpRegistry};

fn parse(json: &str) -> PyResult<Graph> {
    Graph::from_json(json).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Parse and validate a graph. Raises ValueError with the first problem found.
#[pyfunction]
fn validate_graph(json: &str) -> PyResult<()> {
    parse(json).map(|_| ())
}

/// Concrete shape of every tensor, by tensor id, with the step symbols bound.
#[pyfunction]
#[pyo3(signature = (json, t=None, b=None, p=None))]
fn graph_shapes(json: &str, t: Option<i64>, b: Option<i64>, p: Option<i64>) -> PyResult<Vec<Vec<i64>>> {
    parse(json)?.shapes(&Bindings { t, b, p }).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Compile (cached) and load every op the graph declares.
/// Returns (name, library path) per op, in the graph's op order.
#[pyfunction]
fn resolve_graph_ops(py: Python<'_>, json: &str) -> PyResult<Vec<(String, String)>> {
    let graph = parse(json)?;
    let err = |e: openinfer_core::ops::OpError| PyRuntimeError::new_err(e.to_string());
    let defs = py.detach(|| {
        let compiler = Compiler::detect()?;
        resolve_ops(&graph, &mut OpRegistry::new(), &compiler)
    });
    let defs = defs.map_err(err)?;
    Ok(defs.iter().map(|d| (d.name().to_owned(), d.library().display().to_string())).collect())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("GRAPH_VERSION", openinfer_core::api::graph::GRAPH_VERSION)?;
    m.add_function(wrap_pyfunction!(validate_graph, m)?)?;
    m.add_function(wrap_pyfunction!(graph_shapes, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_graph_ops, m)?)?;
    Ok(())
}
