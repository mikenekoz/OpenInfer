//! Python binding for offline trace summaries.

use std::path::PathBuf;

use openinfer_core::trace::summary::{summarize, SummaryError};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

#[pyfunction]
pub fn summarize_trace(py: Python<'_>, path: PathBuf) -> PyResult<(String, String)> {
    py.detach(|| -> Result<(String, String), SummaryError> {
        let summary = summarize(&path)?;
        let json = serde_json::to_string(&summary).map_err(|e| SummaryError::Format(e.to_string()))?;
        Ok((json, summary.to_string()))
    })
    .map_err(|e| match e {
        SummaryError::Io(msg) => PyOSError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    })
}
