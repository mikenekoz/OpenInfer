//! openinfer._core: the Rust-side Python extension module.
//!
//! Everything crosses the boundary as JSON strings: graphs, cache specs (`openinfer_api::graph`,
//! `openinfer_api::cache`) and the archive that holds them with the engine's config tree
//! (`openinfer_core::config`).

mod engine;
#[cfg(unix)]
mod program;
mod rank;
mod serve;
mod summary;

use pyo3::buffer::{PyBuffer, ReadOnlyCell};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use openinfer_core::api::cache::CacheSpec;
use openinfer_core::api::graph::{Bindings, Graph};
use openinfer_core::api::registry::Registry;
use openinfer_core::api::weights::WeightManifest;
use openinfer_core::engine::build::compile_ops;
use openinfer_core::memory::plan_activations;
use openinfer_core::weights::Checkpoint;
use openinfer_server::tokenizer::TextTokenizer;

fn parse(json: &str) -> PyResult<Graph> {
    Graph::from_json(json).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn parse_cache(json: &str) -> PyResult<CacheSpec> {
    CacheSpec::from_json(json).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The tokenizer of a checkpoint, as the server uses it.
#[pyclass(frozen, module = "openinfer")]
struct Tokenizer(TextTokenizer);

#[pymethods]
impl Tokenizer {
    #[new]
    fn new(checkpoint: std::path::PathBuf) -> PyResult<Self> {
        TextTokenizer::from_dir(&checkpoint).map(Self).map_err(engine::value_err)
    }

    /// The tokens of `text`. Special tokens written out in it count as such; none are added.
    fn encode(&self, text: &str) -> PyResult<Vec<u32>> {
        self.0.encode(text, false).map_err(engine::value_err)
    }

    /// The text of `tokens`, special ones written out.
    fn decode(&self, tokens: Vec<u32>) -> PyResult<String> {
        self.0.decode(&tokens, false).map_err(engine::value_err)
    }
}

/// Parse an archive (the JSON `oi.Engine` describes; openinfer_core::config), fill in every
/// default and check all that needs neither the GPU nor the checkpoint files. Returns the resolved
/// archive as compact JSON. Raises ValueError "<path>: <message>".
#[pyfunction]
fn resolve_config(archive_json: &str) -> PyResult<String> {
    serve::resolve_archive(archive_json).map_err(engine::value_err)
}

/// Check that resolved archives, one for each rank of an engine, fit together. `groups`: who talks to
/// whom, as JSON. Raises ValueError.
#[pyfunction]
fn check_ranks(archives: Vec<String>, groups: &str) -> PyResult<()> {
    let table = serde_json::from_str(groups).map_err(engine::value_err)?;
    let ranks = archives.iter().map(|a| openinfer_core::config::resolve(a)).collect::<Result<Vec<_>, _>>();
    let ranks = ranks.map_err(engine::value_err)?;
    openinfer_core::config::check_ranks(&ranks.iter().collect::<Vec<_>>(), &table).map_err(engine::value_err)
}

#[pyfunction]
fn check_stage_ranks(archives: Vec<String>, groups: &str) -> PyResult<()> {
    let table = serde_json::from_str(groups).map_err(engine::value_err)?;
    let stages = archives
        .iter()
        .map(|a| openinfer_core::stage::resolve_stage(a))
        .collect::<Result<Vec<_>, _>>()
        .map_err(engine::value_err)?;
    let graphs = stages.iter().map(|s| s.signature.graph()).collect::<Vec<_>>();
    let mut inputs = std::collections::BTreeMap::new();
    let mut has_items = false;
    for (pos, s) in stages.iter().enumerate() {
        let g = graphs[pos];
        for (name, per_item) in s.signature.input_names() {
            has_items |= per_item;
            let t = g.inputs().find(|(n, _)| *n == name).unwrap().1;
            if inputs.insert(name, &g.tensors()[t]).is_some_and(|other| other != &g.tensors()[t]) {
                return Err(engine::value_err(format!("stage input {name:?} differs on rank {pos}")));
            }
        }
        let outputs = |g: &openinfer_core::api::graph::Graph| {
            g.outputs()
                .iter()
                .map(|(n, &i)| (n.clone(), g.tensors()[i].shape.clone(), g.tensors()[i].dtype))
                .collect::<Vec<_>>()
        };
        if outputs(g) != outputs(graphs[0]) {
            return Err(engine::value_err(format!(
                "stage outputs on rank {pos} must match rank 0 in name, shape and dtype"
            )));
        }
    }
    if !has_items {
        return Err(engine::value_err("no input has a first dimension of P"));
    }
    openinfer_core::api::comm::check_order(&graphs, &table).map_err(engine::value_err)
}

/// Every component registered in this build: a list of dicts (slot, extensible, name, doc, crate,
/// defaults), sorted by slot, then name.
#[pyfunction]
fn list_components(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let components = Registry::global().map_err(engine::value_err)?.components();
    let json = serde_json::to_string(&components).expect("plain data");
    py.import("json")?.call_method1("loads", (json,))
}

/// Parse and validate a graph, and with a cache spec, check every cache tensor against it.
/// Raises ValueError with the first problem found.
#[pyfunction]
#[pyo3(signature = (json, cache=None))]
fn validate_graph(json: &str, cache: Option<&str>) -> PyResult<()> {
    let graph = parse(json)?;
    if let Some(cache) = cache {
        graph.resolve_caches(&parse_cache(cache)?).map_err(|e| PyValueError::new_err(e.to_string()))?;
    } else if let Some((id, _)) = graph.caches().next() {
        return Err(PyValueError::new_err(format!("tensor {id} is a cache tensor but there is no cache spec")));
    }
    Ok(())
}

/// Parse and validate a cache spec. Raises ValueError with the first problem found.
#[pyfunction]
fn validate_cache_spec(json: &str) -> PyResult<()> {
    parse_cache(json).map(|_| ())
}

fn parse_manifest(json: &str) -> PyResult<WeightManifest> {
    WeightManifest::from_json(json).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Parse a weight manifest and check its structure.
#[pyfunction]
fn validate_weight_manifest(json: &str) -> PyResult<()> {
    parse_manifest(json).map(|_| ())
}

/// Check a weight manifest against a checkpoint's headers (no tensor data is read). Returns
/// the unused checkpoint tensors counted by name prefix.
#[pyfunction]
fn check_weight_manifest(json: &str, checkpoint: &str) -> PyResult<Vec<(String, usize)>> {
    let manifest = parse_manifest(json)?;
    let ckpt = Checkpoint::open(std::path::Path::new(checkpoint)).map_err(|e| PyValueError::new_err(e.to_string()))?;
    openinfer_core::weights::check_sources(&manifest, &ckpt).map_err(|e| PyValueError::new_err(e.to_string()))?;
    manifest
        .infer(&|k| ckpt.get(k).map(|e| (e.shape.clone(), e.dtype)))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(openinfer_core::weights::unused(&manifest, &ckpt).into_iter().collect())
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
    let defs = py.detach(|| compile_ops(&graph));
    let defs = defs.map_err(err)?;
    Ok(defs.iter().map(|d| (d.name().to_owned(), d.library().display().to_string())).collect())
}

/// Plan the activation region for steps with 1 <= symbol <= the given maximum (no
/// workspaces). Returns (size, lower_bound, slots by tensor id as (offset, capacity) or
/// None, in-place pairs as (node, output, input)).
#[pyfunction]
#[pyo3(signature = (json, t=None, b=None, p=None))]
#[allow(clippy::type_complexity)]
fn plan_memory(
    json: &str,
    t: Option<i64>,
    b: Option<i64>,
    p: Option<i64>,
) -> PyResult<(u64, u64, Vec<Option<(u64, u64)>>, Vec<(usize, usize, usize)>)> {
    let graph = parse(json)?;
    let plan =
        plan_activations(&graph, &Bindings { t, b, p }, &[]).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let slots = plan.tensors.iter().map(|s| s.map(|s| (s.offset, s.capacity))).collect();
    let pairs = plan.inplace.iter().map(|x| (x.node, x.output, x.input)).collect();
    Ok((plan.size, plan.lower_bound, slots, pairs))
}

/// f32 values as bf16, rounded to nearest, ties to even (numpy has no bf16). `data`: their bytes.
#[pyfunction]
fn bf16_from_f32<'py>(py: Python<'py>, data: PyBuffer<u8>) -> PyResult<Bound<'py, PyBytes>> {
    let convert = |x: &[ReadOnlyCell<u8>; 4]| {
        let x = u32::from_le_bytes(x.each_ref().map(ReadOnlyCell::get));
        // the upper half, rounded; a NaN could round into another number
        let nan = (x & 0x7fff_ffff) > 0x7f80_0000;
        let rounded = (x.wrapping_add(0x7fff + ((x >> 16) & 1)) >> 16) as u16;
        if nan { 0x7fc0 } else { rounded }.to_le_bytes()
    };
    let data = data.as_slice(py).ok_or_else(|| PyValueError::new_err("the values must be contiguous"))?;
    let data = data.as_chunks::<4>().0;
    PyBytes::new_with(py, 2 * data.len(), |out| {
        out.as_chunks_mut::<2>().0.iter_mut().zip(data).for_each(|(to, x)| *to = convert(x));
        Ok(())
    })
}

#[cfg(feature = "pymodule")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    init_module(m)
}

/// Fill in `openinfer._core`. A distribution that links its own components calls this from its
/// own `#[pymodule] fn _core` (with this crate's `pymodule` feature off).
pub fn init_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("CUDA", cfg!(feature = "cuda"))?;
    m.add_class::<Tokenizer>()?;
    m.add_class::<engine::LocalEngine>()?;
    m.add_class::<rank::Rank>()?;
    #[cfg(unix)]
    {
        m.add_class::<program::Front>()?;
        m.add_class::<program::Request>()?;
        m.add_function(wrap_pyfunction!(program::check_program, m)?)?;
        m.add_function(wrap_pyfunction!(program::run_program_rank, m)?)?;
        m.add("PROGRAM_VERSION", openinfer_server::program::PROGRAM_VERSION)?;
    }
    m.add_function(wrap_pyfunction!(check_stage_ranks, m)?)?;
    m.add_function(wrap_pyfunction!(rank::resolve_stage, m)?)?;
    m.add_function(wrap_pyfunction!(rank::stage_shapes, m)?)?;
    m.add_function(wrap_pyfunction!(bf16_from_f32, m)?)?;
    m.add("STAGE_VERSION", openinfer_core::stage::STAGE_VERSION)?;
    m.add("ARCHIVE_VERSION", openinfer_core::config::ARCHIVE_VERSION)?;
    m.add_function(wrap_pyfunction!(resolve_config, m)?)?;
    m.add_function(wrap_pyfunction!(check_ranks, m)?)?;
    m.add_function(wrap_pyfunction!(list_components, m)?)?;
    m.add("GRAPH_VERSION", openinfer_core::api::graph::GRAPH_VERSION)?;
    m.add("CACHE_SPEC_VERSION", openinfer_core::api::cache::CACHE_SPEC_VERSION)?;
    m.add_function(wrap_pyfunction!(validate_graph, m)?)?;
    m.add_function(wrap_pyfunction!(validate_cache_spec, m)?)?;
    m.add_function(wrap_pyfunction!(validate_weight_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(check_weight_manifest, m)?)?;
    m.add("WEIGHT_MANIFEST_VERSION", openinfer_core::api::weights::WEIGHT_MANIFEST_VERSION)?;
    m.add_function(wrap_pyfunction!(graph_shapes, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_graph_ops, m)?)?;
    m.add_function(wrap_pyfunction!(plan_memory, m)?)?;
    m.add_function(wrap_pyfunction!(serve::serve_worker, m)?)?;
    m.add_function(wrap_pyfunction!(summary::summarize_trace, m)?)?;
    Ok(())
}
