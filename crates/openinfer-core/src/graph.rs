//! Graph-level kernel mechanisms.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use openinfer_api::graph::Graph;

use crate::ops::{Compiler, OpDef, OpError, OpRegistry};

/// Compile every op source the graph uses (in parallel, cached) and register its ops. The
/// result is indexed like [`Graph::ops`], so `node.op` indexes it directly.
pub fn resolve_ops(graph: &Graph, registry: &mut OpRegistry, compiler: &Compiler) -> Result<Vec<Arc<OpDef>>, OpError> {
    let mut sources: Vec<&PathBuf> = graph.ops().iter().map(|d| &d.source).collect();
    sources.sort();
    sources.dedup();
    let built: Vec<Result<PathBuf, OpError>> = std::thread::scope(|s| {
        let jobs: Vec<_> = sources.iter().map(|src| s.spawn(move || compiler.compile(src))).collect();
        jobs.into_iter().map(|j| j.join().expect("op compilation panicked")).collect()
    });
    let mut libraries = HashMap::with_capacity(sources.len());
    for (src, lib) in sources.into_iter().zip(built) {
        libraries.insert(src, lib?);
    }
    graph.ops().iter().map(|decl| registry.register_library(decl.clone(), &libraries[&decl.source])).collect()
}
