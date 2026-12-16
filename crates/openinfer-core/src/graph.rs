//! Graph-level kernel mechanisms.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use openinfer_api::graph::Graph;

use crate::comm::backend;
use crate::ops::{Compiler, OpDef, OpError, OpRegistry};

/// Compile every op source the graph uses (in parallel, cached) and register its ops. The
/// result is indexed like [`Graph::ops`], so `node.op` indexes it directly. The collective
/// library is loaded first when an op communicates.
pub fn resolve_ops(graph: &Graph, registry: &mut OpRegistry, compiler: &Compiler) -> Result<Vec<Arc<OpDef>>, OpError> {
    if graph.ops().iter().any(|d| d.comm) {
        backend::load().map_err(|e| OpError::Toolchain(e.to_string()))?;
    }
    // one build per source and what it is linked with
    let mut builds: Vec<(&PathBuf, &[String], bool)> =
        graph.ops().iter().map(|d| (&d.source, d.link.as_slice(), d.comm)).collect();
    builds.sort();
    builds.dedup();
    let built: Vec<Result<PathBuf, OpError>> = std::thread::scope(|s| {
        let jobs: Vec<_> =
            builds.iter().map(|&(src, link, comm)| s.spawn(move || compiler.compile(src, link, comm))).collect();
        jobs.into_iter().map(|j| j.join().expect("op compilation panicked")).collect()
    });
    let mut libraries = HashMap::with_capacity(builds.len());
    for (key, lib) in builds.into_iter().zip(built) {
        libraries.insert(key, lib?);
    }
    graph
        .ops()
        .iter()
        .map(|decl| {
            registry.register_library(decl.clone(), &libraries[&(&decl.source, decl.link.as_slice(), decl.comm)])
        })
        .collect()
}
