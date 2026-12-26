"""OpenInfer: an LLM inference framework for production serving that is easy to extend."""

from . import _core
from ._core import Tokenizer, __version__
from .cache import CacheEntry, CacheGroup, CachePart, CacheSpec
from .comm import CommGroup
from .config import Component, HashIndex, KVManager, NoIndex, Serial, SplitScheduler, StateCheckpoints
from .dim import B, Dim, P, T
from .weights import WeightExpr, WeightManifest, concat, src, weight_manifest
from .graph import CallOffsets, Graph, Input, MemoryPlan, Module, ModuleList, Parameter, Step, StepInputs, Tensor, entry, scope, trace
from .ops import Op, op
from .collectives import all_gather, all_reduce, shift
from .placement import broadcast, split_layers
from .engine import Engine, LocalEngine
from .stage import Handle, LocalStage, Program, Stage, start
from .program import Medium, Request, generate, host, serve
from . import media
from .timeline import Trace
from .types import (
    bf16,
    bool_,
    f4e2m1,
    f8e4m3,
    f8e5m2,
    f8e8m0,
    f16,
    f32,
    i4,
    i8,
    i32,
    i64,
    u4,
    u8,
)


def components() -> list[dict]:
    """Every component of this build: dicts with slot, name, doc, defaults, extensible and crate."""
    return _core.list_components()


__all__ = [
    "__version__", "Engine", "LocalEngine", "Stage", "LocalStage", "Handle", "Program", "start",
    "serve", "host", "entry", "generate", "Request", "Medium", "media", "Tokenizer",
    "Component", "SplitScheduler", "KVManager", "HashIndex", "NoIndex", "Serial", "StateCheckpoints",
    "components",
    "Trace", "TraceSummary", "summarize_trace",
    "T", "B", "P", "Dim",
    "WeightExpr", "WeightManifest", "concat", "src", "weight_manifest",
    "CacheGroup", "CachePart", "CacheEntry", "CacheSpec",
    "CommGroup", "all_reduce", "all_gather", "shift", "broadcast", "split_layers",
    "CallOffsets", "Graph", "Input", "MemoryPlan", "Module", "ModuleList", "Op", "Parameter", "Step", "StepInputs", "Tensor",
    "op", "scope", "trace",
    "f32", "f16", "bf16", "f8e4m3", "f8e5m2", "f8e8m0", "f4e2m1",
    "i8", "u8", "i32", "i64", "i4", "u4", "bool_",
]


def __getattr__(name):
    # Imported on first use, so `python -m openinfer.summary` does not find the module already
    # loaded by the package (runpy warns about that).
    if name in ("summarize_trace", "TraceSummary"):
        from . import summary

        return getattr(summary, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

