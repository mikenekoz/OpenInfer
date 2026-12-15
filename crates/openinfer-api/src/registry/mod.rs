//! Composition (docs/design.md 2.2–2.3): the config tree, the registry of components, and the
//! phases that turn a config tree into an object tree.
//!
//! # The model
//!
//! - A **slot** is a place in the config tree that a component fills, for example
//!   `engine.kv.index`. Each slot is a marker type implementing [`SlotKind`], declared once by
//!   the owner of the interface: what building one of its nodes produces ([`SlotKind::Output`])
//!   and what the parent passes in ([`SlotKind::Ctx`]). While a slot has a single
//!   implementation its output is a concrete type and [`SlotKind::EXTENSIBLE`] is false; once a
//!   second implementation appears the output becomes a trait object, and the config format does
//!   not change (traits on demand, design.md 2.2).
//! - A **component** is a registered implementation of a slot ([`Component`]): a name unique
//!   within its slot, a typed config (serde), validation, declared capabilities, its child slots
//!   and a factory.
//! - A **node** of the config tree is a JSON object whose reserved key `"component"` holds the
//!   registered name; every other key is a parameter. A parameter whose value is a node is a
//!   child. In Rust a child field has type [`Slot<S>`]; lists (`Vec<Slot<S>>`), optional
//!   children (`Option<Slot<S>>`) and children inside plain structs work through serde as usual.
//!
//! ```json
//! {"component": "kv_manager", "state_units": 48,
//!  "index": {"component": "hash"},
//!  "checkpoints": {"per_request": 2, "spacing": 256}}
//! ```
//!
//! # Phases
//!
//! 1. **Parse** ([`parse_str`], [`parse_value`]; pure, cheap, no device): deserializing a struct
//!    that contains `Slot<S>` fields looks every `"component"` up in the registry and
//!    deserializes the node's other keys into that component's `Config`: unknown keys are errors,
//!    omitted optional ones take their serde defaults. Errors carry the full path from the root
//!    of what is parsed, through nested nodes and list indices.
//! 2. **Check** ([`check`]): walk every node, including the ones filled in by defaults, run each
//!    component's [`Component::validate`] against the [`Env`] (graph, cache spec, limits), then
//!    check that every capability a node needs is provided by the environment or by some node.
//! 3. **Build** (on the device thread): a parent's factory calls [`Slot::build`] on each child
//!    when it is ready to, passing that slot's context. The root of the engine tree is a plain
//!    struct owned by openinfer-core (it is the kernel's coordinator, not a component); its
//!    factory is `build_engine`.
//!
//! Serializing a parsed tree writes every node back with all its parameters, defaults included:
//! the resolved form that archives store. Parsing a resolved tree gives the same tree.
//!
//! # Registration
//!
//! [`register_component!`] submits a [`Registration`] through `inventory`: a component compiled
//! into the binary is available, with no list to edit. A crate none of whose items is referenced
//! is not linked at all, so a distribution names each component crate (`use my_tier as _;`).
//! [`Registry::global`] collects the registrations once and rejects two components with the same
//! name in the same slot, naming both crates. Tests build an isolated [`Registry`] with
//! [`Registry::register`] and parse with it.
//!
//! # Writing a component
//!
//! ```ignore
//! #[derive(Serialize, Deserialize)]
//! #[serde(deny_unknown_fields)]
//! pub struct RadixConfig {
//!     #[serde(default = "default_fanout")]
//!     pub fanout: u32,
//! }
//!
//! impl Component for RadixIndex {
//!     const NAME: &'static str = "my_radix";
//!     const DOC: &'static str = "Radix tree over block keys";
//!     type Slot = PrefixIndexSlot;
//!     type Config = RadixConfig;
//!
//!     fn build(cfg: RadixConfig, _: &mut BuildEnv<'_>) -> Result<Box<dyn PrefixIndex>, BuildError> {
//!         Ok(Box::new(RadixIndex::new(cfg.fanout)))
//!     }
//! }
//! register_component!(RadixIndex);
//! ```
//!
//! Rules for a `Config`: a struct with named fields (an empty one is `struct X {}`, not a unit
//! struct), `#[serde(deny_unknown_fields)]`, field-level `#[serde(default = ...)]` on optional
//! fields only (a struct-level `#[serde(default)]` would turn a missing required field into
//! zero), no field called `component`, and values that serialize to JSON. A derived default that
//! depends on other parameters or on the machine (say, `4 * max_rows`) is an `Option` whose
//! `None` means "auto": it stays `null` in the resolved tree.

use std::any::{Any, TypeId};
use std::fmt;
use std::marker::PhantomData;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::cache::CacheSpec;
use crate::graph::Graph;
use crate::trace::Tracer;

#[doc(hidden)]
pub use inventory as __inventory;

#[cfg(test)]
mod tests;

/// A slot of the config tree. Implemented by a marker type, once, next to the interface the slot
/// builds (`PrefixIndexSlot` next to `PrefixIndex`).
pub trait SlotKind: 'static {
    /// Shown in errors and listings: `prefix_index`.
    const NAME: &'static str;
    /// Whether the slot builds a trait object that third parties can implement. False for a slot
    /// whose output is still a concrete built-in type (traits on demand): its config format is
    /// fixed, but implementing it means producing that concrete type.
    const EXTENSIBLE: bool;
    /// What building a node of this slot produces: `Box<dyn PrefixIndex>`, or a concrete type.
    type Output;
    /// What the parent passes to the factory: what the child may use and nothing more (a prefix
    /// index never sees the device arena).
    type Ctx<'a>;
}

/// A registered implementation of a slot. See the module docs for an example.
pub trait Component: 'static {
    /// Unique within the slot. Lowercase ASCII letters, digits and `_`.
    const NAME: &'static str;
    /// One line for listings (`python -m openinfer components`).
    const DOC: &'static str;
    type Slot: SlotKind;
    type Config: Serialize + DeserializeOwned + Send + Sync + 'static;

    /// Checks against the environment, run before anything is built. The message names what is
    /// wrong; [`check`] prefixes it with the node's path.
    fn validate(cfg: &Self::Config, env: &Env<'_>) -> Result<(), String> {
        let _ = (cfg, env);
        Ok(())
    }

    /// Capabilities this node needs from the environment or from another node:
    /// `<domain>.<name>`, lowercase (`feature.cuda`, `exec.layer_sync`).
    fn needs(cfg: &Self::Config) -> Vec<&'static str> {
        let _ = cfg;
        Vec::new()
    }

    /// Capabilities this node provides to the others.
    fn provides(cfg: &Self::Config) -> Vec<&'static str> {
        let _ = cfg;
        Vec::new()
    }

    /// Visit each child node with its key: `visit("index", &cfg.index)`. A list element's key is
    /// `"tiers[1]"`; an absent optional child is not visited. Leaves keep the default.
    fn children(cfg: &Self::Config, visit: &mut dyn FnMut(&str, &dyn Node)) {
        let _ = (cfg, visit);
    }

    /// The factory. Called by the parent's factory through [`Slot::build`].
    fn build(
        cfg: Self::Config,
        ctx: &mut <Self::Slot as SlotKind>::Ctx<'_>,
    ) -> Result<<Self::Slot as SlotKind>::Output, BuildError>;
}

/// What validation can see: the model and the engine's limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct Env<'a> {
    pub graph: &'a Graph,
    pub cache: &'a CacheSpec,
    /// Longest request (prompt and output).
    pub max_seq_len: u32,
    /// Most tokens in one step (`T`).
    pub max_tokens: u32,
    /// Most rows in one step (`B`).
    pub max_rows: u32,
    /// Bytes of device memory for the engine.
    pub memory: u64,
}

impl<'a> Env<'a> {
    pub fn new(
        graph: &'a Graph,
        cache: &'a CacheSpec,
        max_seq_len: u32,
        max_tokens: u32,
        max_rows: u32,
        memory: u64,
    ) -> Self {
        Self { graph, cache, max_seq_len, max_tokens, max_rows, memory }
    }
}

/// Read-only facts every factory may use, embedded in (or used as) slot contexts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct BuildEnv<'a> {
    /// The engine's tracer.
    pub tracer: &'a Tracer,
    /// This process's rank (0 in M0).
    pub rank: u32,
    /// Ranks in the instance (1 in M0).
    pub world_size: u32,
}

impl<'a> BuildEnv<'a> {
    /// Rank 0 of 1.
    pub fn new(tracer: &'a Tracer) -> Self {
        Self { tracer, rank: 0, world_size: 1 }
    }
}

/// A factory failed.
#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    /// The configuration, graph, spec, manifest or checkpoint is wrong (a user error).
    #[error("{0}")]
    Config(String),
    /// The device failed (CUDA, out of memory, ...).
    #[error("{0}")]
    Device(String),
}

/// A config tree that does not parse or check. `path` is dotted with list indices
/// (`engine.kv.index`, `tiers[1].size`); empty for the root.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{}", display_config_error(path, message))]
pub struct ConfigError {
    pub path: String,
    pub message: String,
}

fn display_config_error(path: &str, message: &str) -> String {
    if path.is_empty() {
        message.to_owned()
    } else {
        format!("{path}: {message}")
    }
}

/// Two components registered under one name in one slot.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("component {name:?} is registered twice in slot {slot}: by crate {first} and by crate {second}")]
pub struct RegistryError {
    pub slot: &'static str,
    pub name: &'static str,
    pub first: &'static str,
    pub second: &'static str,
}

/// A node of the config tree as [`check`] and [`Component::children`] see it, whatever its slot.
/// Implemented by [`Slot<S>`].
pub trait Node {
    /// The registered name.
    fn component(&self) -> &'static str;
    /// The slot's [`SlotKind::NAME`].
    fn slot(&self) -> &'static str;
    fn validate(&self, env: &Env<'_>) -> Result<(), String>;
    fn needs(&self) -> Vec<&'static str>;
    fn provides(&self) -> Vec<&'static str>;
    fn children(&self, visit: &mut dyn FnMut(&str, &dyn Node));
}

/// A parsed node of slot `S`: the component and its typed config, ready to build.
///
/// `Send + Sync` whatever `S::Output` is (an engine is `!Send`, its config is not).
/// `Deserialize` reads `"component"`, looks it up among the components of slot `S` in the
/// registry of the current [`parse_str`] / [`parse_value`] call (or [`Registry::global`] outside
/// one) and deserializes the other keys into that component's config. `Serialize` writes
/// `"component"` first, then every parameter (defaults included).
pub struct Slot<S: SlotKind> {
    node: Box<dyn Configured<S>>,
}

impl<S: SlotKind> Slot<S> {
    /// A node of component `C` with `cfg`, without the registry (defaults in code:
    /// `#[serde(default = "default_index")]` with `fn default_index() -> Slot<..> { Slot::of::<HashIndex>(HashConfig {}) }`).
    pub fn of<C: Component<Slot = S>>(cfg: C::Config) -> Self {
        Self { node: Box::new(Typed::<C> { cfg }) }
    }

    /// The registered name of its component.
    pub fn component(&self) -> &'static str {
        self.node.component()
    }

    /// Run the component's factory. An error is prefixed with the slot and component:
    /// `prefix_index "my_radix": <message>`, keeping its kind.
    pub fn build(self, ctx: &mut S::Ctx<'_>) -> Result<S::Output, BuildError> {
        let _ = ctx;
        todo!()
    }
}

impl<S: SlotKind> Node for Slot<S> {
    fn component(&self) -> &'static str {
        self.node.component()
    }

    fn slot(&self) -> &'static str {
        S::NAME
    }

    fn validate(&self, env: &Env<'_>) -> Result<(), String> {
        let _ = env;
        todo!()
    }

    fn needs(&self) -> Vec<&'static str> {
        todo!()
    }

    fn provides(&self) -> Vec<&'static str> {
        todo!()
    }

    fn children(&self, visit: &mut dyn FnMut(&str, &dyn Node)) {
        let _ = visit;
        todo!()
    }
}

impl<S: SlotKind> fmt::Debug for Slot<S> {
    /// `kv_manager {"state_units":48,...}`: the component and its parameters as JSON.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let _ = f;
        todo!()
    }
}

impl<S: SlotKind> Serialize for Slot<S> {
    fn serialize<Z: Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
        let _ = serializer;
        todo!()
    }
}

impl<'de, S: SlotKind> Deserialize<'de> for Slot<S> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let _ = deserializer;
        todo!()
    }
}

/// The type-erased node a [`Slot`] holds. Internal: the implementation may reshape it.
trait Configured<S: SlotKind>: Send + Sync {
    fn component(&self) -> &'static str;
    /// The parameters (no `"component"` key), defaults included.
    fn params(&self) -> Result<Map<String, Value>, String>;
    fn validate(&self, env: &Env<'_>) -> Result<(), String>;
    fn needs(&self) -> Vec<&'static str>;
    fn provides(&self) -> Vec<&'static str>;
    fn children(&self, visit: &mut dyn FnMut(&str, &dyn Node));
    fn build(self: Box<Self>, ctx: &mut S::Ctx<'_>) -> Result<S::Output, BuildError>;
}

/// The node of component `C`.
struct Typed<C: Component> {
    cfg: C::Config,
}

impl<C: Component> Configured<C::Slot> for Typed<C> {
    fn component(&self) -> &'static str {
        C::NAME
    }

    fn params(&self) -> Result<Map<String, Value>, String> {
        todo!()
    }

    fn validate(&self, env: &Env<'_>) -> Result<(), String> {
        C::validate(&self.cfg, env)
    }

    fn needs(&self) -> Vec<&'static str> {
        C::needs(&self.cfg)
    }

    fn provides(&self) -> Vec<&'static str> {
        C::provides(&self.cfg)
    }

    fn children(&self, visit: &mut dyn FnMut(&str, &dyn Node)) {
        C::children(&self.cfg, visit)
    }

    fn build(self: Box<Self>, ctx: &mut <C::Slot as SlotKind>::Ctx<'_>) -> Result<<C::Slot as SlotKind>::Output, BuildError> {
        C::build(self.cfg, ctx)
    }
}

/// What [`register_component!`] submits. Built in a `const` context, so it holds plain function
/// pointers to the component's generic code.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Registration {
    slot: fn() -> TypeId,
    slot_name: &'static str,
    extensible: bool,
    name: &'static str,
    doc: &'static str,
    krate: &'static str,
    /// Deserialize the parameters (without `"component"`) into the config and box the node; the
    /// `Any` is a `Box<dyn Configured<C::Slot>>`. The error's path is relative to the node.
    parse: fn(Map<String, Value>) -> Result<Box<dyn Any + Send + Sync>, ConfigError>,
}

impl Registration {
    /// `krate` is the registering crate's name (`env!("CARGO_PKG_NAME")` at the macro's call site).
    pub const fn of<C: Component>(krate: &'static str) -> Self {
        Self {
            slot: TypeId::of::<C::Slot>,
            slot_name: <C::Slot as SlotKind>::NAME,
            extensible: <C::Slot as SlotKind>::EXTENSIBLE,
            name: C::NAME,
            doc: C::DOC,
            krate,
            parse: parse_node::<C>,
        }
    }
}

inventory::collect!(Registration);

fn parse_node<C: Component>(params: Map<String, Value>) -> Result<Box<dyn Any + Send + Sync>, ConfigError> {
    let _ = params;
    todo!()
}

/// Register a component (a type implementing [`Component`]) so configs can name it:
/// `register_component!(HashIndex);` at item level, in the crate that defines it.
#[macro_export]
macro_rules! register_component {
    ($ty:ty) => {
        $crate::registry::__inventory::submit! {
            $crate::registry::Registration::of::<$ty>(env!("CARGO_PKG_NAME"))
        }
    };
}

/// The components a parse can name.
#[derive(Clone, Default)]
pub struct Registry {
    entries: Vec<Registration>,
}

impl Registry {
    /// Empty.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every component registered with [`register_component!`] in the binary, collected and
    /// checked for duplicates on first use (the result, error included, is kept).
    pub fn global() -> Result<&'static Registry, RegistryError> {
        todo!()
    }

    /// Add `C` (for tests and explicit registration). Fails if its slot already has a component
    /// with its name.
    pub fn register<C: Component>(&mut self) -> Result<(), RegistryError> {
        let _ = PhantomData::<C>;
        todo!()
    }

    /// Every component, sorted by slot name then component name.
    pub fn components(&self) -> Vec<ComponentInfo> {
        todo!()
    }
}

/// One component in a listing.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ComponentInfo {
    pub slot: &'static str,
    pub extensible: bool,
    pub name: &'static str,
    pub doc: &'static str,
    #[serde(rename = "crate")]
    pub krate: &'static str,
    /// Its parameters with their defaults (the resolved form of `{"component": name}`); `None`
    /// if it has required parameters.
    pub defaults: Option<Map<String, Value>>,
}

/// Parse `text` into `T` with `registry` resolving every [`Slot`] in it. Errors carry the full
/// path from the root of `T`, joined across nested nodes: `engine.kv.index.fanout`,
/// `tiers[1].size`.
pub fn parse_str<T: DeserializeOwned>(registry: &Registry, text: &str) -> Result<T, ConfigError> {
    let _ = (registry, text);
    todo!()
}

/// [`parse_str`] from a JSON value.
pub fn parse_value<T: DeserializeOwned>(registry: &Registry, value: Value) -> Result<T, ConfigError> {
    let _ = (registry, value);
    todo!()
}

/// Check a parsed tree. `roots` are its top-level nodes with their paths (a root struct that is
/// not a component lists its child slots: `("engine.kv", &spec.kv)`). Depth first, in order:
/// every node's [`Component::validate`] (the first error, with the node's path); then every
/// node's needs against `provided` (environment facts such as `feature.cuda`) plus every node's
/// provides (the first missing one: `<path>: <component> needs capability "x"; available: [..]`,
/// sorted).
pub fn check(roots: &[(&str, &dyn Node)], env: &Env<'_>, provided: &[&str]) -> Result<(), ConfigError> {
    let _ = (roots, env, provided);
    todo!()
}
