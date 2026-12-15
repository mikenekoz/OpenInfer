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
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::OnceLock;

use serde::de::DeserializeOwned;
use serde::ser::SerializeMap;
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
        let slot = S::NAME;
        let name = self.node.component();
        self.node.build(ctx).map_err(|err| {
            let prefix = format!("{slot} {name:?}: ");
            match err {
                BuildError::Config(msg) => BuildError::Config(format!("{prefix}{msg}")),
                BuildError::Device(msg) => BuildError::Device(format!("{prefix}{msg}")),
            }
        })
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
        self.node.validate(env)
    }

    fn needs(&self) -> Vec<&'static str> {
        self.node.needs()
    }

    fn provides(&self) -> Vec<&'static str> {
        self.node.provides()
    }

    fn children(&self, visit: &mut dyn FnMut(&str, &dyn Node)) {
        self.node.children(visit);
    }
}

impl<S: SlotKind> fmt::Debug for Slot<S> {
    /// `kv_manager {"state_units":48,...}`: the component and its parameters as JSON.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.node.component();
        match self.node.params().and_then(|p| serde_json::to_string(&p).map_err(|e| e.to_string())) {
            Ok(json) => write!(f, "{name} {json}"),
            Err(err) => write!(f, "{name} <{err}>"),
        }
    }
}

impl<S: SlotKind> Serialize for Slot<S> {
    fn serialize<Z: Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
        let params = self.node.params().map_err(serde::ser::Error::custom)?;
        let mut map = serializer.serialize_map(Some(1 + params.len()))?;
        map.serialize_entry("component", self.node.component())?;
        for (key, value) in &params {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

impl<'de, S: SlotKind> Deserialize<'de> for Slot<S> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let Value::Object(mut map) = value else {
            let slot = S::NAME;
            return Err(report_slot_error(ConfigError {
                path: String::new(),
                message: format!("expected a {slot} node: an object with a \"component\" key"),
            }));
        };
        let Some(comp) = map.remove("component") else {
            let slot = S::NAME;
            return Err(report_slot_error(ConfigError {
                path: String::new(),
                message: format!("missing \"component\" (the registered name of a {slot} component)"),
            }));
        };
        let Value::String(name) = comp else {
            return Err(report_slot_error(ConfigError {
                path: String::new(),
                message: "\"component\" must be a string".to_owned(),
            }));
        };
        let reg = lookup_registration::<S>(&name)
            .map_err(|message| report_slot_error::<D::Error>(ConfigError { path: String::new(), message }))?;
        let boxed = (reg.parse)(map).map_err(report_slot_error::<D::Error>)?;
        let node = *boxed.downcast::<Box<dyn Configured<S>>>().expect("registration slot TypeId matched S");
        Ok(Slot { node })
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
        let value = serde_json::to_value(&self.cfg).map_err(|e| e.to_string())?;
        match value {
            Value::Object(map) if !map.contains_key("component") => Ok(map),
            Value::Null => Ok(Map::new()),
            _ => {
                let name = C::NAME;
                Err(format!(
                    "config of component {name:?} must serialize to a JSON object without a \"component\" key"
                ))
            }
        }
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
    defaults: fn() -> Option<Map<String, Value>>,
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
            defaults: default_params::<C>,
        }
    }
}

inventory::collect!(Registration);

fn parse_node<C: Component>(params: Map<String, Value>) -> Result<Box<dyn Any + Send + Sync>, ConfigError> {
    let cfg: C::Config = deserialize_with_path(Value::Object(params))?;
    let node: Box<dyn Configured<C::Slot>> = Box::new(Typed::<C> { cfg });
    Ok(Box::new(node))
}

fn default_params<C: Component>() -> Option<Map<String, Value>> {
    let cfg: C::Config = serde_json::from_value(Value::Object(Map::new())).ok()?;
    Typed::<C> { cfg }.params().ok()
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
        static GLOBAL: OnceLock<Result<Registry, RegistryError>> = OnceLock::new();
        GLOBAL
            .get_or_init(|| {
                let mut registry = Registry::new();
                for entry in inventory::iter::<Registration> {
                    registry.insert(*entry)?;
                }
                Ok(registry)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Add `C` (for tests and explicit registration). Fails if its slot already has a component
    /// with its name.
    pub fn register<C: Component>(&mut self) -> Result<(), RegistryError> {
        self.insert(Registration::of::<C>(env!("CARGO_PKG_NAME")))
    }

    /// Every component, sorted by slot name then component name.
    pub fn components(&self) -> Vec<ComponentInfo> {
        let mut list: Vec<ComponentInfo> = self
            .entries
            .iter()
            .map(|entry| ComponentInfo {
                slot: entry.slot_name,
                extensible: entry.extensible,
                name: entry.name,
                doc: entry.doc,
                krate: entry.krate,
                defaults: (entry.defaults)(),
            })
            .collect();
        list.sort_by_key(|info| (info.slot, info.name));
        list
    }

    fn insert(&mut self, entry: Registration) -> Result<(), RegistryError> {
        let slot_id = (entry.slot)();
        let dup = self.entries.iter().find(|other| (other.slot)() == slot_id && other.name == entry.name);
        if let Some(existing) = dup {
            return Err(RegistryError {
                slot: entry.slot_name,
                name: entry.name,
                first: existing.krate,
                second: entry.krate,
            });
        }
        self.entries.push(entry);
        Ok(())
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
    let _guard = RegistryGuard::enter(registry);
    let mut de = serde_json::Deserializer::from_str(text);
    let value = deserialize_with_path(&mut de)?;
    de.end().map_err(|e| ConfigError { path: String::new(), message: e.to_string() })?;
    Ok(value)
}

/// [`parse_str`] from a JSON value.
pub fn parse_value<T: DeserializeOwned>(registry: &Registry, value: Value) -> Result<T, ConfigError> {
    let _guard = RegistryGuard::enter(registry);
    deserialize_with_path(value)
}

/// Check a parsed tree. `roots` are its top-level nodes with their paths (a root struct that is
/// not a component lists its child slots: `("engine.kv", &spec.kv)`). Depth first, in order:
/// every node's [`Component::validate`] (the first error, with the node's path); then every
/// node's needs against `provided` (environment facts such as `feature.cuda`) plus every node's
/// provides (the first missing one: `<path>: <component> needs capability "x"; available: [..]`,
/// sorted).
pub fn check(roots: &[(&str, &dyn Node)], env: &Env<'_>, provided: &[&str]) -> Result<(), ConfigError> {
    visit_nodes(roots, &mut |path, node| {
        node.validate(env).map_err(|message| ConfigError { path: path.to_owned(), message })
    })?;

    let mut available: BTreeSet<&str> = provided.iter().copied().collect();
    visit_nodes(roots, &mut |_, node| {
        for cap in node.provides() {
            available.insert(cap);
        }
        Ok(())
    })?;

    visit_nodes(roots, &mut |path, node| {
        for cap in node.needs() {
            if !available.contains(cap) {
                let comp = node.component();
                let list = available.iter().copied().collect::<Vec<_>>().join(", ");
                return Err(ConfigError {
                    path: path.to_owned(),
                    message: format!("{comp} needs capability {cap:?}; available: [{list}]"),
                });
            }
        }
        Ok(())
    })
}

type RecordedSlotError = (String, ConfigError);

thread_local! {
    static CURRENT_REGISTRY: RefCell<Option<Registry>> = const { RefCell::new(None) };
    static SLOT_ERRORS: RefCell<Vec<Option<RecordedSlotError>>> = const { RefCell::new(Vec::new()) };
}

struct RegistryGuard {
    prev: Option<Registry>,
}

impl RegistryGuard {
    fn enter(registry: &Registry) -> Self {
        let prev = CURRENT_REGISTRY.with(|cell| cell.borrow_mut().replace(registry.clone()));
        Self { prev }
    }
}

impl Drop for RegistryGuard {
    fn drop(&mut self) {
        CURRENT_REGISTRY.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

/// Per-level frame on `SLOT_ERRORS` so nested `Slot::deserialize` calls pass structured
/// `ConfigError`s up to their enclosing `deserialize_with_path` without embedding markers in
/// serde error strings.
struct SlotErrorFrameGuard;

impl SlotErrorFrameGuard {
    fn enter() -> Self {
        SLOT_ERRORS.with(|stack| stack.borrow_mut().push(None));
        Self
    }

    fn take(&self) -> Option<RecordedSlotError> {
        SLOT_ERRORS.with(|stack| stack.borrow_mut().last_mut().and_then(Option::take))
    }
}

impl Drop for SlotErrorFrameGuard {
    fn drop(&mut self) {
        SLOT_ERRORS.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

fn with_current_registry<R>(f: impl FnOnce(&Registry) -> R) -> Result<R, RegistryError> {
    CURRENT_REGISTRY.with(|cell| {
        let guard = cell.borrow();
        match guard.as_ref() {
            Some(reg) => Ok(f(reg)),
            None => Registry::global().map(f),
        }
    })
}

fn lookup_registration<S: SlotKind>(name: &str) -> Result<Registration, String> {
    with_current_registry(|registry| {
        let slot_id = TypeId::of::<S>();
        let mut names = Vec::new();
        for entry in &registry.entries {
            if (entry.slot)() == slot_id {
                if entry.name == name {
                    return Ok(*entry);
                }
                names.push(entry.name);
            }
        }
        let slot = S::NAME;
        if names.is_empty() {
            Err(format!("no component is registered for slot {slot}"))
        } else {
            names.sort_unstable();
            let registered = names.join(", ");
            Err(format!("unknown component {name:?} for slot {slot}; registered: {registered}"))
        }
    })
    .map_err(|e| e.to_string())?
}

fn report_slot_error<E: serde::de::Error>(err: ConfigError) -> E {
    let display = err.to_string();
    SLOT_ERRORS.with(|stack| {
        if let Some(frame) = stack.borrow_mut().last_mut() {
            *frame = Some((display.clone(), err));
        }
    });
    E::custom(display)
}

/// Run `serde_path_to_error` on one deserialization level and splice any structured error
/// recorded by a nested `Slot::deserialize` onto this level's path.
fn deserialize_with_path<'de, D, T>(deserializer: D) -> Result<T, ConfigError>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    let frame = SlotErrorFrameGuard::enter();
    serde_path_to_error::deserialize(deserializer).map_err(|err| {
        let outer_path = format_serde_path(err.path());
        let inner_msg = err.inner().to_string();
        match frame.take() {
            Some((recorded_display, recorded_err)) if matches_recorded(&inner_msg, &recorded_display) => ConfigError {
                path: join_path(&outer_path, &recorded_err.path),
                message: recorded_err.message,
            },
            _ => ConfigError { path: outer_path, message: inner_msg },
        }
    })
}

fn format_serde_path(path: &serde_path_to_error::Path) -> String {
    if path.iter().next().is_none() { String::new() } else { path.to_string() }
}

fn matches_recorded(inner_msg: &str, recorded_display: &str) -> bool {
    let Some(rest) = inner_msg.strip_prefix(recorded_display) else {
        return false;
    };
    rest.is_empty() || is_serde_json_location_suffix(rest)
}

fn is_serde_json_location_suffix(s: &str) -> bool {
    let Some(rest) = s.strip_prefix(" at line ") else {
        return false;
    };
    let Some((line, col)) = rest.split_once(" column ") else {
        return false;
    };
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    digits(line) && digits(col)
}

fn join_path(parent: &str, child: &str) -> String {
    if parent.is_empty() {
        child.to_owned()
    } else if child.is_empty() {
        parent.to_owned()
    } else if child.starts_with('[') {
        format!("{parent}{child}")
    } else {
        format!("{parent}.{child}")
    }
}

fn visit_nodes(
    roots: &[(&str, &dyn Node)],
    f: &mut dyn FnMut(&str, &dyn Node) -> Result<(), ConfigError>,
) -> Result<(), ConfigError> {
    fn walk(
        path: &str,
        node: &dyn Node,
        f: &mut dyn FnMut(&str, &dyn Node) -> Result<(), ConfigError>,
    ) -> Result<(), ConfigError> {
        f(path, node)?;
        let mut err = None;
        node.children(&mut |key, child| {
            if err.is_some() {
                return;
            }
            let child_path = join_path(path, key);
            err = walk(&child_path, child, f).err();
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(())
    }
    for &(path, node) in roots {
        walk(path, node, f)?;
    }
    Ok(())
}
