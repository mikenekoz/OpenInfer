//! A third-party component: the prefix index `hash_min`, which caches like the built-in `hash`
//! but only reports matches of at least `min_tokens` tokens (resuming from a very short prefix
//! saves little and spreads requests over more shared blocks).
//!
//! Nothing in OpenInfer names this crate: [`register_component!`] makes the component available
//! in any binary that links it, and a config selects it by name:
//!
//! ```python
//! oi.KVManager(index=oi.Component("hash_min", min_tokens=64))
//! ```

mod hash_min;

pub use hash_min::{HashMin, HashMinConfig};
