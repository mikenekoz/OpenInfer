use openinfer_api::prefix::{BoundaryId, InternOutcome, Pos, PrefixError, PrefixIndex, PrefixIndexSlot, PrefixPath};
use openinfer_api::register_component;
use openinfer_api::registry::{BuildEnv, BuildError, Component, Env};
use openinfer_core::cache::index::HashIndex;
use serde::{Deserialize, Serialize};

/// [`HashIndex`] without its short matches.
pub struct HashMin {
    inner: HashIndex,
    min_tokens: u32,
}

/// Parameters of `hash_min`.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HashMinConfig {
    /// The shortest match worth resuming from, in tokens.
    pub min_tokens: u32,
}

impl Component for HashMin {
    const NAME: &'static str = "hash_min";
    const DOC: &'static str = "hash, ignoring matches shorter than min_tokens";
    type Slot = PrefixIndexSlot;
    type Config = HashMinConfig;

    fn validate(cfg: &HashMinConfig, env: &Env<'_>) -> Result<(), String> {
        if cfg.min_tokens >= env.max_seq_len {
            return Err(format!("min_tokens {} never matches with max_seq_len {}", cfg.min_tokens, env.max_seq_len));
        }
        Ok(())
    }

    fn build(cfg: HashMinConfig, _: &mut BuildEnv<'_>) -> Result<Box<dyn PrefixIndex>, BuildError> {
        Ok(Box::new(Self { inner: HashIndex::new(), min_tokens: cfg.min_tokens }))
    }
}

register_component!(HashMin);

impl PrefixIndex for HashMin {
    fn match_path(&self, path: &PrefixPath<'_>, through: Pos, out: &mut Vec<(Pos, BoundaryId)>) {
        let start = out.len();
        self.inner.match_path(path, through, out);
        if out.len() > start && out[out.len() - 1].0 < self.min_tokens {
            out.truncate(start);
        }
    }

    fn intern(&mut self, path: &PrefixPath<'_>, pos: Pos, id: BoundaryId) -> Result<InternOutcome, PrefixError> {
        self.inner.intern(path, pos, id)
    }

    fn forget(&mut self, id: BoundaryId) -> Result<(), PrefixError> {
        self.inner.forget(id)
    }

    fn len(&self) -> usize {
        self.inner.len()
    }
}
