//! OpenInfer's OpenAI-compatible server (docs/design.md 7.9).
//!
//! - [`tokenizer`]: the model's tokenizer, EOS ids, token bytes, incremental detokenization.
//! - [`template`]: the checkpoint's chat template, rendered like HuggingFace's `apply_chat_template`.
//! - [`output`]: per-request output processing: detokenization, stop strings, reasoning split.
//! - [`protocol`]: the OpenAI wire format.
//! - [`backend`]: the engine thread; [`http`]: the routes and [`http::serve`].

pub mod backend;
pub mod http;
pub mod output;
pub mod protocol;
pub mod template;
pub mod tokenizer;
