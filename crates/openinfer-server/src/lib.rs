//! OpenInfer's OpenAI-compatible server (docs/design.md 7.9).
//!
//! - [`tokenizer`]: the model's tokenizer, EOS ids, token bytes, incremental detokenization.
//! - [`template`]: the checkpoint's chat template, rendered like HuggingFace's `apply_chat_template`.
//! - [`output`]: per-request output processing: detokenization, stop strings, reasoning split.
//! - [`protocol`]: the OpenAI wire format.
//! - [`backend`]: the engine thread; [`http`]: the routes and [`http::serve`].
//! - [`program`]: stages and engines in processes of their own, behind the user's `run`: [`worker`] is
//!   a rank's process, [`remote`] the front's side of it, [`ipc`] what they say to each other.

pub mod backend;
pub mod http;
pub mod ipc;
pub mod output;
pub mod program;
pub mod protocol;
#[cfg(unix)]
pub mod remote;
pub mod template;
pub mod tokenizer;
#[cfg(unix)]
pub mod worker;
