//! Per-request output processing: detokenization, stop strings, the reasoning split.
//!
//! [`RequestOutput`] runs on the engine thread for every token a request generates (design doc
//! 7.9): it decides whether a stop string ended the request, so the engine stops it on that very
//! token, and turns the tokens into the text sent to the client.

pub mod reasoning;
pub mod stop;

use std::sync::Arc;

use crate::tokenizer::{Detokenizer, TextTokenizer, TokenizerError};
pub use reasoning::{ReasoningSplitter, Split};
pub use stop::StopMatcher;

/// The text of one request's tokens: thinking tags consumed by id, the rest detokenized, stop
/// strings matched on that text, then (for chat with a reasoning parser) split into reasoning and
/// content. Without a splitter everything is content.
pub struct RequestOutput {
    detokenizer: Detokenizer,
    stop: StopMatcher,
    splitter: Option<ReasoningSplitter>,
}

impl RequestOutput {
    pub fn new(tokenizer: Arc<TextTokenizer>, stop: Vec<String>, splitter: Option<ReasoningSplitter>) -> Self {
        Self { detokenizer: Detokenizer::new(tokenizer), stop: StopMatcher::new(stop), splitter }
    }

    /// One generated token: the text to send now, and whether a stop string matched (the request
    /// ends here; the text stops right before the match).
    pub fn push(&mut self, id: u32) -> Result<(Split, bool), TokenizerError> {
        if self.splitter.as_mut().is_some_and(|s| s.token(id)) {
            return Ok((Split::default(), false));
        }
        let text = self.detokenizer.push(id)?;
        let (released, stopped) = self.stop.push(&text);
        let mut split = self.route(&released);
        if stopped {
            split = join(split, self.end());
        }
        Ok((split, stopped))
    }

    /// The request ended without a stop string (EOS, length, cancelled): the text still held back.
    pub fn finish(&mut self) -> Result<Split, TokenizerError> {
        let tail = self.detokenizer.finish()?;
        let (released, stopped) = self.stop.push(&tail);
        let held = if stopped { String::new() } else { self.stop.finish() };
        let split = join(self.route(&released), self.route(&held));
        Ok(join(split, self.end()))
    }

    fn route(&mut self, text: &str) -> Split {
        match &mut self.splitter {
            Some(s) => s.text(text),
            None => Split { reasoning: String::new(), content: text.to_owned() },
        }
    }

    fn end(&mut self) -> Split {
        self.splitter.as_mut().map(ReasoningSplitter::finish).unwrap_or_default()
    }
}

fn join(mut a: Split, b: Split) -> Split {
    a.reasoning.push_str(&b.reasoning);
    a.content.push_str(&b.content);
    a
}
