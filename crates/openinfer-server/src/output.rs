//! Per-request output processing: detokenization, stop strings, the reasoning split.
//!
//! [`RequestOutput`] runs on the engine thread for every token a request generates (design doc
//! 7.9): it decides whether a stop string ended the request, so the engine stops it on that very
//! token, and turns the tokens into the text sent to the client.

pub mod reasoning;
pub mod stop;

use std::collections::VecDeque;
use std::sync::Arc;

use openinfer_core::engine::TokenLogprobs;

use crate::protocol::TokenLogprob;
use crate::tokenizer::{Detokenizer, TextTokenizer, TokenizerError};
pub use reasoning::{ReasoningSplitter, Split};
pub use stop::StopMatcher;

/// What to send for a request after a step: its new text and the logprob records that became
/// final with it.
#[derive(Debug, Default)]
pub struct Delta {
    pub text: Split,
    pub logprobs: Vec<TokenLogprob>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.text.reasoning.is_empty() && self.text.content.is_empty() && self.logprobs.is_empty()
    }
}

/// A generated token whose logprob record waits for its text to be released.
struct Pending {
    /// Numbers the records of a request.
    seq: u64,
    id: u32,
    /// The detokenized text up to and including this token, in bytes; `None` while the token is
    /// part of a character the detokenizer still holds (its text is not known yet).
    end: Option<usize>,
    /// Detokenized characters before this token (its `text_offset`).
    offset: usize,
    /// Content (not reasoning, not the newlines dropped after the closing tag): only content
    /// tokens have records.
    content: bool,
    scores: Option<TokenLogprobs>,
}

/// The text of one request's tokens: thinking tags consumed by id, the rest detokenized, stop
/// strings matched on that text, then (for chat with a reasoning parser) split into reasoning and
/// content. Without a splitter everything is content.
///
/// The engine's stop hook calls [`RequestOutput::push`] for each token (it decides stop strings);
/// after the step, [`RequestOutput::take`] gets that token's logprobs and returns what to send. A
/// token's logprob record goes out with its text, never before: a token whose text a stop string
/// cut has none (its bytes would show what was cut), nor do thinking tags, reasoning tokens and
/// tokens the engine stops on (EOS), which are never pushed.
pub struct RequestOutput {
    tokenizer: Arc<TextTokenizer>,
    detokenizer: Detokenizer,
    stop: StopMatcher,
    splitter: Option<ReasoningSplitter>,
    text: Split,
    pending: VecDeque<Pending>,
    /// Bytes and characters detokenized, and bytes the stop matcher released, so far.
    decoded: usize,
    decoded_chars: usize,
    released: usize,
    seq: u64,
    /// The record of the token pushed since the last `take`, waiting for its logprobs.
    pushed: Option<u64>,
    /// Right after the closing tag, before any content: newlines are dropped.
    trim: bool,
}

impl RequestOutput {
    pub fn new(tokenizer: Arc<TextTokenizer>, stop: Vec<String>, splitter: Option<ReasoningSplitter>) -> Self {
        Self {
            detokenizer: Detokenizer::new(tokenizer.clone()),
            tokenizer,
            stop: StopMatcher::new(stop),
            splitter,
            text: Split::default(),
            pending: VecDeque::new(),
            decoded: 0,
            decoded_chars: 0,
            released: 0,
            seq: 0,
            pushed: None,
            trim: false,
        }
    }

    /// One generated token; `true`: a stop string matched (the request ends on this token, its text
    /// stops right before the match).
    pub fn push(&mut self, id: u32) -> Result<bool, TokenizerError> {
        if self.splitter.as_ref().is_some_and(|s| s.is_tag(id)) {
            // a tag ends a part: what the stop matcher holds belongs to the part before it, and a
            // stop string never spans a tag
            let held = self.stop.finish();
            self.released += held.len();
            self.route(&held);
            let splitter = self.splitter.as_mut().expect("checked");
            let was_reasoning = splitter.in_reasoning();
            splitter.token(id);
            self.trim = was_reasoning && !splitter.in_reasoning();
            return Ok(false);
        }
        let in_reasoning = self.splitter.as_ref().is_some_and(ReasoningSplitter::in_reasoning);
        let offset = self.decoded_chars;
        let text = self.detokenizer.push(id)?;
        self.decoded += text.len();
        self.decoded_chars += text.chars().count();
        // newlines right after the closing tag are dropped: no stop string sees them, no record
        let trimming = self.trim;
        let visible = if trimming { text.trim_start_matches(['\n', '\r']) } else { text.as_str() };
        self.trim &= visible.is_empty();
        self.released += text.len() - visible.len();
        self.seq += 1;
        let dropped = trimming && !text.is_empty() && visible.is_empty();
        let content = !(in_reasoning || dropped);
        self.pending.push_back(Pending { seq: self.seq, id, end: None, offset, content, scores: None });
        if !text.is_empty() {
            // this token's text completes the characters of the tokens before it too
            for p in self.pending.iter_mut().rev().take_while(|p| p.end.is_none()) {
                p.end = Some(self.decoded);
            }
        }
        self.pushed = Some(self.seq);
        let (released, stopped) = self.stop.push(visible);
        self.released += released.len();
        self.route(&released);
        if stopped {
            self.end();
            // records of tokens whose text the stop string cut go with it
            let released = self.released;
            self.pending.retain(|p| p.end.is_some_and(|e| e <= released));
        }
        Ok(stopped)
    }

    /// The request ended without a stop string (EOS, length): release everything held back.
    pub fn finish(&mut self) -> Result<(), TokenizerError> {
        let tail = self.detokenizer.finish()?;
        let (released, stopped) = self.stop.push(&tail);
        self.route(&released);
        if !stopped {
            let held = self.stop.finish();
            self.route(&held);
        }
        self.end();
        // whatever text the records' tokens had is out now
        self.pending.iter_mut().for_each(|p| p.end = p.end.or(Some(0)));
        self.released = usize::MAX;
        Ok(())
    }

    /// What to send now. `scores`: the logprobs of the token this step generated, if asked for.
    pub fn take(&mut self, scores: Option<&TokenLogprobs>) -> Delta {
        if let Some(seq) = self.pushed.take() {
            if let Some(p) = self.pending.back_mut().filter(|p| p.seq == seq) {
                p.scores = scores.cloned();
            }
        }
        let mut logprobs = Vec::new();
        while self.pending.front().is_some_and(|p| p.end.is_some_and(|e| e <= self.released)) {
            let p = self.pending.pop_front().expect("checked");
            if let (true, Some(s)) = (p.content, p.scores) {
                logprobs.push(self.record(p.id, &s, p.offset));
            }
        }
        Delta { text: std::mem::take(&mut self.text), logprobs }
    }

    fn record(&self, id: u32, s: &TokenLogprobs, offset: usize) -> TokenLogprob {
        let piece = |id: u32| {
            let bytes = self.tokenizer.token_bytes(id).to_vec();
            (String::from_utf8_lossy(&bytes).into_owned(), bytes)
        };
        let (text, bytes) = piece(id);
        // a candidate of zero probability has no number to send
        let top = s.top.iter().filter(|(_, lp)| lp.is_finite()).map(|&(t, lp)| {
            let (text, bytes) = piece(t);
            (text, bytes, lp)
        });
        TokenLogprob { text, bytes, logprob: s.logprob, top: top.collect(), offset }
    }

    fn route(&mut self, text: &str) {
        let split = match &mut self.splitter {
            Some(s) => s.text(text),
            None => Split { reasoning: String::new(), content: text.to_owned() },
        };
        self.text.reasoning.push_str(&split.reasoning);
        self.text.content.push_str(&split.content);
    }

    fn end(&mut self) {
        if let Some(split) = self.splitter.as_mut().map(ReasoningSplitter::finish) {
            self.text.reasoning.push_str(&split.reasoning);
            self.text.content.push_str(&split.content);
        }
    }
}
