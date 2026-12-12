//! Splitting a chat reply into reasoning and content at the thinking tags (Qwen3 style:
//! `<think>` ... `</think>`, each one token).

/// Text for each part of the reply.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub reasoning: String,
    pub content: String,
}

enum State {
    /// Inside reasoning; `held` buffers trailing newlines until more reasoning follows or `finish`.
    Reasoning { held: String },
    /// Inside content; `trim_leading` drops leading newlines immediately following a closing tag.
    Content { trim_leading: bool },
}

/// Routes the generated text of one reply into reasoning and content.
///
/// The tags are recognized by token id, before detokenization: [`ReasoningSplitter::token`]
/// consumes them and they never appear in either part. The reply starts in reasoning when the
/// prompt's last tag is the opening one (Qwen's template ends a thinking prompt with
/// `<think>\n`; with thinking off it ends with an empty, closed block). An opening tag in content
/// switches back to reasoning; a closing one in content is consumed and ignored.
///
/// Newlines next to the closing tag belong to neither part: reasoning's trailing newlines are
/// held back until more reasoning text follows (and dropped at the closing tag), and content's
/// leading newlines right after the closing tag are dropped. Streaming and collecting the whole
/// reply give the same parts.
pub struct ReasoningSplitter {
    open: u32,
    close: u32,
    state: State,
}

impl ReasoningSplitter {
    /// `open`, `close`: the tag token ids; `prompt`: the prompt's token ids.
    pub fn new(open: u32, close: u32, prompt: &[u32]) -> Self {
        let in_reasoning = prompt.iter().copied().rev().find(|&id| id == open || id == close) == Some(open);
        let state = if in_reasoning {
            State::Reasoning { held: String::new() }
        } else {
            State::Content { trim_leading: false }
        };
        Self { open, close, state }
    }

    /// Call for every generated token before detokenizing it. `true`: it was a tag, consumed (do
    /// not detokenize it).
    pub fn token(&mut self, id: u32) -> bool {
        if id == self.open {
            if !self.in_reasoning() {
                self.state = State::Reasoning { held: String::new() };
            }
            return true;
        }
        if id == self.close {
            if self.in_reasoning() {
                self.state = State::Content { trim_leading: true };
            }
            return true;
        }
        false
    }

    /// Route detokenized text to the current part.
    pub fn text(&mut self, text: &str) -> Split {
        match &mut self.state {
            State::Reasoning { held } => {
                held.push_str(text);
                let cut = held.trim_end_matches(['\n', '\r']).len();
                let rest = held.split_off(cut);
                let reasoning = std::mem::replace(held, rest);
                Split { reasoning, content: String::new() }
            }
            State::Content { trim_leading } => {
                let content = if *trim_leading {
                    let rest = text.trim_start_matches(['\n', '\r']);
                    if !rest.is_empty() {
                        *trim_leading = false;
                    }
                    rest
                } else {
                    text
                };
                Split { reasoning: String::new(), content: content.to_owned() }
            }
        }
    }

    /// The reply ended: held-back reasoning newlines are released (the reply ended inside the
    /// reasoning, e.g. at the length limit).
    pub fn finish(&mut self) -> Split {
        match &mut self.state {
            State::Reasoning { held } => Split { reasoning: std::mem::take(held), content: String::new() },
            State::Content { .. } => Split::default(),
        }
    }

    /// Whether `id` is one of the tags (which [`ReasoningSplitter::token`] consumes).
    pub fn is_tag(&self, id: u32) -> bool {
        id == self.open || id == self.close
    }

    /// Whether the reply is currently in its reasoning part.
    pub fn in_reasoning(&self) -> bool {
        matches!(self.state, State::Reasoning { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: u32 = 100;
    const CLOSE: u32 = 101;

    #[derive(Clone, Copy)]
    enum Event<'a> {
        Token(u32),
        Text(&'a str),
    }

    fn run(prompt: &[u32], events: &[Event<'_>]) -> Split {
        let mut s = ReasoningSplitter::new(OPEN, CLOSE, prompt);
        let mut out = Split::default();
        for &ev in events {
            match ev {
                Event::Token(id) => assert!(s.token(id)),
                Event::Text(text) => {
                    let part = s.text(text);
                    out.reasoning.push_str(&part.reasoning);
                    out.content.push_str(&part.content);
                }
            }
        }
        let tail = s.finish();
        out.reasoning.push_str(&tail.reasoning);
        out.content.push_str(&tail.content);
        out
    }

    fn assert_stream_invariant(prompt: &[u32], events: &[Event<'_>], expected: (&str, &str)) {
        let want = Split { reasoning: expected.0.into(), content: expected.1.into() };
        assert_eq!(run(prompt, events), want, "whole");

        let mut char_events = Vec::new();
        for &ev in events {
            match ev {
                Event::Token(id) => char_events.push(Event::Token(id)),
                Event::Text(t) => {
                    for (i, c) in t.char_indices() {
                        char_events.push(Event::Text(&t[i..i + c.len_utf8()]));
                    }
                }
            }
        }
        assert_eq!(run(prompt, &char_events), want, "single-char");
    }

    #[test]
    fn qwen_thinking_flow() {
        let mut s = ReasoningSplitter::new(OPEN, CLOSE, &[1, 2, OPEN]);
        assert!(s.in_reasoning());
        assert!(!s.token(42));
        assert_eq!(s.text("Let me think.\n"), Split { reasoning: "Let me think.".into(), content: String::new() });
        assert!(s.token(CLOSE));
        assert!(!s.in_reasoning());
        assert_eq!(s.text("\n\n"), Split::default());
        assert_eq!(s.text("Answer."), Split { reasoning: String::new(), content: "Answer.".into() });
        assert_eq!(s.finish(), Split::default());
    }

    #[test]
    fn prompt_initial_state() {
        assert!(ReasoningSplitter::new(OPEN, CLOSE, &[1, OPEN, 99]).in_reasoning());
        assert!(ReasoningSplitter::new(OPEN, CLOSE, &[1, OPEN, 2, CLOSE, 3, OPEN, 4]).in_reasoning());
        assert!(!ReasoningSplitter::new(OPEN, CLOSE, &[1, OPEN, 2, CLOSE, 3]).in_reasoning());
        assert!(!ReasoningSplitter::new(OPEN, CLOSE, &[1, 2, 3]).in_reasoning());
        assert!(!ReasoningSplitter::new(OPEN, CLOSE, &[]).in_reasoning());
    }

    #[test]
    fn thinking_off_and_no_tags() {
        let mut s = ReasoningSplitter::new(OPEN, CLOSE, &[1, OPEN, CLOSE]);
        assert!(!s.in_reasoning());
        assert_eq!(s.text("\nAnswer."), Split { reasoning: String::new(), content: "\nAnswer.".into() });
        assert!(s.token(CLOSE));
        assert!(!s.in_reasoning());
        assert_eq!(s.text("\nMore."), Split { reasoning: String::new(), content: "\nMore.".into() });
        assert_eq!(s.finish(), Split::default());

        let mut s = ReasoningSplitter::new(OPEN, CLOSE, &[1, 2, 3]);
        assert!(!s.in_reasoning());
        assert_eq!(s.text("Plain reply."), Split { reasoning: String::new(), content: "Plain reply.".into() });
        assert_eq!(s.finish(), Split::default());
    }

    #[test]
    fn newlines_around_close_in_many_splits() {
        assert_stream_invariant(
            &[OPEN],
            &[Event::Text("line1\nline2\r\n\n"), Event::Token(CLOSE), Event::Text("\r\n\nAnswer\n2")],
            ("line1\nline2", "Answer\n2"),
        );

        let before = "思考\n\r\n";
        let after = "\r\n\n回答\n";
        let mut b_bounds: Vec<usize> = before.char_indices().map(|(i, _)| i).collect();
        b_bounds.push(before.len());
        let mut a_bounds: Vec<usize> = after.char_indices().map(|(i, _)| i).collect();
        a_bounds.push(after.len());
        let want = Split { reasoning: "思考".into(), content: "回答\n".into() };
        for &b in &b_bounds {
            for &a in &a_bounds {
                let got = run(
                    &[OPEN],
                    &[
                        Event::Text(&before[..b]),
                        Event::Text(&before[b..]),
                        Event::Token(CLOSE),
                        Event::Text(&after[..a]),
                        Event::Text(&after[a..]),
                    ],
                );
                assert_eq!(got, want, "b={b}, a={a}");
            }
        }
    }

    #[test]
    fn finish_inside_reasoning_releases_held_newlines() {
        let mut s = ReasoningSplitter::new(OPEN, CLOSE, &[OPEN]);
        assert_eq!(s.text("cut off\n\n"), Split { reasoning: "cut off".into(), content: String::new() });
        assert!(s.in_reasoning());
        assert_eq!(s.finish(), Split { reasoning: "\n\n".into(), content: String::new() });
        assert_eq!(s.finish(), Split::default());

        assert_stream_invariant(&[OPEN], &[Event::Text("a\nb\r\n\n")], ("a\nb\r\n\n", ""));
    }

    #[test]
    fn reopen_and_duplicate_tags() {
        assert_stream_invariant(
            &[OPEN, CLOSE],
            &[
                Event::Text("Before. "),
                Event::Token(OPEN),
                Event::Text("Thinking\n\n"),
                Event::Token(CLOSE),
                Event::Text("\n\nAfter."),
            ],
            ("Thinking", "Before. After."),
        );

        assert_stream_invariant(
            &[OPEN],
            &[
                Event::Text("R1\n"),
                Event::Token(CLOSE),
                Event::Text("\nC1"),
                Event::Token(OPEN),
                Event::Text("R2\n"),
                Event::Token(CLOSE),
                Event::Text("\nC2"),
            ],
            ("R1R2", "C1C2"),
        );

        assert_stream_invariant(
            &[OPEN],
            &[Event::Text("\n\r\n"), Event::Token(CLOSE), Event::Text("\n\nHi")],
            ("", "Hi"),
        );

        assert_stream_invariant(
            &[OPEN],
            &[
                Event::Text("a\n"),
                Event::Token(OPEN),
                Event::Text("b\n"),
                Event::Token(CLOSE),
                Event::Token(CLOSE),
                Event::Text("\nc"),
                Event::Token(CLOSE),
                Event::Text("\nd"),
            ],
            ("a\nb", "c\nd"),
        );
    }
}
