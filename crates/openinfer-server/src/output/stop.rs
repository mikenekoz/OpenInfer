//! Stop strings on generated text.

/// Watches the generated text for stop strings. Text that cannot be the start of a stop string
/// is released at once; the longest suffix that is a proper prefix of some stop string is held
/// back until it is decided.
///
/// The match: the stop string occurrence that ENDS first in the text (on a tie, the one that
/// starts first). The result depends only on the whole text, not on how it was split into
/// pushes. Text from the start of the match on is dropped.
pub struct StopMatcher {
    stops: Vec<String>,
    max_stop: usize,
    held: String,
    stopped: bool,
}

impl StopMatcher {
    /// `stops` are non-empty strings (checked by the caller).
    pub fn new(stops: Vec<String>) -> Self {
        debug_assert!(stops.iter().all(|s| !s.is_empty()));
        let max_stop = stops.iter().map(String::len).max().unwrap_or(0);
        Self { stops, max_stop, held: String::new(), stopped: false }
    }

    /// Add decoded text. Returns the text released now and whether a stop string matched (then
    /// the released text ends right before the match; push no more).
    pub fn push(&mut self, text: &str) -> (String, bool) {
        debug_assert!(!self.stopped, "StopMatcher::push called after match");
        self.held.push_str(text);

        // Each stop string's first occurrence has its smallest end; minimize (end, start).
        let best =
            self.stops.iter().filter_map(|s| self.held.find(s.as_str()).map(|start| (start + s.len(), start))).min();
        if let Some((_, start)) = best {
            self.stopped = true;
            self.held.truncate(start);
            return (std::mem::take(&mut self.held), true);
        }

        // No stop matched, so any prefix match shorter than `max_stop` is a proper prefix.
        let mut split = self.held.len();
        for (i, _) in self.held.char_indices().rev() {
            let suffix = &self.held[i..];
            if suffix.len() >= self.max_stop {
                break;
            }
            if self.stops.iter().any(|s| s.starts_with(suffix)) {
                split = i;
            }
        }
        let rest = self.held.split_off(split);
        let released = std::mem::replace(&mut self.held, rest);
        (released, false)
    }

    /// The text ended without a match: the held-back text.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_chunks(stops: &[&str], chunks: &[&str]) -> (String, bool) {
        let mut matcher = StopMatcher::new(stops.iter().map(|&s| s.to_owned()).collect());
        let mut out = String::new();
        for &chunk in chunks {
            let (released, stopped) = matcher.push(chunk);
            out.push_str(&released);
            if stopped {
                return (out, true);
            }
        }
        out.push_str(&matcher.finish());
        (out, false)
    }

    fn assert_split_invariant(stops: &[&str], text: &str, expected: (&str, bool)) {
        let expected = (expected.0.to_owned(), expected.1);
        assert_eq!(run_chunks(stops, &[text]), expected, "whole: {text:?}");

        let char_slices: Vec<&str> = text.char_indices().map(|(i, c)| &text[i..i + c.len_utf8()]).collect();
        assert_eq!(run_chunks(stops, &char_slices), expected, "chars: {text:?}");

        let mut bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        bounds.push(text.len());
        for &b in &bounds {
            assert_eq!(run_chunks(stops, &[&text[..b], &text[b..]]), expected, "split at {b}: {text:?}");
        }
        for (i, &b1) in bounds.iter().enumerate() {
            for &b2 in &bounds[i..] {
                assert_eq!(
                    run_chunks(stops, &[&text[..b1], &text[b1..b2], &text[b2..]]),
                    expected,
                    "split at {b1},{b2}: {text:?}"
                );
            }
        }
    }

    #[test]
    fn no_stops_releases_immediately() {
        let mut m = StopMatcher::new(vec![]);
        assert_eq!(m.push("hello"), ("hello".into(), false));
        assert_eq!(m.push(" 世界😀"), (" 世界😀".into(), false));
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn earliest_end_then_earliest_start() {
        assert_split_invariant(&["abcd", "bc"], "xabcd", ("xa", true));
        assert_split_invariant(&["ab", "b"], "ab", ("", true));
        assert_split_invariant(&["abc", "bc"], "xabc", ("x", true));
        assert_split_invariant(&["ab", "abc"], "xabc", ("x", true));
        assert_split_invariant(&["aba", "baba"], "bababa", ("", true));
    }

    #[test]
    fn holdback_and_finish() {
        let mut m = StopMatcher::new(vec!["STOP".into()]);
        assert_eq!(m.push("hello ST"), ("hello ".into(), false));
        assert_eq!(m.push("O"), ("".into(), false));
        assert_eq!(m.finish(), "STO");

        let mut m = StopMatcher::new(vec!["abcd".into(), "cd".into()]);
        assert_eq!(m.push("xyzab"), ("xyz".into(), false));
        assert_eq!(m.push("q"), ("abq".into(), false));
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn spanning_many_pushes() {
        let mut m = StopMatcher::new(vec!["<|end|>".into()]);
        assert_eq!(m.push("hi "), ("hi ".into(), false));
        for ch in ["<", "|", "e", "n", "d", "|"] {
            assert_eq!(m.push(ch), ("".into(), false));
        }
        assert_eq!(m.push(">trailing"), ("".into(), true));
    }

    #[test]
    fn match_inside_single_push_with_trailing_text() {
        assert_split_invariant(&["END"], "beforeENDafter", ("before", true));
    }

    #[test]
    fn overlapping_prefixes() {
        let mut m = StopMatcher::new(vec!["aab".into()]);
        assert_eq!(m.push("a"), ("".into(), false));
        assert_eq!(m.push("a"), ("".into(), false));
        assert_eq!(m.push("a"), ("a".into(), false));
        assert_eq!(m.push("b"), ("".into(), true));

        assert_split_invariant(&["aab"], "aaab", ("a", true));
        assert_split_invariant(&["aab"], "aaaax", ("aaaax", false));
        assert_split_invariant(&["aab", "abx"], "aaabx", ("a", true));
    }

    #[test]
    fn utf8_cjk_and_emoji() {
        assert_split_invariant(&["停止"], "你好停止世界", ("你好", true));
        assert_split_invariant(&["😀🔥", "🔥"], "中😀🔥文", ("中", true));
        assert_split_invariant(&["a😀b", "😀"], "xa😀by", ("xa", true));
        assert_split_invariant(&["日本語", "本語"], "あ日本語い", ("あ", true));
        assert_split_invariant(&["😀🔥"], "你好😀世界", ("你好😀世界", false));
    }
}
