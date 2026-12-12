//! `RequestOutput` on Qwen3.5's tokenizer: thinking tags by id, stop strings, multi-byte text.

use std::path::PathBuf;
use std::sync::Arc;

use openinfer_core::engine::TokenLogprobs;
use openinfer_server::output::{ReasoningSplitter, RequestOutput, Split};
use openinfer_server::protocol::TokenLogprob;
use openinfer_server::tokenizer::TextTokenizer;

fn tokenizer() -> Option<Arc<TextTokenizer>> {
    let dir = std::env::var("OPENINFER_QWEN3_5_4B")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/Qwen3.5-4B"));
    if !dir.join("tokenizer.json").is_file() {
        eprintln!("skipped: no Qwen3.5 tokenizer");
        return None;
    }
    Some(Arc::new(TextTokenizer::from_dir(&dir).unwrap()))
}

/// Run `ids` through a fresh `RequestOutput` the way the engine thread does (push in the hook,
/// take after the step), each token scored with logprob `-(index + 1)`; the collected parts, the
/// logprob records and whether a stop string ended it (the tokens after it are not pushed).
fn run_scored(
    tok: &Arc<TextTokenizer>,
    ids: &[u32],
    stop: &[&str],
    prompt: Option<&[u32]>,
) -> (Split, Vec<TokenLogprob>, bool) {
    let splitter =
        prompt.map(|p| ReasoningSplitter::new(tok.token_id("<think>").unwrap(), tok.token_id("</think>").unwrap(), p));
    let mut out = RequestOutput::new(tok.clone(), stop.iter().map(|s| s.to_string()).collect(), splitter);
    let (mut all, mut records) = (Split::default(), Vec::new());
    let mut add = |d: openinfer_server::output::Delta| {
        all.reasoning.push_str(&d.text.reasoning);
        all.content.push_str(&d.text.content);
        records.extend(d.logprobs);
    };
    for (i, &id) in ids.iter().enumerate() {
        let stopped = out.push(id).unwrap();
        let scores = TokenLogprobs { logprob: -(i as f32 + 1.0), top: vec![(id, -0.5), (0, f32::NEG_INFINITY)] };
        add(out.take(Some(&scores)));
        if stopped {
            return (all, records, true);
        }
    }
    out.finish().unwrap();
    add(out.take(None));
    (all, records, false)
}

fn run(tok: &Arc<TextTokenizer>, ids: &[u32], stop: &[&str], prompt: Option<&[u32]>) -> (Split, bool) {
    let (split, _, stopped) = run_scored(tok, ids, stop, prompt);
    (split, stopped)
}

#[test]
fn a_thinking_reply_splits_at_the_tag() {
    let Some(tok) = tokenizer() else { return };
    let thinking_prompt = tok.encode("<|im_start|>assistant\n<think>\n", false).unwrap();
    let mut ids = tok.encode("Let me think: 2+2=4.\n</think>\n\n答案是 4 🙂", false).unwrap();
    ids.push(tok.token_id("<|im_end|>").unwrap());
    let (out, stopped) = run(&tok, &ids, &[], Some(&thinking_prompt));
    assert!(!stopped);
    assert_eq!(out.reasoning, "Let me think: 2+2=4.");
    assert_eq!(out.content, "答案是 4 🙂");

    // thinking off: the prompt closed the block, everything is content
    let off_prompt = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", false).unwrap();
    let ids = tok.encode("Hello 世界", false).unwrap();
    let (out, _) = run(&tok, &ids, &[], Some(&off_prompt));
    assert_eq!((out.reasoning.as_str(), out.content.as_str()), ("", "Hello 世界"));
}

#[test]
fn stop_strings_end_the_reply_on_their_token() {
    let Some(tok) = tokenizer() else { return };
    let ids = tok.encode("First line.\nSecond 🙂 line.\nThird.", false).unwrap();
    // a stop string inside a token ("e.\n" style merges) and across tokens
    let (out, stopped) = run(&tok, &ids, &["\nSecond"], None);
    assert!(stopped);
    assert_eq!(out.content, "First line.");
    let (out, stopped) = run(&tok, &ids, &["🙂"], None);
    assert!(stopped);
    assert_eq!(out.content, "First line.\nSecond ");
    // no match: everything, including the held-back tail
    let (out, stopped) = run(&tok, &ids, &["Third!"], None);
    assert!(!stopped);
    assert_eq!(out.content, "First line.\nSecond 🙂 line.\nThird.");
    // a stop string in the reasoning ends the reply too
    let prompt = tok.encode("<think>\n", false).unwrap();
    let ids = tok.encode("Plan A. STOP Plan B.\n</think>\n\nAnswer", false).unwrap();
    let (out, stopped) = run(&tok, &ids, &[" STOP"], Some(&prompt));
    assert!(stopped);
    assert_eq!((out.reasoning.as_str(), out.content.as_str()), ("Plan A.", ""));
}

#[test]
fn logprob_records_follow_their_text() {
    let Some(tok) = tokenizer() else { return };
    let ids = tok.encode("Hello world. Bye 🙂", false).unwrap();
    // every content token has a record, in order, with its bytes and a running character offset
    let (out, records, _) = run_scored(&tok, &ids, &[], None);
    assert_eq!(records.len(), ids.len());
    let joined: Vec<u8> = records.iter().flat_map(|r| r.bytes.clone()).collect();
    assert_eq!(String::from_utf8(joined).unwrap(), out.content);
    for (i, r) in records.iter().enumerate() {
        assert_eq!(r.logprob, -(i as f32 + 1.0));
        assert_eq!(r.top.len(), 1, "the -inf candidate is dropped");
        let before: usize = records[..i].iter().map(|r| r.text.chars().count()).sum();
        assert_eq!(r.offset, before);
    }
    // a stop string cutting a token drops that token's record (its bytes would show the cut text)
    let (out, records, stopped) = run_scored(&tok, &ids, &[" Bye"], None);
    assert!(stopped);
    assert_eq!(out.content, "Hello world.");
    let joined: Vec<u8> = records.iter().flat_map(|r| r.bytes.clone()).collect();
    assert_eq!(String::from_utf8(joined).unwrap(), "Hello world.");
    // reasoning tokens and thinking tags have no records
    let prompt = tok.encode("<think>\n", false).unwrap();
    let ids = tok.encode("Plan.\n</think>\n\nAnswer", false).unwrap();
    let (out, records, _) = run_scored(&tok, &ids, &[], Some(&prompt));
    assert_eq!((out.reasoning.as_str(), out.content.as_str()), ("Plan.", "Answer"));
    let joined: Vec<u8> = records.iter().flat_map(|r| r.bytes.clone()).collect();
    assert_eq!(String::from_utf8_lossy(&joined).trim_start_matches('\n'), "Answer");
}

#[test]
fn the_closing_tag_bounds_stop_strings_and_newlines() {
    let Some(tok) = tokenizer() else { return };
    let close = tok.token_id("</think>").unwrap();
    let prompt = tok.encode("<think>\n", false).unwrap();
    let enc = |s: &str| tok.encode(s, false).unwrap();
    // reasoning ends with "E", the start of the stop string "END": it stays in the reasoning, and
    // "END" does not match across the tag
    let ids = [enc("Think E"), vec![close], enc("ND answer")].concat();
    let (out, records, stopped) = run_scored(&tok, &ids, &["END"], Some(&prompt));
    assert!(!stopped);
    assert_eq!((out.reasoning.as_str(), out.content.as_str()), ("Think E", "ND answer"));
    let joined: Vec<u8> = records.iter().flat_map(|r| r.bytes.clone()).collect();
    assert_eq!(String::from_utf8(joined).unwrap(), "ND answer");
    // the newlines after the tag are dropped: "\n\n" as a stop string does not see them, and
    // they have no logprob records
    let ids = [enc("Plan.\n"), vec![close], enc("\n\nFirst.\n\nSecond.")].concat();
    let (out, records, stopped) = run_scored(&tok, &ids, &["\n\n"], Some(&prompt));
    assert!(stopped);
    assert_eq!((out.reasoning.as_str(), out.content.as_str()), ("Plan.", "First."));
    let joined: Vec<u8> = records.iter().flat_map(|r| r.bytes.clone()).collect();
    assert_eq!(String::from_utf8(joined).unwrap(), "First.");
}

#[test]
fn characters_split_over_tokens_keep_their_records_together() {
    let Some(tok) = tokenizer() else { return };
    // a character the tokenizer spells with several byte-level tokens
    let ch = ["𓀀", "𪚥", "🫠", "𝔘", "龘"].into_iter().find(|c| tok.encode(c, false).unwrap().len() > 1).unwrap();
    let ids = tok.encode(&format!("ab{ch}cd{ch}"), false).unwrap();
    let (out, records, _) = run_scored(&tok, &ids, &[], None);
    assert_eq!(out.content, format!("ab{ch}cd{ch}"));
    let joined: Vec<u8> = records.iter().flat_map(|r| r.bytes.clone()).collect();
    assert_eq!(String::from_utf8(joined).unwrap(), out.content);
    // offsets are character positions in the text: the pieces of one character share it
    let text: Vec<char> = out.content.chars().collect();
    for r in &records {
        assert!(r.offset <= text.len());
        if !r.text.contains('\u{fffd}') {
            assert_eq!(text[r.offset..].iter().take(r.text.chars().count()).collect::<String>(), r.text);
        }
    }
    let ch_at = out.content.chars().position(|c| c.to_string() == ch).unwrap();
    assert!(records.iter().filter(|r| r.text.contains('\u{fffd}')).all(|r| r.offset == ch_at || r.offset == ch_at + 3));
    // a stop string on the split character: no record of its pieces escapes
    let (out, records, stopped) = run_scored(&tok, &ids, &[ch], None);
    assert!(stopped);
    assert_eq!(out.content, "ab");
    let joined: Vec<u8> = records.iter().flat_map(|r| r.bytes.clone()).collect();
    assert_eq!(String::from_utf8(joined).unwrap(), "ab");
}
