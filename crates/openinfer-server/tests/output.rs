//! `RequestOutput` on Qwen3.5's tokenizer: thinking tags by id, stop strings, multi-byte text.

use std::path::PathBuf;
use std::sync::Arc;

use openinfer_server::output::{ReasoningSplitter, RequestOutput, Split};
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

/// Run `ids` through a fresh `RequestOutput`; the collected parts and whether a stop string ended
/// it (then the tokens after it are not pushed).
fn run(tok: &Arc<TextTokenizer>, ids: &[u32], stop: &[&str], prompt: Option<&[u32]>) -> (Split, bool) {
    let splitter =
        prompt.map(|p| ReasoningSplitter::new(tok.token_id("<think>").unwrap(), tok.token_id("</think>").unwrap(), p));
    let mut out = RequestOutput::new(tok.clone(), stop.iter().map(|s| s.to_string()).collect(), splitter);
    let mut all = Split::default();
    for &id in ids {
        let (part, stopped) = out.push(id).unwrap();
        all.reasoning.push_str(&part.reasoning);
        all.content.push_str(&part.content);
        if stopped {
            return (all, true);
        }
    }
    let part = out.finish().unwrap();
    all.reasoning.push_str(&part.reasoning);
    all.content.push_str(&part.content);
    (all, false)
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
