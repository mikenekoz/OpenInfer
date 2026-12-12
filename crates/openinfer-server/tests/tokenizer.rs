use std::path::PathBuf;
use std::sync::Arc;

use openinfer_server::tokenizer::{Detokenizer, SpecialTokens, TextTokenizer};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct TextFixture {
    texts: Vec<Text>,
    decodes: Vec<Decode>,
}

#[derive(Deserialize)]
struct Text {
    text: String,
    ids: Vec<u32>,
}

#[derive(Deserialize)]
struct Decode {
    ids: Vec<u32>,
    skip_special: String,
    keep_special: String,
}

fn check_stream_prefixes(tokenizer: &Arc<TextTokenizer>, ids: &[u32]) {
    for len in 0..=ids.len() {
        let prefix = &ids[..len];
        let mut stream = Detokenizer::new(Arc::clone(tokenizer));
        let mut text = String::new();
        for &id in prefix {
            text.push_str(&stream.push(id).unwrap());
        }
        text.push_str(&stream.finish().unwrap());
        assert_eq!(text, tokenizer.decode(prefix, true).unwrap(), "prefix {prefix:?}");
    }
}

#[test]
fn qwen3_5_tokenizer_matches_hf() {
    let dir = std::env::var_os("OPENINFER_QWEN3_5_4B")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::home_dir().unwrap().join("models/Qwen3.5-4B"));
    if !dir.join("tokenizer.json").exists() {
        eprintln!("skipped: no Qwen3.5-4B tokenizer.json");
        return;
    }
    let tokenizer = Arc::new(TextTokenizer::from_dir(&dir).unwrap());
    assert_eq!(tokenizer.eos_ids(), &[248044, 248046]);
    assert_eq!(tokenizer.token_id("</think>"), Some(248069));
    assert!(tokenizer.is_special(248046));
    assert!(!tokenizer.is_special(248069));
    assert_eq!(tokenizer.token_bytes(248046), b"<|im_end|>");
    assert!(tokenizer.token_bytes(tokenizer.vocab_size() as u32).is_empty());

    let fixture: TextFixture = serde_json::from_str(include_str!("fixtures/qwen3_5_text.json")).unwrap();
    for case in fixture.texts {
        assert_eq!(tokenizer.encode(&case.text, false).unwrap(), case.ids, "{}", case.text);
        let bytes: Vec<u8> = case.ids.iter().flat_map(|&id| tokenizer.token_bytes(id).iter().copied()).collect();
        assert_eq!(bytes, case.text.as_bytes(), "{}", case.text);
    }
    for case in fixture.decodes {
        assert_eq!(tokenizer.decode(&case.ids, false).unwrap(), case.keep_special);
        assert_eq!(tokenizer.decode(&case.ids, true).unwrap(), case.skip_special);
        check_stream_prefixes(&tokenizer, &case.ids);
    }
    #[derive(Deserialize)]
    struct Chat {
        ids: Option<Vec<u32>>,
    }
    #[derive(Deserialize)]
    struct Chats {
        chats: Vec<Chat>,
    }
    let fixture: Chats = serde_json::from_str(include_str!("fixtures/qwen3_5_chat.json")).unwrap();
    for ids in fixture.chats.into_iter().filter_map(|c| c.ids) {
        check_stream_prefixes(&tokenizer, &ids);
    }

    let ids = tokenizer.encode("👍", false).unwrap();
    let (&last, first) = ids.split_last().unwrap();
    assert!(!first.is_empty());
    let mut stream = Detokenizer::new(tokenizer);
    for &id in first {
        assert!(stream.push(id).unwrap().is_empty());
    }
    assert_eq!(stream.push(last).unwrap(), "👍");
    assert!(stream.finish().unwrap().is_empty());
}

#[test]
fn checkpoint_settings_and_eos_union() {
    let dir = std::env::temp_dir().join(format!("openinfer-tokenizer-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let tokenizer_json = json!({
        "version": "1.0",
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "[CLS]": 2, "[SEP]": 3}, "merges": []},
        "added_tokens": [{"id": 4, "content": "Ġé", "special": true, "single_word": false,
                          "lstrip": false, "rstrip": false, "normalized": false}],
        "post_processor": {"type": "BertProcessing", "cls": ["[CLS]", 2], "sep": ["[SEP]", 3]},
        "truncation": {"direction": "Right", "max_length": 3, "strategy": "LongestFirst", "stride": 0},
        "padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_id": 0, "pad_type_id": 0, "pad_token": "a"}
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json.to_string()).unwrap();
    let tokenizer = TextTokenizer::from_dir(&dir).unwrap();
    assert_eq!(tokenizer.special_tokens(), &SpecialTokens::default());
    assert!(tokenizer.eos_ids().is_empty());
    assert_eq!(tokenizer.encode("abba", false).unwrap(), [0, 1, 1, 0]);
    assert_eq!(tokenizer.encode("abba", true).unwrap(), [2, 0, 1, 1, 0, 3]);
    assert_eq!(tokenizer.token_bytes(4), "Ġé".as_bytes());

    let config = json!({"eos_token": {"content": "Ġé"}, "pad_token": "a"});
    std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"eos_token_id":[3, 1], "text_config":{"eos_token_id":0}}"#).unwrap();
    std::fs::write(dir.join("generation_config.json"), r#"{"eos_token_id":1, "text_config":{"eos_token_id":[2, 3]}}"#)
        .unwrap();
    let tokenizer = TextTokenizer::from_dir(&dir).unwrap();
    assert_eq!(tokenizer.eos_ids(), &[0, 1, 2, 3, 4]);
    assert_eq!(tokenizer.special_tokens(), &SpecialTokens { bos: None, eos: Some("Ġé".into()), pad: Some("a".into()) });
    std::fs::remove_dir_all(dir).unwrap();
}
