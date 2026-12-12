use std::path::PathBuf;

use openinfer_server::template::{ChatTemplate, TemplateError};
use openinfer_server::tokenizer::{SpecialTokens, TextTokenizer};
use serde::Deserialize;
use serde_json::{json, Map, Value};

#[derive(Deserialize)]
struct Fixture {
    chats: Vec<Chat>,
}

#[derive(Deserialize)]
struct Chat {
    name: String,
    messages: Value,
    tools: Option<Value>,
    #[serde(default)]
    kwargs: Map<String, Value>,
    add_generation_prompt: Option<bool>,
    #[serde(flatten)]
    expected: Expected,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Expected {
    Text { text: String, ids: Vec<u32> },
    Error { error: String },
}

#[test]
fn qwen3_5_template_matches_hf() {
    let dir = std::env::var_os("OPENINFER_QWEN3_5_4B")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::home_dir().unwrap().join("models/Qwen3.5-4B"));
    if !dir.join("tokenizer.json").exists() {
        eprintln!("skipped: no Qwen3.5-4B tokenizer.json");
        return;
    }
    let tokenizer = TextTokenizer::from_dir(&dir).unwrap();
    let template = ChatTemplate::from_dir(&dir, tokenizer.special_tokens()).unwrap();
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/qwen3_5_chat.json")).unwrap();
    for chat in fixture.chats {
        let result = template.render(
            &chat.messages,
            chat.tools.as_ref(),
            chat.add_generation_prompt.unwrap_or(true),
            &chat.kwargs,
        );
        match chat.expected {
            Expected::Text { text, ids } => {
                let rendered = result.unwrap();
                assert_eq!(rendered, text, "{}", chat.name);
                assert_eq!(tokenizer.encode(&rendered, false).unwrap(), ids, "{}", chat.name);
            }
            Expected::Error { error } => match result.unwrap_err() {
                TemplateError::Render { message } => assert_eq!(message, error, "{}", chat.name),
                e => panic!("{}: {e}", chat.name),
            },
        }
    }
}

#[test]
fn inline_tojson_and_raise_exception() {
    let template = ChatTemplate::from_source(
        "{% if tools %}{{ tools | tojson }}{% else %}{{ raise_exception('请提供 tools.') }}{% endif %}",
        &SpecialTokens::default(),
    )
    .unwrap();
    for (tools, expected) in [
        (json!({"a": 1, "b": [1, 2], "c": "中"}), r#"{"a": 1, "b": [1, 2], "c": "中"}"#),
        (json!({"z": "<>&", "a": {"y": ", :", "b": false}}), r#"{"z": "<>&", "a": {"y": ", :", "b": false}}"#),
    ] {
        assert_eq!(template.render(&json!([]), Some(&tools), true, &Map::new()).unwrap(), expected);
    }
    let error = template.render(&json!([]), None, true, &Map::new()).unwrap_err();
    assert!(matches!(error, TemplateError::Render { message } if message == "请提供 tools."));
}

#[test]
fn reserved_variables_and_undefined_attributes() {
    let template = ChatTemplate::from_source(
        "{{ messages[0].name }}{{ messages[0].missing }}{{ tools is none }}{{ add_generation_prompt }}\
         {{ bos_token is defined }}{{ eos_token }}{{ pad_token }}{{ extra }}\
         {% if messages[0].missing or messages[0].missing is string %}unexpected{% endif %}",
        &SpecialTokens { bos: None, eos: Some("<end>".into()), pad: Some("<pad>".into()) },
    )
    .unwrap();
    let kwargs = ["messages", "tools", "add_generation_prompt", "bos_token", "eos_token", "pad_token", "extra"]
        .into_iter()
        .map(|key| (key.to_string(), json!("kwarg")))
        .collect();
    assert_eq!(
        template.render(&json!([{"name": "user"}]), None, false, &kwargs).unwrap(),
        "userTrueFalseFalse<end><pad>kwarg"
    );
}

#[test]
fn inline_tojson_indent() {
    let template = ChatTemplate::from_source("{{ tools|tojson(indent=2) }}", &SpecialTokens::default()).unwrap();
    let tools = json!({"b": ["中", 2], "a": {}});
    assert_eq!(
        template.render(&json!([]), Some(&tools), false, &Map::new()).unwrap(),
        "{\n  \"b\": [\n    \"中\",\n    2\n  ],\n  \"a\": {}\n}"
    );
}

#[test]
fn tojson_matches_python_for_floats_and_escaped_unicode() {
    let template = ChatTemplate::from_source(
        "{{ tools|tojson(ensure_ascii=true, separators=[',', ':'], sort_keys=true) }}",
        &SpecialTokens::default(),
    )
    .unwrap();
    let tools = json!({"中": ["👍", 1e-5, -9.999999e-5, 1.1e-6, 1e16, -0.0], "a": "\u{7f}"});
    assert_eq!(
        template.render(&json!([]), Some(&tools), false, &Map::new()).unwrap(),
        r#"{"a":"\u007f","\u4e2d":["\ud83d\udc4d",1e-05,-9.999999e-05,1.1e-06,1e+16,-0.0]}"#
    );
}

#[test]
fn template_file_takes_precedence_over_config() {
    let dir = std::env::temp_dir().join(format!("openinfer-template-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"chat_template":"config {{ eos_token }}"}"#).unwrap();
    let render = || {
        let special = SpecialTokens { eos: Some("EOS".into()), ..SpecialTokens::default() };
        ChatTemplate::from_dir(&dir, &special).unwrap().render(&json!([]), None, false, &Map::new()).unwrap()
    };
    assert_eq!(render(), "config EOS");
    std::fs::write(dir.join("chat_template.jinja"), "file {{ eos_token }}").unwrap();
    assert_eq!(render(), "file EOS");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn branch_points_end_where_conversations_stop_sharing_text() {
    let dir = std::env::var_os("OPENINFER_QWEN3_5_4B")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::home_dir().unwrap().join("models/Qwen3.5-4B"));
    if !dir.join("tokenizer.json").exists() {
        eprintln!("skipped: no Qwen3.5-4B tokenizer.json");
        return;
    }
    let tok = TextTokenizer::from_dir(&dir).unwrap();
    let template = ChatTemplate::from_dir(&dir, tok.special_tokens()).unwrap();
    let kwargs = Map::new();
    let system =
        json!({ "role": "system", "content": "You answer questions about the shipping terms below.\n".repeat(20) });
    let conv = |msgs: Vec<Value>| Value::Array(msgs);
    let render = |m: &Value, tools: Option<&Value>| template.render(m, tools, true, &kwargs).unwrap();
    let hints = |m: &Value, tools: Option<&Value>| -> Vec<usize> {
        let text = render(m, tools);
        let ids = tok.encode(&text, false).unwrap();
        template
            .branch_points(m, tools, &kwargs, &text)
            .into_iter()
            .map(|b| tok.encode(&text[..b], false).unwrap().iter().zip(&ids).take_while(|(x, y)| x == y).count())
            .collect()
    };
    let lcp = |a: &Value, b: &Value| {
        let (x, y) = (tok.encode(&render(a, None), false).unwrap(), tok.encode(&render(b, None), false).unwrap());
        x.iter().zip(&y).take_while(|(p, q)| p == q).count()
    };

    // one question: the hint is exactly where two conversations with the same system prompt and
    // different questions stop sharing tokens
    let a = conv(vec![system.clone(), json!({ "role": "user", "content": "Can I ship cash?" })]);
    let b = conv(vec![system.clone(), json!({ "role": "user", "content": "How long does delivery take?" })]);
    assert_eq!(hints(&a, None), vec![lcp(&a, &b)]);

    // a second turn: the history before the last user message is a second hint, equal to the
    // tokens shared with a different follow-up question
    let turn2 = |q: &str| {
        conv(vec![
            system.clone(),
            json!({ "role": "user", "content": "Can I ship cash?" }),
            json!({ "role": "assistant", "content": "No, cash is not allowed." }),
            json!({ "role": "user", "content": q }),
        ])
    };
    let (c, d) = (turn2("What about checks?"), turn2("And gift cards?"));
    let h = hints(&c, None);
    assert_eq!(h, vec![lcp(&a, &b), lcp(&c, &d)]);
    assert!(h[0] < h[1]);

    // tools are rendered into the system part, so they are inside the first hint
    let tools = json!([{ "type": "function", "function": { "name": "track", "parameters": { "type": "object" } } }]);
    assert!(hints(&a, Some(&tools))[0] > hints(&a, None)[0]);

    // no user message: no hints
    assert!(template.branch_points(&conv(vec![system]), None, &kwargs, "").is_empty());
}
