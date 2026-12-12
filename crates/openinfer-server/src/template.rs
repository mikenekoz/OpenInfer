//! The checkpoint's chat template (Jinja), rendered like HuggingFace's
//! `apply_chat_template(..., tokenize=False)`.

use std::fmt::Write;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use minijinja::value::{Kwargs, ViaDeserialize};
use minijinja::{AutoEscape, Environment, Error, ErrorKind as JinjaErrorKind, Value as JinjaValue};
use serde_json::{Map, Value};

use crate::tokenizer::SpecialTokens;

#[derive(Debug, thiserror::Error)]
pub enum TemplateError {
    #[error("{}: {message}", .path.display())]
    Load { path: PathBuf, message: String },
    /// The template failed, or called `raise_exception(message)` (then `message` is exactly its
    /// argument): a client error.
    #[error("{message}")]
    Render { message: String },
}

impl TemplateError {
    fn load(path: &Path, error: impl std::fmt::Display) -> Self {
        Self::Load { path: path.to_owned(), message: error.to_string() }
    }

    fn render(error: Error) -> Self {
        Self::Render { message: error.detail().map(str::to_owned).unwrap_or_else(|| error.to_string()) }
    }
}

/// A compiled chat template; `Send + Sync`, shared by every request.
pub struct ChatTemplate {
    env: Environment<'static>,
    special: SpecialTokens,
}

impl ChatTemplate {
    /// `chat_template.jinja` in `dir`, else the `chat_template` string of `tokenizer_config.json`.
    pub fn from_dir(dir: &Path, special: &SpecialTokens) -> Result<Self, TemplateError> {
        let path = dir.join("chat_template.jinja");
        match fs::read_to_string(&path) {
            Ok(source) => Self::compile(source, &path, special),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                #[derive(serde::Deserialize)]
                struct Config {
                    chat_template: String,
                }
                let path = dir.join("tokenizer_config.json");
                let data = fs::read(&path).map_err(|e| TemplateError::load(&path, e))?;
                let config: Config = serde_json::from_slice(&data).map_err(|e| TemplateError::load(&path, e))?;
                Self::compile(config.chat_template, &path, special)
            }
            Err(e) => Err(TemplateError::load(&path, e)),
        }
    }

    /// Compile `source` with HuggingFace's Jinja settings: `trim_blocks`, `lstrip_blocks`, no
    /// autoescape, Python string methods (`startswith`, `split`, `rstrip`, ...), `namespace`,
    /// `raise_exception`, and a `tojson` that prints like Python's `json.dumps` (`", "` and
    /// `": "` separators, non-ASCII kept as is, keys in insertion order). `bos_token`,
    /// `eos_token` and `pad_token` are template variables.
    pub fn from_source(source: &str, special: &SpecialTokens) -> Result<Self, TemplateError> {
        Self::compile(source.to_owned(), Path::new("<string>"), special)
    }

    fn compile(source: String, path: &Path, special: &SpecialTokens) -> Result<Self, TemplateError> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> Result<(), Error> {
            Err(Error::new(JinjaErrorKind::InvalidOperation, message))
        });
        env.add_filter("tojson", tojson);
        env.add_template_owned("chat", source).map_err(|e| TemplateError::load(path, e))?;
        Ok(Self { env, special: special.clone() })
    }

    /// Render a conversation. `messages` and `tools` are JSON as the client sent them (key order
    /// preserved); `kwargs` are extra template variables (e.g. `enable_thinking`), applied first,
    /// so `messages`, `tools`, `add_generation_prompt` and the special tokens cannot be overridden.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateError> {
        let token = |s: &Option<String>| s.as_deref().map_or(JinjaValue::UNDEFINED, JinjaValue::from);
        let context: JinjaValue = kwargs
            .iter()
            .map(|(k, v)| (k.as_str(), JinjaValue::from_serialize(v)))
            .chain([
                ("messages", JinjaValue::from_serialize(messages)),
                ("tools", JinjaValue::from_serialize(tools)),
                ("add_generation_prompt", JinjaValue::from(add_generation_prompt)),
                ("bos_token", token(&self.special.bos)),
                ("eos_token", token(&self.special.eos)),
                ("pad_token", token(&self.special.pad)),
            ])
            .collect();
        self.env.get_template("chat").and_then(|template| template.render(context)).map_err(TemplateError::render)
    }
}

impl ChatTemplate {
    /// Byte lengths of `full` (the rendering of `messages`) after which other conversations
    /// are likely to continue differently: before the first user message (the system prompt and
    /// tool definitions) and before the last one (the history). Each is found by rendering the
    /// messages before that user message followed by a placeholder user message and taking the
    /// common prefix with `full`, so the template decides where the text actually stops being
    /// shared. Renderings the template refuses are skipped.
    pub fn branch_points(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        full: &str,
    ) -> Vec<usize> {
        let Some(list) = messages.as_array() else { return Vec::new() };
        let users: Vec<usize> = list.iter().enumerate().filter(|(_, m)| m["role"] == "user").map(|(i, _)| i).collect();
        let (Some(&first), Some(&last)) = (users.first(), users.last()) else { return Vec::new() };
        let mut points = Vec::new();
        for k in if first == last { vec![first] } else { vec![first, last] } {
            let mut probe = list[..k].to_vec();
            probe.push(serde_json::json!({ "role": "user", "content": "\u{1}" }));
            let Ok(text) = self.render(&Value::Array(probe), tools, false, kwargs) else { continue };
            let mut n = full.bytes().zip(text.bytes()).take_while(|(a, b)| a == b).count();
            while !full.is_char_boundary(n) {
                n -= 1;
            }
            if n > 0 && !points.contains(&n) {
                points.push(n);
            }
        }
        points
    }
}

/// HF's `tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`, which is
/// Python's `json.dumps` with those keyword arguments.
fn tojson(value: &JinjaValue, options: Kwargs) -> Result<String, Error> {
    let ensure_ascii = options.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let indent = match options.get::<Option<JinjaValue>>("indent")? {
        Some(v) => Some(match v.as_str() {
            Some(s) => s.to_owned(),
            None => " ".repeat(i32::try_from(v)?.max(0) as usize),
        }),
        None => None,
    };
    let separators = options
        .get::<Option<ViaDeserialize<[String; 2]>>>("separators")?
        .map(|s| s.0)
        .unwrap_or_else(|| [if indent.is_some() { "," } else { ", " }.into(), ": ".into()]);
    let mut json =
        serde_json::to_value(value).map_err(|e| Error::new(JinjaErrorKind::BadSerialization, e.to_string()))?;
    if options.get::<Option<bool>>("sort_keys")? == Some(true) {
        json.sort_all_objects();
    }
    options.assert_all_used()?;
    let mut out = String::new();
    JsonFormat { ensure_ascii, indent, separators }.write(&mut out, &json, 0);
    Ok(out)
}

struct JsonFormat {
    ensure_ascii: bool,
    indent: Option<String>,
    separators: [String; 2],
}

impl JsonFormat {
    fn write(&self, out: &mut String, value: &Value, depth: usize) {
        match value {
            Value::Array(items) => self.container(out, depth, ('[', ']'), items.iter(), |out, v| {
                self.write(out, v, depth + 1);
            }),
            Value::Object(map) => self.container(out, depth, ('{', '}'), map.iter(), |out, (k, v)| {
                self.string(out, k);
                out.push_str(&self.separators[1]);
                self.write(out, v, depth + 1);
            }),
            Value::String(s) => self.string(out, s),
            Value::Number(n) if n.is_f64() => write_json_float(out, n),
            scalar => write!(out, "{scalar}").unwrap(),
        }
    }

    fn container<T>(
        &self,
        out: &mut String,
        depth: usize,
        brackets: (char, char),
        items: impl ExactSizeIterator<Item = T>,
        write_item: impl Fn(&mut String, T),
    ) {
        out.push(brackets.0);
        if items.len() != 0 {
            for (i, item) in items.enumerate() {
                if i != 0 {
                    out.push_str(&self.separators[0]);
                }
                self.newline(out, depth + 1);
                write_item(out, item);
            }
            self.newline(out, depth);
        }
        out.push(brackets.1);
    }

    fn newline(&self, out: &mut String, depth: usize) {
        if let Some(indent) = &self.indent {
            out.push('\n');
            for _ in 0..depth {
                out.push_str(indent);
            }
        }
    }

    fn string(&self, out: &mut String, s: &str) {
        let quoted = serde_json::to_string(s).unwrap();
        if self.ensure_ascii {
            for ch in quoted.chars() {
                if ch >= '\u{7f}' {
                    for unit in ch.encode_utf16(&mut [0; 2]) {
                        write!(out, "\\u{unit:04x}").unwrap();
                    }
                } else {
                    out.push(ch);
                }
            }
        } else {
            out.push_str(&quoted);
        }
    }
}

fn write_json_float(out: &mut String, number: &serde_json::Number) {
    // Keep serde_json's shortest round-trip digits. Python uses scientific notation below 1e-4
    // and prints a sign and at least two exponent digits.
    let raw = number.to_string();
    if let Some((mantissa, exp)) = raw.split_once('e') {
        write!(out, "{mantissa}e{:+03}", exp.parse::<i32>().unwrap()).unwrap();
    } else if let Some(fraction) = raw.trim_start_matches('-').strip_prefix("0.0000") {
        let digits = fraction.trim_start_matches('0');
        if raw.starts_with('-') {
            out.push('-');
        }
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        write!(out, "e-{:02}", 5 + fraction.len() - digits.len()).unwrap();
    } else {
        out.push_str(&raw);
    }
}
