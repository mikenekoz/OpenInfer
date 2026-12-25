//! The OpenAI-compatible wire format: requests, their validation into engine parameters, and
//! responses, stream chunks and errors (docs/design.md 7.9).

use base64::prelude::{Engine as _, BASE64_STANDARD as BASE64};
use serde::Deserialize;
use serde_json::{json, Map, Value};

/// An HTTP error formatted as OpenAI's `{"error": ...}` payload.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    /// OpenAI `"type"` field.
    pub kind: &'static str,
    pub param: Option<String>,
    pub code: Option<String>,
}

impl ApiError {
    pub fn invalid(param: &str, message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
            kind: "invalid_request_error",
            param: (!param.is_empty()).then(|| param.to_owned()),
            code: None,
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: 404,
            message: message.into(),
            kind: "invalid_request_error",
            param: None,
            code: Some("model_not_found".into()),
        }
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self { status: 503, message: message.into(), kind: "server_error", param: None, code: None }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self { status: 500, message: message.into(), kind: "server_error", param: None, code: None }
    }

    /// `{"error": {"message", "type", "param", "code"}}`
    pub fn body(&self) -> Value {
        json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": self.param,
                "code": self.code,
            }
        })
    }
}

/// Prompt of `POST /v1/completions`: a string, token ids, or a one-element batch of either.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum Prompt {
    Text(String),
    Ids(Vec<u32>),
    Texts(Vec<String>),
    IdLists(Vec<Vec<u32>>),
}

/// Stop sequences: a single string or a list of up to 4 strings.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

/// Options for SSE streaming.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
pub struct StreamOptions {
    pub include_usage: Option<bool>,
}

/// Sampling and streaming fields shared by completion and chat requests.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct CommonParams {
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub seed: Option<i64>,
    pub stop: Option<Stop>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub ignore_eos: Option<bool>,
    pub n: Option<u32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub logit_bias: Option<Map<String, Value>>,
    pub user: Option<String>,
}

/// `POST /v1/completions` request body.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: Prompt,
    pub max_tokens: Option<u32>,
    pub logprobs: Option<u32>,
    pub echo: Option<bool>,
    pub best_of: Option<u32>,
    pub suffix: Option<String>,
    #[serde(flatten)]
    pub common: CommonParams,
}

/// `POST /v1/chat/completions` request body.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub tools: Option<Value>,
    pub tool_choice: Option<Value>,
    pub max_tokens: Option<u32>,
    pub max_completion_tokens: Option<u32>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,
    pub response_format: Option<Value>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(flatten)]
    pub common: CommonParams,
}

/// Sampling defaults of the served model (the server's configuration; requests override them).
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
}

impl Default for SamplingDefaults {
    fn default() -> Self {
        Self { temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0 }
    }
}

impl SamplingDefaults {
    /// The same ranges a request's own values must be in. The error is the first field out of
    /// range and what is wrong with it.
    pub fn validate(&self) -> Result<(), (&'static str, String)> {
        let err = |field, range: &str, got: &dyn std::fmt::Display| Err((field, format!("must be {range}, got {got}")));
        if !(0.0..=2.0).contains(&self.temperature) {
            return err("temperature", "in [0, 2]", &self.temperature);
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return err("top_p", "in (0, 1]", &self.top_p);
        }
        if self.top_k < -1 {
            return err("top_k", "at least -1", &self.top_k);
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return err("min_p", "in [0, 1]", &self.min_p);
        }
        Ok(())
    }
}

/// Everything the engine and the output processing need from a request.
#[derive(Clone, Debug, PartialEq)]
pub struct GenParams {
    /// `None`: up to the context limit (the handler decides).
    pub max_tokens: Option<u32>,
    /// `0.0` selects greedy decoding.
    pub temperature: f32,
    pub top_p: f32,
    /// `0` means off (`-1` is normalized to `0`).
    pub top_k: i32,
    pub min_p: f32,
    pub seed: Option<i64>,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// `None`: no logprobs; `Some(k)`: chosen token + `k` alternatives.
    pub logprobs: Option<u32>,
    pub stream: bool,
    pub include_usage: bool,
}

/// Validated completion prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptInput {
    Text(String),
    Ids(Vec<u32>),
}

/// Chat inputs normalized for the chat template: messages array, tools, and template kwargs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatInput {
    pub messages: Value,
    pub tools: Option<Value>,
    pub template_kwargs: Map<String, Value>,
    /// Taken out of the messages, in their order; a part `{"type": kind}` is left in place of each.
    pub media: Vec<Media>,
}

/// An image, video or sound in a message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Media {
    /// `"image"`, `"video"` or `"audio"`.
    pub kind: &'static str,
    /// As the client says: a media type (`image/png`), or for audio a format (`wav`).
    pub format: String,
    pub data: Vec<u8>,
}

/// Validate a `/v1/completions` request into prompt input and engine parameters.
pub fn validate_completion(
    req: CompletionRequest,
    defaults: &SamplingDefaults,
) -> Result<(PromptInput, GenParams), ApiError> {
    let prompt = match req.prompt {
        Prompt::Text(s) => PromptInput::Text(s),
        Prompt::Ids(ids) => PromptInput::Ids(ids),
        Prompt::Texts(v) if v.len() > 1 => {
            return Err(ApiError::invalid("prompt", "batched prompts are not supported"));
        }
        Prompt::IdLists(v) if v.len() > 1 => {
            return Err(ApiError::invalid("prompt", "batched prompts are not supported"));
        }
        Prompt::Texts(mut v) => PromptInput::Text(v.pop().unwrap_or_default()),
        Prompt::IdLists(mut v) => PromptInput::Ids(v.pop().unwrap_or_default()),
    };
    let empty = match &prompt {
        PromptInput::Text(s) => s.is_empty(),
        PromptInput::Ids(ids) => ids.is_empty(),
    };
    if empty {
        return Err(ApiError::invalid("prompt", "prompt must not be empty"));
    }
    if req.max_tokens == Some(0) {
        return Err(ApiError::invalid("max_tokens", "max_tokens must be >= 1"));
    }
    if req.logprobs.is_some_and(|k| k > 5) {
        return Err(ApiError::invalid("logprobs", "logprobs must be in 0..=5"));
    }
    if req.echo == Some(true) {
        return Err(ApiError::invalid("echo", "echo is not supported"));
    }
    if req.best_of.is_some_and(|b| b != 1) {
        return Err(ApiError::invalid("best_of", "only best_of = 1 is supported"));
    }
    if req.suffix.as_deref().is_some_and(|s| !s.is_empty()) {
        return Err(ApiError::invalid("suffix", "suffix is not supported"));
    }
    let params = validate_common(req.common, defaults, req.max_tokens, req.logprobs)?;
    Ok((prompt, params))
}

/// Validate and normalize a `/v1/chat/completions` request into template inputs and parameters.
/// `media`: messages can have more than text.
pub fn validate_chat(
    req: ChatRequest,
    defaults: &SamplingDefaults,
    media: bool,
) -> Result<(ChatInput, GenParams), ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::invalid("messages", "messages must not be empty"));
    }
    let mut messages = req.messages;
    let mut found = media.then(Vec::new);
    for msg in &mut messages {
        normalize_message(msg, found.as_mut())?;
    }
    if req.tool_choice.as_ref().is_some_and(|v| !matches!(v.as_str(), Some("auto" | "none"))) {
        return Err(ApiError::invalid("tool_choice", "only tool_choice \"auto\" or \"none\" is supported"));
    }
    if req.response_format.as_ref().is_some_and(|v| v.get("type").and_then(Value::as_str) != Some("text")) {
        return Err(ApiError::invalid("response_format", "only response_format type \"text\" is supported"));
    }
    let max_tokens = match (req.max_tokens, req.max_completion_tokens) {
        (Some(_), Some(_)) => {
            return Err(ApiError::invalid("max_tokens", "cannot specify both max_tokens and max_completion_tokens"));
        }
        (Some(0), None) => return Err(ApiError::invalid("max_tokens", "max_tokens must be >= 1")),
        (None, Some(0)) => {
            return Err(ApiError::invalid("max_completion_tokens", "max_completion_tokens must be >= 1"));
        }
        (a, b) => a.or(b),
    };
    let logprobs = match (req.logprobs.unwrap_or(false), req.top_logprobs) {
        (false, None) => None,
        (false, Some(_)) => {
            return Err(ApiError::invalid("top_logprobs", "top_logprobs requires logprobs=true"));
        }
        (true, None) => Some(0),
        (true, Some(k)) if k <= 20 => Some(k),
        (true, Some(_)) => return Err(ApiError::invalid("top_logprobs", "top_logprobs must be in 0..=20")),
    };
    let template_kwargs = req.chat_template_kwargs.unwrap_or_default();
    for (k, v) in &template_kwargs {
        if k != "enable_thinking" {
            return Err(ApiError::invalid(
                "chat_template_kwargs",
                format!("unsupported chat_template_kwargs key: {k}"),
            ));
        }
        if !v.is_boolean() {
            return Err(ApiError::invalid("chat_template_kwargs", "enable_thinking must be a boolean"));
        }
    }
    let params = validate_common(req.common, defaults, max_tokens, logprobs)?;
    // "none": the model is not offered the tools at all
    let tools = req.tools.filter(|_| req.tool_choice.as_ref().and_then(Value::as_str) != Some("none"));
    let media = found.unwrap_or_default();
    Ok((ChatInput { messages: Value::Array(messages), tools, template_kwargs, media }, params))
}

/// Take the medium out of a content part of `type` `kind`; `None`: it is not one.
fn take_media(kind: &str, part: &Map<String, Value>) -> Option<Result<Media, ApiError>> {
    let invalid = |message: String| ApiError::invalid("messages", message);
    let field = part.get(kind);
    let decode = |data: &str| BASE64.decode(data).map_err(|e| invalid(format!("{kind}: invalid base64: {e}")));
    let from_url = |kind_name: &'static str| {
        let url = field.and_then(|f| f.as_str().or_else(|| f.get("url")?.as_str()));
        let url = url.ok_or_else(|| invalid(format!("{kind} content part must have {kind}.url")))?;
        // fetching what a client names would let it reach what this machine can reach
        let data = url.strip_prefix("data:").and_then(|d| d.split_once(";base64,"));
        let (format, data) =
            data.ok_or_else(|| invalid(format!("{kind}: only data:<type>;base64,<data> URLs are supported")))?;
        Ok(Media { kind: kind_name, format: format.into(), data: decode(data)? })
    };
    Some(match kind {
        "image_url" => from_url("image"),
        "video_url" => from_url("video"),
        "input_audio" => (|| {
            let text = |name| field.and_then(|f| f.get(name)?.as_str());
            let missing = || invalid("input_audio content part must have input_audio.data and .format".into());
            let (data, format) = text("data").zip(text("format")).ok_or_else(missing)?;
            Ok(Media { kind: "audio", format: format.into(), data: decode(data)? })
        })(),
        _ => return None,
    })
}

fn normalize_message(msg: &mut Value, mut media: Option<&mut Vec<Media>>) -> Result<(), ApiError> {
    let Some(obj) = msg.as_object_mut() else {
        return Err(ApiError::invalid("messages", "each message must be an object"));
    };
    let is_assistant = match obj.get("role").and_then(Value::as_str) {
        Some("assistant") => true,
        Some("system" | "user" | "tool") => false,
        _ => {
            return Err(ApiError::invalid("messages", "message role must be system, user, assistant, or tool"));
        }
    };
    match obj.get_mut("content") {
        None | Some(Value::Null | Value::String(_)) => {}
        Some(Value::Array(parts)) => {
            for part in parts {
                let Some(part_obj) = part.as_object() else {
                    return Err(ApiError::invalid("messages", "content part must be an object"));
                };
                if let Some(media) = media.as_deref_mut() {
                    let kind = part_obj.get("type").and_then(Value::as_str).unwrap_or_default();
                    if let Some(found) = take_media(kind, part_obj) {
                        let found = found?;
                        *part = json!({ "type": found.kind });
                        media.push(found);
                        continue;
                    }
                }
                if part_obj.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(ApiError::invalid("messages", "only text content is supported"));
                }
                if !part_obj.get("text").is_some_and(Value::is_string) {
                    return Err(ApiError::invalid("messages", "text content part must have a string text field"));
                }
            }
        }
        Some(_) => {
            return Err(ApiError::invalid(
                "messages",
                "message content must be a string, null, or an array of text parts",
            ));
        }
    }
    if !is_assistant {
        return Ok(());
    }
    let Some(tc) = obj.get_mut("tool_calls").filter(|v| !v.is_null()) else {
        return Ok(());
    };
    let Some(calls) = tc.as_array_mut() else {
        return Err(ApiError::invalid("messages", "tool_calls must be an array"));
    };
    for call in calls {
        let Some(args) = call.get_mut("function").and_then(|f| f.get_mut("arguments")) else {
            continue;
        };
        if let Some(raw) = args.as_str() {
            let parsed: Map<String, Value> = serde_json::from_str(raw)
                .map_err(|e| ApiError::invalid("messages", format!("invalid tool_calls arguments: {e}")))?;
            *args = Value::Object(parsed);
        } else if !args.is_object() {
            return Err(ApiError::invalid("messages", "tool_calls arguments must be a JSON object or string"));
        }
    }
    Ok(())
}

fn validate_common(
    common: CommonParams,
    defaults: &SamplingDefaults,
    max_tokens: Option<u32>,
    logprobs: Option<u32>,
) -> Result<GenParams, ApiError> {
    if common.n.is_some_and(|n| n != 1) {
        return Err(ApiError::invalid("n", "only n = 1 is supported"));
    }
    if common.presence_penalty.is_some_and(|v| v != 0.0) {
        return Err(ApiError::invalid("presence_penalty", "presence_penalty is not supported"));
    }
    if common.frequency_penalty.is_some_and(|v| v != 0.0) {
        return Err(ApiError::invalid("frequency_penalty", "frequency_penalty is not supported"));
    }
    if common.repetition_penalty.is_some_and(|v| v != 1.0) {
        return Err(ApiError::invalid("repetition_penalty", "repetition_penalty is not supported"));
    }
    if common.logit_bias.as_ref().is_some_and(|m| !m.is_empty()) {
        return Err(ApiError::invalid("logit_bias", "logit_bias is not supported"));
    }

    let temperature = common.temperature.unwrap_or(defaults.temperature);
    if !(0.0..=2.0).contains(&temperature) {
        return Err(ApiError::invalid("temperature", "temperature must be in [0, 2]"));
    }
    let top_p = common.top_p.unwrap_or(defaults.top_p);
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err(ApiError::invalid("top_p", "top_p must be in (0, 1]"));
    }
    let top_k = match common.top_k.unwrap_or(defaults.top_k) {
        -1 | 0 => 0,
        k if k >= 1 => k,
        _ => return Err(ApiError::invalid("top_k", "top_k must be -1, 0, or >= 1")),
    };
    let min_p = common.min_p.unwrap_or(defaults.min_p);
    if !(0.0..=1.0).contains(&min_p) {
        return Err(ApiError::invalid("min_p", "min_p must be in [0, 1]"));
    }

    let stop = match common.stop {
        None => Vec::new(),
        Some(Stop::One(s)) => vec![s],
        Some(Stop::Many(v)) => v,
    };
    if stop.len() > 4 {
        return Err(ApiError::invalid("stop", "at most 4 stop sequences are supported"));
    }
    if stop.iter().any(String::is_empty) {
        return Err(ApiError::invalid("stop", "stop sequences must not be empty"));
    }

    let stream = common.stream.unwrap_or(false);
    let include_usage = common.stream_options.and_then(|o| o.include_usage).unwrap_or(false);
    if include_usage && !stream {
        return Err(ApiError::invalid("stream_options", "include_usage requires stream=true"));
    }

    Ok(GenParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        min_p,
        seed: common.seed,
        stop,
        stop_token_ids: common.stop_token_ids.unwrap_or_default(),
        ignore_eos: common.ignore_eos.unwrap_or(false),
        logprobs,
        stream,
        include_usage,
    })
}

/// Token counts reported in a response or final usage chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
}

/// One generated token's logprob record.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub text: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top: Vec<(String, Vec<u8>, f32)>,
    /// Where the token's text starts in the whole completion, in characters (`text_offset`).
    pub offset: usize,
}

/// Why generation ended (`cancel` never reaches a client).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// Common header fields of responses and stream chunks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResponseHeader {
    pub id: String,
    pub created: u64,
    pub model: String,
}

pub fn completion_response(
    h: &ResponseHeader,
    text: &str,
    finish: FinishReason,
    logprobs: Option<&[TokenLogprob]>,
    usage: &Usage,
) -> Value {
    envelope(h, "text_completion", completion_choice(text, Some(finish), logprobs), Some(usage))
}

pub fn completion_chunk(
    h: &ResponseHeader,
    text: &str,
    finish: Option<FinishReason>,
    logprobs: Option<&[TokenLogprob]>,
) -> Value {
    envelope(h, "text_completion", completion_choice(text, finish, logprobs), None)
}

pub fn chat_response(
    h: &ResponseHeader,
    content: &str,
    reasoning: &str,
    finish: FinishReason,
    logprobs: Option<&[TokenLogprob]>,
    usage: &Usage,
) -> Value {
    let mut message = Map::new();
    message.insert("role".into(), Value::from("assistant"));
    let content_val = if content.is_empty() && !reasoning.is_empty() { Value::Null } else { Value::from(content) };
    message.insert("content".into(), content_val);
    if !reasoning.is_empty() {
        message.insert("reasoning_content".into(), Value::from(reasoning));
    }
    envelope(h, "chat.completion", chat_choice("message", message, Some(finish), logprobs), Some(usage))
}

/// `role`: true on the first chunk (`"role": "assistant"`); reasoning / content deltas are omitted
/// when empty; `finish` on the last chunk.
pub fn chat_chunk(
    h: &ResponseHeader,
    role: bool,
    content: &str,
    reasoning: &str,
    finish: Option<FinishReason>,
    logprobs: Option<&[TokenLogprob]>,
) -> Value {
    let mut delta = Map::new();
    if role {
        delta.insert("role".into(), Value::from("assistant"));
    }
    if !content.is_empty() {
        delta.insert("content".into(), Value::from(content));
    }
    if !reasoning.is_empty() {
        delta.insert("reasoning_content".into(), Value::from(reasoning));
    }
    envelope(h, "chat.completion.chunk", chat_choice("delta", delta, finish, logprobs), None)
}

/// The usage-only chunk sent before `[DONE]` with `include_usage`: `choices: []`.
pub fn usage_chunk(h: &ResponseHeader, chat: bool, usage: &Usage) -> Value {
    let object = if chat { "chat.completion.chunk" } else { "text_completion" };
    envelope(h, object, Value::Array(Vec::new()), Some(usage))
}

/// `{"object": "list", "data": [{"id", "object": "model", "created", "owned_by": "openinfer"}]}`
pub fn models_response(model: &str, created: u64) -> Value {
    json!({
        "object": "list",
        "data": [{
            "id": model,
            "object": "model",
            "created": created,
            "owned_by": "openinfer",
        }],
    })
}

fn envelope(h: &ResponseHeader, object: &str, choices: Value, usage: Option<&Usage>) -> Value {
    let mut out = Map::new();
    out.insert("id".into(), Value::from(h.id.as_str()));
    out.insert("object".into(), Value::from(object));
    out.insert("created".into(), Value::from(h.created));
    out.insert("model".into(), Value::from(h.model.as_str()));
    out.insert("choices".into(), choices);
    if let Some(usage) = usage {
        out.insert("usage".into(), usage_json(usage));
    }
    Value::Object(out)
}

fn completion_choice(text: &str, finish: Option<FinishReason>, logprobs: Option<&[TokenLogprob]>) -> Value {
    json!([{
        "text": text,
        "index": 0,
        "logprobs": logprobs.map_or(Value::Null, completion_logprobs),
        "finish_reason": finish.map(FinishReason::as_str),
    }])
}

fn chat_choice(
    field: &str,
    body: Map<String, Value>,
    finish: Option<FinishReason>,
    logprobs: Option<&[TokenLogprob]>,
) -> Value {
    let mut choice = Map::new();
    choice.insert("index".into(), Value::from(0u32));
    choice.insert(field.into(), Value::Object(body));
    choice.insert("logprobs".into(), logprobs.map_or(Value::Null, chat_logprobs));
    choice.insert("finish_reason".into(), finish.map_or(Value::Null, |f| Value::from(f.as_str())));
    Value::Array(vec![Value::Object(choice)])
}

fn usage_json(usage: &Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens),
        "prompt_tokens_details": {
            "cached_tokens": usage.cached_tokens,
        },
    })
}

fn completion_logprobs(items: &[TokenLogprob]) -> Value {
    let mut tokens = Vec::with_capacity(items.len());
    let mut token_logprobs = Vec::with_capacity(items.len());
    let mut top_logprobs = Vec::with_capacity(items.len());
    let mut text_offset = Vec::with_capacity(items.len());
    for item in items {
        tokens.push(Value::String(item.text.clone()));
        token_logprobs.push(Value::from(item.logprob));
        let top: Map<String, Value> = item.top.iter().map(|(tok, _, lp)| (tok.clone(), Value::from(*lp))).collect();
        top_logprobs.push(Value::Object(top));
        text_offset.push(Value::from(item.offset));
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

fn chat_logprobs(items: &[TokenLogprob]) -> Value {
    let content: Vec<Value> = items
        .iter()
        .map(|item| {
            let top: Vec<Value> = item
                .top
                .iter()
                .map(|(tok, bytes, lp)| json!({ "token": tok, "logprob": lp, "bytes": bytes }))
                .collect();
            json!({
                "token": item.text,
                "logprob": item.logprob,
                "bytes": item.bytes,
                "top_logprobs": top,
            })
        })
        .collect();
    json!({ "content": content })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_completion(v: Value) -> Result<(PromptInput, GenParams), ApiError> {
        let req: CompletionRequest = serde_json::from_value(v).expect("deserialize completion");
        validate_completion(req, &SamplingDefaults::default())
    }

    fn parse_chat(v: Value) -> Result<(ChatInput, GenParams), ApiError> {
        let req: ChatRequest = serde_json::from_value(v).expect("deserialize chat");
        validate_chat(req, &SamplingDefaults::default(), false)
    }

    fn assert_invalid(err: ApiError, param: &str) {
        assert_eq!(err.status, 400, "err={err:?}");
        assert_eq!(err.kind, "invalid_request_error", "err={err:?}");
        assert_eq!(err.param.as_deref(), Some(param), "err={err:?}");
        assert_eq!(err.code, None, "err={err:?}");
    }

    fn keys(v: &Value) -> Vec<&str> {
        v.as_object().unwrap().keys().map(String::as_str).collect()
    }

    #[test]
    fn completion_sdk_body_defaults_and_overrides() {
        let defaults = SamplingDefaults { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0.05 };
        let raw = r#"{
            "model": "Qwen/Qwen3.5-4B",
            "prompt": "Hello",
            "n": 1,
            "best_of": 1,
            "echo": false,
            "suffix": "",
            "presence_penalty": 0,
            "frequency_penalty": 0.0,
            "repetition_penalty": 1.0,
            "logit_bias": {},
            "stream": false,
            "stream_options": { "include_usage": false, "extra": 1 },
            "user": "u-1",
            "store": true,
            "metadata": { "trace": "abc" }
        }"#;
        let req: CompletionRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.model.as_deref(), Some("Qwen/Qwen3.5-4B"));
        let (prompt, params) = validate_completion(req, &defaults).unwrap();
        assert_eq!(prompt, PromptInput::Text("Hello".into()));
        assert_eq!(
            params,
            GenParams {
                max_tokens: None,
                temperature: 0.6,
                top_p: 0.95,
                top_k: 20,
                min_p: 0.05,
                seed: None,
                stop: vec![],
                stop_token_ids: vec![],
                ignore_eos: false,
                logprobs: None,
                stream: false,
                include_usage: false,
            }
        );

        let override_body = json!({
            "prompt": [10, 20, 30],
            "max_tokens": 64,
            "temperature": 0.0,
            "top_p": 0.8,
            "top_k": -1,
            "min_p": 0.1,
            "seed": 42,
            "stop": "END",
            "stop_token_ids": [1, 2],
            "ignore_eos": true,
            "logprobs": 5,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        let req: CompletionRequest = serde_json::from_value(override_body).unwrap();
        let (prompt, params) = validate_completion(req, &defaults).unwrap();
        assert_eq!(prompt, PromptInput::Ids(vec![10, 20, 30]));
        assert_eq!(
            params,
            GenParams {
                max_tokens: Some(64),
                temperature: 0.0,
                top_p: 0.8,
                top_k: 0,
                min_p: 0.1,
                seed: Some(42),
                stop: vec!["END".into()],
                stop_token_ids: vec![1, 2],
                ignore_eos: true,
                logprobs: Some(5),
                stream: true,
                include_usage: true,
            }
        );

        assert_eq!(
            SamplingDefaults::default(),
            SamplingDefaults { temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0 }
        );
    }

    #[test]
    fn completion_prompt_shapes() {
        assert_eq!(parse_completion(json!({ "prompt": "hi" })).unwrap().0, PromptInput::Text("hi".into()));
        assert_eq!(parse_completion(json!({ "prompt": ["hi"] })).unwrap().0, PromptInput::Text("hi".into()));
        assert_eq!(parse_completion(json!({ "prompt": [1, 2] })).unwrap().0, PromptInput::Ids(vec![1, 2]));
        assert_eq!(parse_completion(json!({ "prompt": [[1, 2]] })).unwrap().0, PromptInput::Ids(vec![1, 2]));
        assert_eq!(parse_completion(json!({ "prompt": "hi", "logprobs": 0 })).unwrap().1.logprobs, Some(0));

        for empty in [json!(""), json!([]), json!([""]), json!([[]])] {
            assert_invalid(parse_completion(json!({ "prompt": empty })).unwrap_err(), "prompt");
        }
        for batched in [json!(["a", "b"]), json!([[1], [2]])] {
            let err = parse_completion(json!({ "prompt": batched })).unwrap_err();
            assert_invalid(err.clone(), "prompt");
            assert_eq!(err.message, "batched prompts are not supported");
        }
    }

    #[test]
    fn chat_sdk_body_and_normalization() {
        let raw = r#"{
            "model": "Qwen/Qwen3.5-4B",
            "messages": [
                { "role": "system", "content": "Be brief." },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Weather in " },
                        { "type": "text", "text": "Paris?" }
                    ]
                },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": "{\"city\":\"Paris\",\"unit\":\"c\"}"
                            }
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "ping",
                                "arguments": { "host": "a" }
                            }
                        }
                    ]
                },
                { "role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 20}" }
            ],
            "tools": [{ "type": "function", "function": { "name": "get_weather" } }],
            "tool_choice": "auto",
            "max_completion_tokens": 128,
            "logprobs": true,
            "top_logprobs": 20,
            "response_format": { "type": "text" },
            "chat_template_kwargs": { "enable_thinking": false },
            "stop": ["a", "b", "c", "d"],
            "top_k": -1,
            "user": "u-2",
            "store": false,
            "metadata": { "env": "test" }
        }"#;
        let req: ChatRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.model.as_deref(), Some("Qwen/Qwen3.5-4B"));
        let (chat, params) = validate_chat(req, &SamplingDefaults::default(), false).unwrap();
        assert_eq!(
            chat.messages[1]["content"],
            json!([
                { "type": "text", "text": "Weather in " },
                { "type": "text", "text": "Paris?" }
            ])
        );
        assert_eq!(chat.messages[2]["tool_calls"][0]["function"]["arguments"], json!({ "city": "Paris", "unit": "c" }));
        assert_eq!(chat.messages[2]["tool_calls"][1]["function"]["arguments"], json!({ "host": "a" }));
        assert_eq!(chat.tools, Some(json!([{ "type": "function", "function": { "name": "get_weather" } }])));
        assert_eq!(chat.template_kwargs.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(params.max_tokens, Some(128));
        assert_eq!(params.logprobs, Some(20));
        assert_eq!(params.top_k, 0);
        assert_eq!(params.stop, vec!["a", "b", "c", "d"]);

        let tools = json!([{ "type": "function", "function": { "name": "f" } }]);
        let (chat, p) = parse_chat(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": tools,
            "tool_choice": "none",
            "logprobs": true
        }))
        .unwrap();
        assert_eq!(p.logprobs, Some(0));
        // "none": the template is not given the tools
        assert_eq!(chat.tools, None);
        let (chat, _) =
            parse_chat(json!({ "messages": [{ "role": "user", "content": "hi" }], "tools": tools })).unwrap();
        assert_eq!(chat.tools, Some(tools));
    }

    #[test]
    fn sampling_defaults_ranges() {
        assert!(SamplingDefaults::default().validate().is_ok());
        let qwen = SamplingDefaults { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0 };
        assert!(qwen.validate().is_ok());
        for bad in [
            SamplingDefaults { temperature: -1.0, ..qwen.clone() },
            SamplingDefaults { top_p: 0.0, ..qwen.clone() },
            SamplingDefaults { top_k: -2, ..qwen.clone() },
            SamplingDefaults { min_p: f32::NAN, ..qwen.clone() },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn completion_and_common_validation_errors() {
        let cases = [
            (json!({ "prompt": "hi", "max_tokens": 0 }), "max_tokens"),
            (json!({ "prompt": "hi", "logprobs": 6 }), "logprobs"),
            (json!({ "prompt": "hi", "echo": true }), "echo"),
            (json!({ "prompt": "hi", "best_of": 0 }), "best_of"),
            (json!({ "prompt": "hi", "best_of": 2 }), "best_of"),
            (json!({ "prompt": "hi", "suffix": "end" }), "suffix"),
            (json!({ "prompt": "hi", "n": 0 }), "n"),
            (json!({ "prompt": "hi", "n": 2 }), "n"),
            (json!({ "prompt": "hi", "temperature": -0.1 }), "temperature"),
            (json!({ "prompt": "hi", "temperature": 2.1 }), "temperature"),
            (json!({ "prompt": "hi", "temperature": 1e40_f64 }), "temperature"),
            (json!({ "prompt": "hi", "top_p": 0.0 }), "top_p"),
            (json!({ "prompt": "hi", "top_p": -0.1 }), "top_p"),
            (json!({ "prompt": "hi", "top_p": 1.1 }), "top_p"),
            (json!({ "prompt": "hi", "top_p": 1e40_f64 }), "top_p"),
            (json!({ "prompt": "hi", "top_k": -2 }), "top_k"),
            (json!({ "prompt": "hi", "min_p": -0.1 }), "min_p"),
            (json!({ "prompt": "hi", "min_p": 1.1 }), "min_p"),
            (json!({ "prompt": "hi", "min_p": 1e40_f64 }), "min_p"),
            (json!({ "prompt": "hi", "stop": "" }), "stop"),
            (json!({ "prompt": "hi", "stop": ["ok", ""] }), "stop"),
            (json!({ "prompt": "hi", "stop": ["1", "2", "3", "4", "5"] }), "stop"),
            (json!({ "prompt": "hi", "stream_options": { "include_usage": true } }), "stream_options"),
            (json!({ "prompt": "hi", "stream": false, "stream_options": { "include_usage": true } }), "stream_options"),
            (json!({ "prompt": "hi", "presence_penalty": 0.5 }), "presence_penalty"),
            (json!({ "prompt": "hi", "presence_penalty": 1e40_f64 }), "presence_penalty"),
            (json!({ "prompt": "hi", "frequency_penalty": -0.2 }), "frequency_penalty"),
            (json!({ "prompt": "hi", "frequency_penalty": 1e40_f64 }), "frequency_penalty"),
            (json!({ "prompt": "hi", "repetition_penalty": 1.1 }), "repetition_penalty"),
            (json!({ "prompt": "hi", "repetition_penalty": 0.0 }), "repetition_penalty"),
            (json!({ "prompt": "hi", "repetition_penalty": 1e40_f64 }), "repetition_penalty"),
            (json!({ "prompt": "hi", "logit_bias": { "42": 1.0 } }), "logit_bias"),
        ];
        for (body, param) in cases {
            assert_invalid(parse_completion(body).unwrap_err(), param);
        }

        let inf_req: CompletionRequest = serde_json::from_str(r#"{"prompt":"hi","temperature":1e40}"#).unwrap();
        assert_invalid(validate_completion(inf_req, &SamplingDefaults::default()).unwrap_err(), "temperature");

        let nan_cases: [(CommonParams, &str); 6] = [
            (CommonParams { temperature: Some(f32::NAN), ..Default::default() }, "temperature"),
            (CommonParams { top_p: Some(f32::NAN), ..Default::default() }, "top_p"),
            (CommonParams { min_p: Some(f32::NAN), ..Default::default() }, "min_p"),
            (CommonParams { presence_penalty: Some(f32::NAN), ..Default::default() }, "presence_penalty"),
            (CommonParams { frequency_penalty: Some(f32::NAN), ..Default::default() }, "frequency_penalty"),
            (CommonParams { repetition_penalty: Some(f32::NAN), ..Default::default() }, "repetition_penalty"),
        ];
        for (common, param) in nan_cases {
            let req = CompletionRequest {
                model: None,
                prompt: Prompt::Text("hi".into()),
                max_tokens: None,
                logprobs: None,
                echo: None,
                best_of: None,
                suffix: None,
                common,
            };
            assert_invalid(validate_completion(req, &SamplingDefaults::default()).unwrap_err(), param);
        }
    }

    #[test]
    fn chat_validation_errors() {
        let ok_msg = json!([{ "role": "user", "content": "hi" }]);
        let cases = [
            (json!({ "messages": [] }), "messages"),
            (json!({ "messages": ["not an object"] }), "messages"),
            (json!({ "messages": [{ "role": "developer", "content": "hi" }] }), "messages"),
            (json!({ "messages": [{ "content": "hi" }] }), "messages"),
            (json!({ "messages": [{ "role": "user", "content": 123 }] }), "messages"),
            (json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "text": 1 }] }] }), "messages"),
            (
                json!({
                    "messages": [{
                        "role": "assistant",
                        "tool_calls": [{ "function": { "name": "f", "arguments": "{bad" } }]
                    }]
                }),
                "messages",
            ),
            (
                json!({
                    "messages": [{
                        "role": "assistant",
                        "tool_calls": [{ "function": { "name": "f", "arguments": "[1,2]" } }]
                    }]
                }),
                "messages",
            ),
            (json!({ "messages": ok_msg, "max_tokens": 10, "max_completion_tokens": 20 }), "max_tokens"),
            (json!({ "messages": ok_msg, "max_tokens": 0 }), "max_tokens"),
            (json!({ "messages": ok_msg, "max_completion_tokens": 0 }), "max_completion_tokens"),
            (json!({ "messages": ok_msg, "top_logprobs": 1 }), "top_logprobs"),
            (json!({ "messages": ok_msg, "logprobs": false, "top_logprobs": 0 }), "top_logprobs"),
            (json!({ "messages": ok_msg, "logprobs": true, "top_logprobs": 21 }), "top_logprobs"),
            (json!({ "messages": ok_msg, "response_format": { "type": "json_object" } }), "response_format"),
            (json!({ "messages": ok_msg, "response_format": { "type": "json_schema" } }), "response_format"),
            (json!({ "messages": ok_msg, "tool_choice": "required" }), "tool_choice"),
            (
                json!({
                    "messages": ok_msg,
                    "tool_choice": { "type": "function", "function": { "name": "f" } }
                }),
                "tool_choice",
            ),
            (json!({ "messages": ok_msg, "chat_template_kwargs": { "other": true } }), "chat_template_kwargs"),
            (
                json!({ "messages": ok_msg, "chat_template_kwargs": { "enable_thinking": "yes" } }),
                "chat_template_kwargs",
            ),
        ];
        for (body, param) in cases {
            assert_invalid(parse_chat(body).unwrap_err(), param);
        }

        let image_err = parse_chat(json!({
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": "https://example.com/a.png" } }]
            }]
        }))
        .unwrap_err();
        assert_invalid(image_err.clone(), "messages");
        assert_eq!(image_err.message, "only text content is supported");
    }

    #[test]
    fn api_error_bodies() {
        let e = ApiError::invalid("temperature", "out of range");
        assert_eq!(e.status, 400);
        assert_eq!(e.to_string(), "out of range");
        let body = e.body();
        assert_eq!(keys(&body["error"]), ["message", "type", "param", "code"]);
        assert_eq!(
            body,
            json!({
                "error": {
                    "message": "out of range",
                    "type": "invalid_request_error",
                    "param": "temperature",
                    "code": null
                }
            })
        );

        assert_eq!(ApiError::invalid("", "bad json").body()["error"]["param"], Value::Null);

        let e = ApiError::not_found("model foo not found");
        assert_eq!(e.status, 404);
        assert_eq!(
            e.body(),
            json!({
                "error": {
                    "message": "model foo not found",
                    "type": "invalid_request_error",
                    "param": null,
                    "code": "model_not_found"
                }
            })
        );

        let e = ApiError::unavailable("overloaded");
        assert_eq!(e.status, 503);
        assert_eq!(
            e.body(),
            json!({
                "error": {
                    "message": "overloaded",
                    "type": "server_error",
                    "param": null,
                    "code": null
                }
            })
        );

        let e = ApiError::internal("engine failed");
        assert_eq!(e.status, 500);
        assert_eq!(
            e.body(),
            json!({
                "error": {
                    "message": "engine failed",
                    "type": "server_error",
                    "param": null,
                    "code": null
                }
            })
        );
    }

    #[test]
    fn response_and_chunk_shapes() {
        let h = ResponseHeader { id: "id-1".into(), created: 1700000000, model: "qwen".into() };
        let usage = Usage { prompt_tokens: 10, completion_tokens: 3, cached_tokens: 4 };
        let lps = vec![
            TokenLogprob {
                text: "你好".into(),
                bytes: "你好".as_bytes().to_vec(),
                logprob: -0.5,
                top: vec![],
                offset: 0,
            },
            TokenLogprob {
                text: "!".into(),
                bytes: b"!".to_vec(),
                logprob: -0.25,
                top: vec![("!".into(), b"!".to_vec(), -0.25), ("?".into(), b"?".to_vec(), -1.5)],
                offset: 2,
            },
        ];

        let comp = completion_response(&h, "你好!", FinishReason::Stop, Some(&lps), &usage);
        assert_eq!(keys(&comp), ["id", "object", "created", "model", "choices", "usage"]);
        assert_eq!(keys(&comp["choices"][0]), ["text", "index", "logprobs", "finish_reason"]);
        assert_eq!(
            comp,
            json!({
                "id": "id-1",
                "object": "text_completion",
                "created": 1700000000,
                "model": "qwen",
                "choices": [{
                    "text": "你好!",
                    "index": 0,
                    "logprobs": {
                        "tokens": ["你好", "!"],
                        "token_logprobs": [-0.5, -0.25],
                        "top_logprobs": [{}, { "!": -0.25, "?": -1.5 }],
                        "text_offset": [0, 2]
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                    "prompt_tokens_details": { "cached_tokens": 4 }
                }
            })
        );

        assert_eq!(
            completion_chunk(&h, "hi", None, None),
            json!({
                "id": "id-1",
                "object": "text_completion",
                "created": 1700000000,
                "model": "qwen",
                "choices": [{
                    "text": "hi",
                    "index": 0,
                    "logprobs": null,
                    "finish_reason": null
                }]
            })
        );

        let chat = chat_response(&h, "hi", "", FinishReason::Stop, None, &usage);
        assert_eq!(keys(&chat["choices"][0]), ["index", "message", "logprobs", "finish_reason"]);
        assert_eq!(
            chat,
            json!({
                "id": "id-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "hi" },
                    "logprobs": null,
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                    "prompt_tokens_details": { "cached_tokens": 4 }
                }
            })
        );

        assert_eq!(
            chat_response(&h, "", "thinking", FinishReason::Length, Some(&lps[1..]), &usage),
            json!({
                "id": "id-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "reasoning_content": "thinking"
                    },
                    "logprobs": {
                        "content": [{
                            "token": "!",
                            "logprob": -0.25,
                            "bytes": [33],
                            "top_logprobs": [
                                { "token": "!", "logprob": -0.25, "bytes": [33] },
                                { "token": "?", "logprob": -1.5, "bytes": [63] }
                            ]
                        }]
                    },
                    "finish_reason": "length"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                    "prompt_tokens_details": { "cached_tokens": 4 }
                }
            })
        );

        assert_eq!(
            chat_response(&h, "", "", FinishReason::Stop, None, &usage)["choices"][0]["message"],
            json!({ "role": "assistant", "content": "" })
        );

        assert_eq!(
            chat_chunk(&h, true, "", "hmm", None, None),
            json!({
                "id": "id-1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen",
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant", "reasoning_content": "hmm" },
                    "logprobs": null,
                    "finish_reason": null
                }]
            })
        );

        assert_eq!(
            chat_chunk(&h, false, "!", "", Some(FinishReason::Stop), Some(&lps[1..])),
            json!({
                "id": "id-1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen",
                "choices": [{
                    "index": 0,
                    "delta": { "content": "!" },
                    "logprobs": {
                        "content": [{
                            "token": "!",
                            "logprob": -0.25,
                            "bytes": [33],
                            "top_logprobs": [
                                { "token": "!", "logprob": -0.25, "bytes": [33] },
                                { "token": "?", "logprob": -1.5, "bytes": [63] }
                            ]
                        }]
                    },
                    "finish_reason": "stop"
                }]
            })
        );

        assert_eq!(chat_chunk(&h, false, "", "", Some(FinishReason::Stop), None)["choices"][0]["delta"], json!({}));

        assert_eq!(
            usage_chunk(&h, true, &usage),
            json!({
                "id": "id-1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen",
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                    "prompt_tokens_details": { "cached_tokens": 4 }
                }
            })
        );
        assert_eq!(usage_chunk(&h, false, &usage)["object"], "text_completion");

        assert_eq!(
            models_response("qwen", 1700000000),
            json!({
                "object": "list",
                "data": [{
                    "id": "qwen",
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "openinfer"
                }]
            })
        );
    }
}
