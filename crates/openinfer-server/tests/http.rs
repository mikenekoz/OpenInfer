//! Exercise the HTTP routes with the Qwen tokenizer and a scripted CPU device.

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{header, request, Request, StatusCode};
use axum::response::Response;
use axum::Router;
use crossbeam_channel::Receiver;
use http_body_util::BodyExt;
use openinfer_core::api::{cache::CacheSpec, graph::Bindings, prefix::NamespaceKey, trace::Tracer};
use openinfer_core::cache::{index::NoneIndex, manager::KvManager, resume::StateRestore, CachePools};
use openinfer_core::device::DeviceArena;
use openinfer_core::engine::lower::{HostInput, Lowered, CU_SEQLENS_Q, TOKEN_IDS};
use openinfer_core::engine::sched::{Limits, SplitScheduler};
use openinfer_core::engine::{CheckpointPolicy, Device, Engine, EngineConfig, EngineError, StepResult};
use openinfer_core::trace::{CaptureSpec, GpuDetail, Window};
use openinfer_server::http::{ServeConfig, Server};
use openinfer_server::protocol::SamplingDefaults;
use serde_json::{json, Value};
use tower::ServiceExt;

const REPLY: &str = "Hello, world! 你好 🙂";
const MODEL: &str = "test-qwen";
const CHAT: &str = "/v1/chat/completions";
const COMPLETIONS: &str = "/v1/completions";
const BLOCK: u32 = 4;
const MAX_SEQ_LEN: u32 = 64;

struct FakeDevice {
    reply: Vec<i32>,
    eos: i32,
    chunkable: bool,
    /// The disconnect test releases one device step at a time.
    steps: Option<Receiver<()>>,
}

impl Device for FakeDevice {
    fn entry_policy(&self, _: usize) -> openinfer_core::engine::plan::EntryPolicy {
        openinfer_core::engine::plan::EntryPolicy { chunkable: self.chunkable, ..Default::default() }
    }

    fn has_input(&self, _name: &str) -> bool {
        true
    }

    fn block_table_width(&self, _group: &str) -> Option<u32> {
        Some(MAX_SEQ_LEN / BLOCK)
    }

    fn entry_bucket(&self, _entry: usize, _tokens: u32, _rows: u32) -> Option<Bindings> {
        None
    }

    fn run(&mut self, step: &Lowered) -> Result<StepResult, EngineError> {
        if let Some(steps) = &self.steps {
            steps.recv_timeout(Duration::from_secs(5)).map_err(|e| EngineError::Device(e.to_string()))?;
        }
        let input = |name| match &step.inputs.iter().find(|(n, _)| n == name).unwrap().1 {
            HostInput::I32(v) => v,
            _ => panic!("expected i32 {name}"),
        };
        let ids = input(TOKEN_IDS);
        let next_ids = input(CU_SEQLENS_Q)[1..]
            .iter()
            .map(|&end| {
                let last = ids[end as usize - 1];
                let next = self.reply.iter().position(|&id| id == last).map_or(0, |i| i + 1);
                self.reply.get(next).copied().unwrap_or(self.eos)
            })
            .collect();
        Ok(StepResult { next_ids, ..Default::default() })
    }
}

fn server(max_pending: usize, steps: Option<Receiver<()>>, capture: Option<CaptureSpec>) -> Option<(Router, usize)> {
    server_with_limit(max_pending, steps, capture, true, MAX_SEQ_LEN)
}

fn server_with_limit(
    max_pending: usize,
    steps: Option<Receiver<()>>,
    capture: Option<CaptureSpec>,
    chunkable: bool,
    max_tokens: u32,
) -> Option<(Router, usize)> {
    let checkpoint = std::env::var_os("OPENINFER_QWEN3_5_4B")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::home_dir().unwrap().join("models/Qwen3.5-4B"));
    let path = checkpoint.join("tokenizer.json");
    if !path.try_exists().unwrap() {
        eprintln!("skipped: no {}", path.display());
        return None;
    }
    let tokenizer = tokenizers::Tokenizer::from_file(path).unwrap();
    let reply: Vec<i32> = tokenizer.encode(REPLY, false).unwrap().get_ids().iter().map(|&t| t as i32).collect();
    let n = reply.len();
    assert_eq!(reply.iter().collect::<HashSet<_>>().len(), n, "the scripted tokens must be distinct");
    let device = FakeDevice { reply, eos: tokenizer.token_to_id("<|im_end|>").unwrap() as i32, steps, chunkable };
    let vocab_size = tokenizer.get_vocab_size(true) as u32;
    drop(tokenizer);
    let cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        model: MODEL.into(),
        checkpoint,
        defaults: SamplingDefaults { temperature: 0.0, ..Default::default() },
        max_seq_len: MAX_SEQ_LEN,
        max_pending,
        timeout: Duration::from_secs(30),
        body_memory: 1 << 30,
    };
    let server = Server::new(cfg, move || {
        let spec = json!({"version": 1, "base_block_size": BLOCK, "groups": [{
            "name": "kv", "kind": "paged", "block_size": BLOCK,
            "entries": [{"name": "l", "parts": [{"name": "k", "shape": [BLOCK], "dtype": "i32"}]}]
        }]});
        let spec = CacheSpec::from_json(&spec.to_string()).unwrap();
        let arena = DeviceArena::with_capacity(0, 1 << 16).unwrap();
        let pools = CachePools::carve(&arena, spec, &[u64::from(MAX_SEQ_LEN / BLOCK + 1)]).unwrap();
        let restore = StateRestore::FromCheckpoint { every: BLOCK };
        let kv = KvManager::new(&pools, restore, Box::new(NoneIndex), CheckpointPolicy::default()).unwrap();
        let cfg = EngineConfig {
            limits: Limits { max_tokens, max_rows: 1 },
            vocab_size,
            max_seq_len: MAX_SEQ_LEN,
            namespace: NamespaceKey([0; 32]),
        };
        let sched = SplitScheduler::new(4);
        let mut engine = Engine::new(cfg, kv, sched, device, Tracer::new()).map_err(|e| e.to_string())?;
        if let Some(spec) = capture {
            engine.arm(&spec).map_err(|e| e.to_string())?;
        }
        Ok(engine)
    })
    .unwrap();
    Some((server.router(), n))
}

async fn send(app: &Router, req: request::Builder, body: impl Into<Body>) -> Response {
    app.clone().oneshot(req.body(body.into()).unwrap()).await.unwrap()
}

async fn post(app: &Router, path: &str, body: Value) -> Response {
    send(app, Request::post(path).header(header::CONTENT_TYPE, "application/json"), body.to_string()).await
}

async fn json_body(response: Response, status: StatusCode) -> Value {
    let got = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(got, status, "{}", String::from_utf8_lossy(&bytes));
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn chat_and_streaming_usage() {
    let Some((app, n)) = server(1, None, None) else { return };
    let fixture: Value = serde_json::from_str(include_str!("fixtures/qwen3_5_chat.json")).unwrap();
    let chat = fixture["chats"].as_array().unwrap().iter().find(|c| c["name"] == "thinking_off").unwrap();
    let mut body = json!({"model": MODEL, "messages": chat["messages"], "chat_template_kwargs": chat["kwargs"]});
    let response = json_body(post(&app, CHAT, body.clone()).await, StatusCode::OK).await;
    let choice = &response["choices"][0];
    assert_eq!(choice["message"]["content"], REPLY);
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(response["usage"]["prompt_tokens"], chat["ids"].as_array().unwrap().len());
    assert_eq!(response["usage"]["completion_tokens"], n + 1);

    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let stream = post(&app, CHAT, body).await;
    assert_eq!(stream.status(), StatusCode::OK);
    assert_eq!(stream.headers()[header::CONTENT_TYPE], "text/event-stream");
    let bytes = stream.into_body().collect().await.unwrap().to_bytes();
    let mut events: Vec<_> = std::str::from_utf8(&bytes)
        .unwrap()
        .trim_end()
        .split("\n\n")
        .filter(|e| !e.starts_with(':'))
        .map(|e| e.strip_prefix("data: ").unwrap())
        .collect();
    assert_eq!(events.pop(), Some("[DONE]"));
    let chunks: Vec<Value> = events.into_iter().map(|e| serde_json::from_str(e).unwrap()).collect();
    let [deltas @ .., finish, usage] = &chunks[..] else { panic!("missing finish or usage: {chunks:?}") };
    assert_eq!(deltas[0]["choices"][0]["delta"]["role"], "assistant");
    let mut text = String::new();
    for chunk in deltas {
        let choice = &chunk["choices"][0];
        assert_eq!(choice.get("finish_reason"), Some(&Value::Null));
        text.push_str(choice["delta"]["content"].as_str().unwrap_or_default());
    }
    assert_eq!(text, REPLY);
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"], response["usage"]);

    let thinking = json_body(post(&app, CHAT, json!({"messages": chat["messages"]})).await, StatusCode::OK).await;
    let message = &thinking["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], REPLY);
    assert_eq!(message.get("content"), Some(&Value::Null));
}

#[tokio::test]
async fn completion_stop_string_and_length() {
    let Some((app, _)) = server(1, None, None) else { return };
    for (body, text, finish, tokens) in [
        (json!({"prompt": "Hi", "stop": ", wor"}), "Hello", "stop", 3),
        (json!({"prompt": "Hi", "max_tokens": 2}), "Hello,", "length", 2),
    ] {
        let r = json_body(post(&app, COMPLETIONS, body).await, StatusCode::OK).await;
        assert_eq!(r["choices"][0]["text"], text);
        assert_eq!(r["choices"][0]["finish_reason"], finish);
        assert_eq!(r["usage"]["completion_tokens"], tokens);
    }
}

#[tokio::test]
async fn discovery_and_request_errors() {
    let Some((app, _)) = server(1, None, None) else { return };
    assert_eq!(send(&app, Request::get("/health"), Body::empty()).await.status(), StatusCode::OK);
    let models = json_body(send(&app, Request::get("/v1/models"), Body::empty()).await, StatusCode::OK).await;
    assert_eq!(models["data"][0]["id"], MODEL);
    let unknown = post(&app, COMPLETIONS, json!({"model": "missing", "prompt": "Hi"})).await;
    assert_eq!(json_body(unknown, StatusCode::NOT_FOUND).await["error"]["code"], "model_not_found");
    for (body, param) in [
        (json!({"prompt": "Hi", "n": 2}), "n"),
        (json!({"prompt": "Hi", "temperature": 0.7}), "temperature"),
        (json!({"prompt": vec![1; MAX_SEQ_LEN as usize + 1]}), "prompt"),
    ] {
        let r = json_body(post(&app, COMPLETIONS, body).await, StatusCode::BAD_REQUEST).await;
        assert_eq!(r["error"]["param"], param);
    }
    let malformed = send(&app, Request::post(COMPLETIONS).header(header::CONTENT_TYPE, "application/json"), "{").await;
    assert_eq!(json_body(malformed, StatusCode::BAD_REQUEST).await["error"]["param"], "body");
}

#[tokio::test]
async fn whole_prompt_limit_is_checked_before_streaming() {
    let Some((app, _)) = server_with_limit(1, None, None, false, 4) else { return };
    for stream in [false, true] {
        let response = post(&app, COMPLETIONS, json!({"prompt": [1,2,3,4,5], "stream":stream})).await;
        let error = json_body(response, StatusCode::BAD_REQUEST).await;
        assert_eq!(error["error"]["param"], "prompt");
        assert!(error["error"]["message"].as_str().unwrap().contains("max_tokens"));
    }
    let within = post(&app, COMPLETIONS, json!({"prompt": [1,2,3,4], "max_tokens":2})).await;
    json_body(within, StatusCode::OK).await;
    let Some((scan, _)) = server_with_limit(1, None, None, true, 4) else { return };
    let longer = post(&scan, COMPLETIONS, json!({"prompt": [1,2,3,4,5], "max_tokens":1})).await;
    json_body(longer, StatusCode::OK).await;
}

#[tokio::test]
async fn zero_pending_returns_retry_after() {
    let Some((app, _)) = server(0, None, None) else { return };
    let r = post(&app, COMPLETIONS, json!({"prompt": "Hi"})).await;
    assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(r.headers()[header::RETRY_AFTER], "1");
}

fn capture_spec() -> CaptureSpec {
    let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let path = std::env::temp_dir().join(format!("openinfer-trace-{}-{unique}.json", std::process::id()));
    CaptureSpec {
        path,
        window: Window::Steps { skip: 0, count: 1000 },
        gpu: GpuDetail::None,
        categories: None,
        max_bytes: 1 << 20,
    }
}

/// The events of a closed capture's file (which is removed).
fn captured(path: &std::path::Path) -> Vec<Value> {
    let raw = std::fs::read_to_string(path).unwrap();
    std::fs::remove_file(path).unwrap();
    let mut trace: Value = serde_json::from_str(&raw).unwrap();
    std::mem::take(trace["traceEvents"].as_array_mut().unwrap())
}

#[tokio::test]
async fn dropping_the_stream_cancels_generation() {
    let (advance, steps) = crossbeam_channel::unbounded();
    let spec = capture_spec();
    let Some((app, n)) = server(1, Some(steps), Some(spec.clone())) else { return };
    advance.send(()).unwrap();
    let stream = post(&app, COMPLETIONS, json!({"prompt": "Hi", "stream": true})).await;
    assert_eq!(stream.status(), StatusCode::OK);
    let mut body = stream.into_body();
    let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
    let event = std::str::from_utf8(&frame).unwrap().trim_end().strip_prefix("data: ").unwrap();
    assert_eq!(serde_json::from_str::<Value>(event).unwrap()["choices"][0]["text"], "Hello");
    let followup = json!({"prompt": "Hi"});
    assert_eq!(post(&app, COMPLETIONS, followup.clone()).await.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(body);

    // Allow one already-in-flight step, then exactly enough steps for the next reply and EOS.
    // With one row per step, continuing the abandoned request would exhaust this budget.
    for _ in 0..n + 2 {
        advance.send(()).unwrap();
    }
    drop(advance);
    let r = json_body(post(&app, COMPLETIONS, followup).await, StatusCode::OK).await;
    assert_eq!(r["choices"][0]["text"], REPLY);
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    drop(app);

    // the client left before the engine cancelled: on the abandoned request's track the HTTP side
    // ends first, and the only interval is still the engine's, opened and closed once
    let events = captured(&spec.path);
    let track: Vec<(&str, &str)> = events
        .iter()
        .filter(|e| e["id2"]["local"] == "0x0" && e["name"] != "request #0")
        .map(|e| (e["ph"].as_str().unwrap(), e["name"].as_str().unwrap()))
        .collect();
    let at = |item: (&str, &str)| track.iter().position(|&t| t == item).unwrap();
    assert!(at(("n", "http.done")) < at(("e", "request")), "{track:?}");
    let intervals: Vec<_> = track.iter().filter(|(ph, _)| *ph == "b" || *ph == "e").collect();
    assert_eq!(intervals, [&("b", "request"), &("e", "request")]);
    let end = events.iter().find(|e| e["id2"]["local"] == "0x0" && e["ph"] == "e").unwrap();
    assert_eq!(end["args"]["finish"], "cancelled");
}

#[tokio::test]
async fn a_request_on_the_timeline() {
    let spec = capture_spec();
    let path = spec.path.clone();
    let Some((app, _)) = server(1, None, Some(spec)) else { return };
    let fixture: Value = serde_json::from_str(include_str!("fixtures/qwen3_5_chat.json")).unwrap();
    let chat = fixture["chats"].as_array().unwrap().iter().find(|c| c["name"] == "thinking_off").unwrap();
    let user_text = "secret-user-prompt-never-traced";
    let body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": user_text}],
        "chat_template_kwargs": chat["kwargs"],
        "stream": true,
    });
    let stream = post(&app, CHAT, body).await;
    assert_eq!(stream.status(), StatusCode::OK);
    let bytes = stream.into_body().collect().await.unwrap().to_bytes();
    assert!(std::str::from_utf8(&bytes).unwrap().contains("[DONE]"));
    drop(app);

    let raw = std::fs::read_to_string(&path).unwrap();
    let summary = openinfer_core::trace::summary::summarize(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(!raw.contains(user_text), "user message text leaked into trace");

    // the summary reads every event the server and the engine write
    assert_eq!(summary.quality.unknown_events, 0);
    assert_eq!(summary.quality.orphan_spans, 0);
    let server = summary.server.as_ref().expect("server section");
    assert_eq!((server.received, server.complete, server.chat), (1, 1, 1));
    assert_eq!((server.ttft_ns.count, server.latency_ns.count, server.prep_ns.count), (1, 1, 1));
    assert_eq!((server.template_ns.count, server.tokenize_ns.count), (1, 1));
    assert_eq!(summary.requests.as_ref().expect("requests section").complete, 1);

    let trace: Value = serde_json::from_str(&raw).unwrap();
    let events = trace["traceEvents"].as_array().unwrap();

    let req: Vec<&Value> = events.iter().filter(|e| e["id2"]["local"] == "0x0").collect();
    // the track is named after the request, by a marker at its earliest event (its receipt)
    let marker = req.iter().find(|e| e["name"] == "request #0").expect("missing the track's marker");
    assert_eq!(marker["ts"], req.iter().find(|e| e["name"] == "http.received").unwrap()["ts"]);
    let ts_of = |name: &str, ph: &str| -> f64 {
        let matches: Vec<_> = req.iter().filter(|e| e["name"] == name && e["ph"] == ph).collect();
        assert_eq!(matches.len(), 1, "expected one ({name}, {ph}) on 0x0, got {matches:?}");
        matches[0]["ts"].as_f64().unwrap()
    };
    let received = ts_of("http.received", "n");
    let submitted = ts_of("http.submitted", "n");
    let req_b = ts_of("request", "b");
    let first_tok = ts_of("request.first_token", "n");
    let first_content = ts_of("http.first_content", "n");
    let req_e = ts_of("request", "e");
    let done = ts_of("http.done", "n");
    assert!(received <= submitted, "http.received ({received}) > http.submitted ({submitted})");
    assert!(submitted <= req_b, "http.submitted ({submitted}) > request b ({req_b})");
    assert!(req_b <= first_tok, "request b ({req_b}) > request.first_token ({first_tok})");
    assert!(first_tok <= first_content, "request.first_token ({first_tok}) > http.first_content ({first_content})");
    assert!(first_content <= done, "http.first_content ({first_content}) > http.done ({done})");
    assert!(req_b <= req_e, "request b ({req_b}) > request e ({req_e})");
    // the engine's lifetime is the only interval on a request track
    assert!(req.iter().filter(|e| e["ph"] == "b" || e["ph"] == "e").all(|e| e["name"] == "request"));

    assert!(events.iter().any(|e| e["ph"] == "X" && e["name"] == "http.template"));
    assert!(events.iter().any(|e| e["ph"] == "X" && e["name"] == "http.tokenize"));
    // the engine thread is first in the engine's process, the server's threads in their own
    let thread = |name: &str| {
        events.iter().find(|e| e["ph"] == "M" && e["name"] == "thread_name" && e["args"]["name"] == name).cloned()
    };
    let engine = thread("engine").expect("missing the engine thread's name");
    assert_eq!((&engine["pid"], &engine["tid"]), (&json!(1), &json!(1)));
    let template = events.iter().find(|e| e["name"] == "http.template").unwrap();
    assert_eq!(template["pid"], 2);
    let status = events.iter().find(|e| e["name"] == "trace.status").expect("missing trace.status event");
    assert_eq!(status["args"]["dropped"], json!(0));
    assert_eq!(status["args"]["truncated"], json!(0));
}
