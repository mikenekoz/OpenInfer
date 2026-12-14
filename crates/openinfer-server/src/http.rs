//! The HTTP server: OpenAI-compatible routes over the engine thread (docs/design.md 7.9).

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use openinfer_core::api::trace::{self, Tracer, Track};
use openinfer_core::api::{trace_instant, trace_span};
use openinfer_core::engine::{Device, Engine, Sampling};
use serde_json::Value;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::backend::{EngineHandle, Event, Submission};
use crate::output::{ReasoningSplitter, RequestOutput};
use crate::protocol::{
    chat_chunk, chat_response, completion_chunk, completion_response, models_response, usage_chunk, validate_chat,
    validate_completion, ApiError, ChatRequest, CompletionRequest, FinishReason, GenParams, PromptInput,
    ResponseHeader, SamplingDefaults, Usage,
};
use crate::template::ChatTemplate;
use crate::tokenizer::TextTokenizer;

/// How to serve a model; the engine itself comes from the `build` closure given to [`serve`].
#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    /// The name clients use (`model` in requests and responses).
    pub model: String,
    /// The checkpoint directory: tokenizer, chat template, EOS ids.
    pub checkpoint: PathBuf,
    /// Used when a request does not say; a graph without a sampler decodes greedily whatever these
    /// are.
    pub defaults: SamplingDefaults,
    /// The engine's longest request (prompt and output).
    pub max_seq_len: u32,
    /// Requests admitted at once (tokenizing, waiting or running); more get 503.
    pub max_pending: usize,
    /// From receiving a request to its last token.
    pub timeout: Duration,
}

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("{0}")]
    Setup(String),
    #[error("{0}")]
    Io(#[from] std::io::Error),
}

struct App {
    cfg: ServeConfig,
    engine: EngineHandle,
    tokenizer: Arc<TextTokenizer>,
    template: ChatTemplate,
    /// The thinking tags, when the tokenizer has them.
    think: Option<(u32, u32)>,
    admission: Arc<Semaphore>,
    created: u64,
    next_id: AtomicU64,
    /// Feeds the seeds of requests that give none.
    seeds: AtomicU64,
}

impl App {
    /// A seed no other request of this process gets (SplitMix64 over a per-process start).
    fn fresh_seed(&self) -> u64 {
        let mut z = self.seeds.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// A model's HTTP routes and their engine thread.
pub struct Server {
    app: Arc<App>,
}

impl Server {
    /// Load the tokenizer and chat template, and build the engine on its own thread.
    pub fn new<D, F>(cfg: ServeConfig, build: F) -> Result<Self, ServeError>
    where
        D: Device + 'static,
        F: FnOnce() -> Result<Engine<D>, String> + Send + 'static,
    {
        let tokenizer =
            Arc::new(TextTokenizer::from_dir(&cfg.checkpoint).map_err(|e| ServeError::Setup(e.to_string()))?);
        let template = ChatTemplate::from_dir(&cfg.checkpoint, tokenizer.special_tokens())
            .map_err(|e| ServeError::Setup(e.to_string()))?;
        let think = tokenizer.token_id("<think>").zip(tokenizer.token_id("</think>"));
        let engine = EngineHandle::start(build).map_err(ServeError::Setup)?;
        let mut cfg = cfg;
        if !engine.capabilities().sampling {
            cfg.defaults.temperature = 0.0;
        }
        let app = Arc::new(App {
            seeds: AtomicU64::new(RandomState::new().hash_one(unix_time())),
            admission: Arc::new(Semaphore::new(cfg.max_pending)),
            created: unix_time(),
            next_id: AtomicU64::new(0),
            cfg,
            engine,
            tokenizer,
            template,
            think,
        });
        Ok(Self { app })
    }

    /// The routes for this server, ready to serve or mount elsewhere.
    pub fn router(&self) -> Router {
        Router::new()
            .route("/health", get(health))
            .route("/v1/models", get(models))
            .route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat))
            .layer(axum::extract::DefaultBodyLimit::max(32 << 20))
            .with_state(self.app.clone())
    }

    /// Listen on the configured host and port until SIGINT / SIGTERM.
    pub fn run(self) -> Result<(), ServeError> {
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
        runtime.block_on(async move {
            let cfg = &self.app.cfg;
            let addr = format!("{}:{}", cfg.host, cfg.port);
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            eprintln!("openinfer: serving {} on http://{addr}", cfg.model);
            axum::serve(listener, self.router()).with_graceful_shutdown(shutdown_signal()).await?;
            Ok(())
        })
    }
}

/// Build the server and serve until SIGINT / SIGTERM.
pub fn serve<D, F>(cfg: ServeConfig, build: F) -> Result<(), ServeError>
where
    D: Device + 'static,
    F: FnOnce() -> Result<Engine<D>, String> + Send + 'static,
{
    Server::new(cfg, build)?.run()
}

async fn shutdown_signal() {
    let ctrl_c = async { tokio::signal::ctrl_c().await.ok() };
    #[cfg(unix)]
    let term = async {
        let mut s = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
        s.recv().await
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<Option<()>>();
    tokio::select! { _ = ctrl_c => {}, _ = term => {} }
}

fn unix_time() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut r = (status, Json(self.body())).into_response();
        if self.status == 503 {
            r.headers_mut().insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
        }
        r
    }
}

async fn health(State(app): State<Arc<App>>) -> StatusCode {
    if app.engine.healthy() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(models_response(&app.cfg.model, app.created))
}

fn parse<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(|e| ApiError::invalid("body", format!("invalid request body: {e}")))
}

fn check_model(app: &App, model: Option<&str>) -> Result<(), ApiError> {
    match model {
        Some(m) if m != app.cfg.model => {
            Err(ApiError::not_found(format!("the model {m:?} does not exist; this server serves {:?}", app.cfg.model)))
        }
        _ => Ok(()),
    }
}

/// The request's number and its track on the timeline: `http.received` when the handler starts,
/// `http.done` when the response finishes or is dropped.
///
/// Both are instants, not an interval: the request track also holds the engine's `request`
/// interval, and a client that goes away ends the HTTP side before the engine notices the
/// cancellation. Two intervals on one async track must nest, and these two would not.
struct RequestTrace {
    tracer: Tracer,
    id: u64,
}

impl RequestTrace {
    fn begin(app: &App, chat: bool) -> Self {
        let id = app.next_id.fetch_add(1, Ordering::Relaxed);
        let tracer = app.engine.tracer().clone();
        trace_instant!(tracer, trace::SERVER, "http.received" on Track::Request(id), chat = chat);
        Self { tracer, id }
    }
}

impl Drop for RequestTrace {
    fn drop(&mut self) {
        trace_instant!(self.tracer, trace::SERVER, "http.done" on Track::Request(self.id));
    }
}

async fn completions(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let run = async {
        let trace = RequestTrace::begin(&app, false);
        let req: CompletionRequest = parse(&body)?;
        check_model(&app, req.model.as_deref())?;
        let (prompt, params) = validate_completion(req, &app.cfg.defaults)?;
        let permit = admit(&app)?;
        let prompt = match prompt {
            PromptInput::Ids(ids) => {
                if let Some(&bad) = ids.iter().find(|&&id| id as usize >= app.tokenizer.vocab_size()) {
                    return Err(ApiError::invalid("prompt", format!("token id {bad} is not in the vocabulary")));
                }
                ids
            }
            PromptInput::Text(text) => {
                let tok = app.tokenizer.clone();
                let tracer = app.engine.tracer().clone();
                blocking(move || {
                    let _s = trace_span!(tracer, trace::SERVER, "http.tokenize");
                    tok.encode(&text, true).map_err(|e| ApiError::invalid("prompt", e.to_string()))
                })
                .await?
            }
        };
        generate(app.clone(), trace, permit, prompt, Vec::new(), params, None, false).await
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

async fn chat(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let run = async {
        let trace = RequestTrace::begin(&app, true);
        let req: ChatRequest = parse(&body)?;
        check_model(&app, req.model.as_deref())?;
        let (input, params) = validate_chat(req, &app.cfg.defaults)?;
        let permit = admit(&app)?;
        let a = app.clone();
        let tracer = app.engine.tracer().clone();
        let (prompt, hints) = blocking(move || {
            let invalid = |e: String| ApiError::invalid("messages", e);
            let text = {
                let _s = trace_span!(tracer, trace::SERVER, "http.template");
                a.template
                    .render(&input.messages, input.tools.as_ref(), true, &input.template_kwargs)
                    .map_err(|e| invalid(e.to_string()))?
            };
            let _s = trace_span!(tracer, trace::SERVER, "http.tokenize");
            let prompt = a.tokenizer.encode(&text, false).map_err(|e| invalid(e.to_string()))?;
            // a branch point in tokens: the tokens of the shared text that the whole prompt's
            // tokenization also has (a token spanning the boundary belongs to neither side)
            let mut hints = Vec::new();
            for bytes in a.template.branch_points(&input.messages, input.tools.as_ref(), &input.template_kwargs, &text)
            {
                let shared = a.tokenizer.encode(&text[..bytes], false).map_err(|e| invalid(e.to_string()))?;
                hints.push(shared.iter().zip(&prompt).take_while(|(x, y)| x == y).count() as u32);
            }
            Ok((prompt, hints))
        })
        .await?;
        let splitter = app.think.map(|(open, close)| ReasoningSplitter::new(open, close, &prompt));
        generate(app.clone(), trace, permit, prompt, hints, params, splitter, true).await
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

fn admit(app: &App) -> Result<OwnedSemaphorePermit, ApiError> {
    if !app.engine.healthy() {
        return Err(ApiError::unavailable("the engine failed; the server must be restarted"));
    }
    app.admission.clone().try_acquire_owned().map_err(|_| ApiError::unavailable("too many requests in flight"))
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, ApiError> + Send + 'static) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(f).await.map_err(|e| ApiError::internal(e.to_string()))?
}

/// Cancels the request in the engine when dropped before it finished (the client went away, or
/// the response future was dropped); also returns the admission permit.
struct Guard {
    cancel: Arc<AtomicBool>,
    _permit: OwnedSemaphorePermit,
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
async fn generate(
    app: Arc<App>,
    trace: RequestTrace,
    permit: OwnedSemaphorePermit,
    prompt: Vec<u32>,
    checkpoint_hints: Vec<u32>,
    params: GenParams,
    splitter: Option<ReasoningSplitter>,
    chat: bool,
) -> Result<Response, ApiError> {
    let deadline = Instant::now() + app.cfg.timeout;
    let param = if chat { "messages" } else { "prompt" };
    let max_seq = app.cfg.max_seq_len as usize;
    if prompt.is_empty() {
        return Err(ApiError::invalid(param, "the prompt is empty"));
    }
    if prompt.len() >= max_seq {
        return Err(ApiError::invalid(
            param,
            format!("the prompt has {} tokens; the limit is {max_seq}", prompt.len()),
        ));
    }
    let room = (max_seq - prompt.len()) as u32;
    let max_new = params.max_tokens.unwrap_or(room);
    if max_new == 0 || max_new > room {
        return Err(ApiError::invalid(
            "max_tokens",
            format!("max_tokens must be 1..={room} for this prompt of {} tokens", prompt.len()),
        ));
    }
    let caps = app.engine.capabilities();
    if params.temperature > 0.0 && !caps.sampling {
        return Err(ApiError::invalid("temperature", "this model's graph only decodes greedily: use temperature 0"));
    }
    if let Some(k) = params.logprobs {
        if caps.max_top_logprobs.is_none_or(|n| k > n) {
            let what = caps.max_top_logprobs.map_or("no logprobs".to_string(), |n| format!("at most {n} top logprobs"));
            return Err(ApiError::invalid(
                if chat { "top_logprobs" } else { "logprobs" },
                format!("this model's graph gives {what}"),
            ));
        }
    }
    let sampling = Sampling {
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k as u32,
        min_p: params.min_p,
        // the bits of a client's seed, else a fresh one: preemption keeps the request's seed
        seed: params.seed.map_or_else(|| app.fresh_seed(), |s| s as u64),
        top_logprobs: params.logprobs,
    };
    let mut stop_tokens = params.stop_token_ids.clone();
    if !params.ignore_eos {
        stop_tokens.extend_from_slice(app.tokenizer.eos_ids());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let (events, rx) = unbounded_channel();
    let prompt_tokens = prompt.len() as u32;
    // before handing it over: the engine thread may record the request before submit returns
    trace_instant!(
        trace.tracer,
        trace::SERVER,
        "http.submitted" on Track::Request(trace.id),
        prompt_tokens = prompt_tokens
    );
    let submitted = app.engine.submit(Submission {
        prompt,
        max_new_tokens: max_new,
        stop_tokens,
        sampling,
        checkpoint_hints,
        output: RequestOutput::new(app.tokenizer.clone(), params.stop.clone(), splitter),
        deadline,
        cancel: cancel.clone(),
        events,
        trace_id: trace.id,
    });
    if !submitted {
        return Err(ApiError::unavailable("the engine is not running"));
    }
    let guard = Guard { cancel, _permit: permit };
    let header = ResponseHeader {
        id: format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, trace.id),
        created: unix_time(),
        model: app.cfg.model.clone(),
    };
    let reply = Reply {
        header,
        chat,
        prompt_tokens,
        include_usage: params.include_usage,
        logprobs: params.logprobs.is_some(),
        trace,
    };
    if params.stream {
        Ok(Sse::new(reply.stream(rx, guard)).keep_alive(KeepAlive::default()).into_response())
    } else {
        reply.collect(rx, guard).await.map(|v| Json(v).into_response())
    }
}

struct Reply {
    header: ResponseHeader,
    chat: bool,
    prompt_tokens: u32,
    include_usage: bool,
    /// The request asked for logprobs.
    logprobs: bool,
    trace: RequestTrace,
}

impl Reply {
    fn usage(&self, completion_tokens: u32, cached_tokens: u32) -> Usage {
        Usage { prompt_tokens: self.prompt_tokens, completion_tokens, cached_tokens }
    }

    async fn collect(self, mut rx: UnboundedReceiver<Event>, _guard: Guard) -> Result<Value, ApiError> {
        let (mut content, mut reasoning, mut lps) = (String::new(), String::new(), Vec::new());
        while let Some(ev) = rx.recv().await {
            match ev {
                Event::Delta(d) => {
                    content.push_str(&d.text.content);
                    reasoning.push_str(&d.text.reasoning);
                    lps.extend(d.logprobs);
                }
                Event::Done { stopped, completion_tokens, cached_tokens } => {
                    let finish = if stopped { FinishReason::Stop } else { FinishReason::Length };
                    let usage = self.usage(completion_tokens, cached_tokens);
                    let lps = self.logprobs.then_some(lps.as_slice());
                    return Ok(if self.chat {
                        chat_response(&self.header, &content, &reasoning, finish, lps, &usage)
                    } else {
                        completion_response(&self.header, &content, finish, lps, &usage)
                    });
                }
                Event::Error(e) => return Err(ApiError::internal(e)),
            }
        }
        Err(ApiError::internal("the engine dropped the request"))
    }

    /// SSE events: content chunks, the finish chunk, the usage chunk if asked, `[DONE]`. An error
    /// after the stream started is sent as an `{"error": ...}` event, then the stream ends.
    fn stream(
        self,
        rx: UnboundedReceiver<Event>,
        guard: Guard,
    ) -> impl Stream<Item = Result<SseEvent, std::convert::Infallible>> {
        let json = |v: Value| SseEvent::default().data(v.to_string());
        // (receiver, guard, first chunk not sent yet, first content not sent yet, events queued to send)
        let state = (rx, Some(guard), true, true, std::collections::VecDeque::<SseEvent>::new());
        stream::unfold(
            (self, state),
            move |(reply, (mut rx, mut guard, mut first, mut first_content, mut queue))| async move {
                loop {
                    if let Some(ev) = queue.pop_front() {
                        return Some((Ok(ev), (reply, (rx, guard, first, first_content, queue))));
                    }
                    guard.as_ref()?; // finished
                    match rx.recv().await {
                        Some(Event::Delta(d)) => {
                            let t = &d.text;
                            let lps = (reply.logprobs && !d.logprobs.is_empty()).then_some(d.logprobs.as_slice());
                            if t.content.is_empty() && t.reasoning.is_empty() && lps.is_none() && !(reply.chat && first)
                            {
                                continue;
                            }
                            if first_content && !t.content.is_empty() {
                                trace_instant!(
                                    reply.trace.tracer,
                                    trace::SERVER,
                                    "http.first_content" on Track::Request(reply.trace.id)
                                );
                                first_content = false;
                            }
                            queue.push_back(json(if reply.chat {
                                chat_chunk(&reply.header, first, &t.content, &t.reasoning, None, lps)
                            } else {
                                completion_chunk(&reply.header, &t.content, None, lps)
                            }));
                            first = false;
                        }
                        Some(Event::Done { stopped, completion_tokens, cached_tokens }) => {
                            let finish = Some(if stopped { FinishReason::Stop } else { FinishReason::Length });
                            queue.push_back(json(if reply.chat {
                                chat_chunk(&reply.header, first, "", "", finish, None)
                            } else {
                                completion_chunk(&reply.header, "", finish, None)
                            }));
                            if reply.include_usage {
                                let usage = reply.usage(completion_tokens, cached_tokens);
                                queue.push_back(json(usage_chunk(&reply.header, reply.chat, &usage)));
                            }
                            queue.push_back(SseEvent::default().data("[DONE]"));
                            guard = None;
                        }
                        Some(Event::Error(e)) => {
                            queue.push_back(json(ApiError::internal(e).body()));
                            guard = None;
                        }
                        None => {
                            queue.push_back(json(ApiError::internal("the engine dropped the request").body()));
                            guard = None;
                        }
                    }
                }
            },
        )
    }
}
