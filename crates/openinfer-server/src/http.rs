//! The HTTP server: OpenAI-compatible routes over the engine thread.

use std::collections::hash_map::RandomState;
use std::future::Future;
use std::hash::BuildHasher;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::Next;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use futures_util::stream::{self, Stream, StreamExt};
use openinfer_core::api::trace::{self, Tracer, Track};
use openinfer_core::api::{trace_instant, trace_span};
use openinfer_core::engine::{Device, Engine, Sampling};
use serde_json::Value;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};
use tokio::sync::oneshot;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::backend::{Backend, Cancel, EngineHandle, Event, GivenInput, OutputSpec, Submission};
use crate::protocol::{
    chat_chunk, chat_response, completion_chunk, completion_response, models_response, usage_chunk, validate_chat,
    validate_completion, ApiError, ChatRequest, CompletionRequest, FinishReason, GenParams, Media, PromptInput,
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
    /// The engine's longest request (prompt and output); a program's engines have their own.
    pub max_seq_len: u32,
    /// Requests admitted at once (tokenizing, waiting or running); more get 503.
    pub max_pending: usize,
    /// From receiving a request to its last token.
    pub timeout: Duration,
    /// Bytes of request bodies a program takes in at once, until each is on its way to an engine;
    /// more get 503.
    pub body_memory: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("{0}")]
    Setup(String),
    #[error("{0}")]
    Io(#[from] std::io::Error),
}

/// What a program's `run` makes of a request.
pub trait Program: Send + Sync + 'static {
    /// Start `run` on a request; the answer goes to `reply`. It may take its time: this is not
    /// called on an async thread. What it returns stops the run when dropped before the answer.
    fn start(&self, request: ProgramRequest, reply: ProgramReply) -> Box<dyn Send>;
}

pub struct ProgramRequest {
    /// The prompt as the chat template wrote it, tokenized: one placeholder per medium.
    pub tokens: Vec<u32>,
    /// What the messages carry besides text, in their order.
    pub media: Vec<Media>,
}

/// What `run` answered: what to generate, by which engine.
pub struct Generation {
    pub operations: Option<Vec<openinfer_core::engine::plan::Operation>>,
    pub part: usize,
    pub prompt: Vec<u32>,
    pub inputs: Vec<(String, GivenInput)>,
    /// Dropped once the request is submitted: what kept its values alive until then. Its drop must
    /// let go of them at once.
    pub keep: Box<dyn Send>,
}

pub enum ProgramError {
    /// The request is wrong.
    Request(String),
    /// The program failed.
    Failed(String),
}

pub struct ProgramReply(oneshot::Sender<Result<Generation, ProgramError>>);

impl ProgramReply {
    pub fn send(self, answer: Result<Generation, ProgramError>) {
        // nobody waits for it once the client went away
        self.0.send(answer).ok();
    }
}

struct App {
    cfg: ServeConfig,
    engine: Box<dyn Backend>,
    /// `None`: requests go to the engine as they are.
    program: Option<Box<dyn Program>>,
    tokenizer: Arc<TextTokenizer>,
    template: ChatTemplate,
    /// The thinking tags, when the tokenizer has them.
    think: Option<(u32, u32)>,
    admission: Arc<Semaphore>,
    /// KiB of request bodies that may still be taken in.
    bodies: Arc<Semaphore>,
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
        let (tokenizer, template) = Self::text(&cfg)?;
        let engine = EngineHandle::start(tokenizer.clone(), cfg.max_seq_len, build).map_err(ServeError::Setup)?;
        Ok(Self::assemble(cfg, tokenizer, template, Box::new(engine), None))
    }

    /// The front of a program: `program` decides what each request becomes, `backend` runs it.
    pub fn program(cfg: ServeConfig, backend: Box<dyn Backend>, program: Box<dyn Program>) -> Result<Self, ServeError> {
        let (tokenizer, template) = Self::text(&cfg)?;
        Ok(Self::assemble(cfg, tokenizer, template, backend, Some(program)))
    }

    /// The checkpoint's tokenizer and chat template.
    fn text(cfg: &ServeConfig) -> Result<(Arc<TextTokenizer>, ChatTemplate), ServeError> {
        let setup = |e: String| ServeError::Setup(e);
        let tokenizer = TextTokenizer::from_dir(&cfg.checkpoint).map_err(|e| setup(e.to_string()))?;
        let template =
            ChatTemplate::from_dir(&cfg.checkpoint, tokenizer.special_tokens()).map_err(|e| setup(e.to_string()))?;
        Ok((Arc::new(tokenizer), template))
    }

    fn assemble(
        mut cfg: ServeConfig,
        tokenizer: Arc<TextTokenizer>,
        template: ChatTemplate,
        engine: Box<dyn Backend>,
        program: Option<Box<dyn Program>>,
    ) -> Self {
        let think = tokenizer.token_id("<think>").zip(tokenizer.token_id("</think>"));
        if !engine.samples() {
            cfg.defaults.temperature = 0.0;
        }
        let app = Arc::new(App {
            seeds: AtomicU64::new(RandomState::new().hash_one(unix_time())),
            admission: Arc::new(Semaphore::new(cfg.max_pending)),
            bodies: Arc::new(Semaphore::new((cfg.body_memory >> 10).min(Semaphore::MAX_PERMITS as u64) as usize)),
            created: unix_time(),
            next_id: AtomicU64::new(0),
            cfg,
            engine,
            program,
            tokenizer,
            template,
            think,
        });
        Self { app }
    }

    /// The routes for this server, ready to serve or mount elsewhere.
    pub fn router(&self) -> Router {
        // media come inside the JSON, in base64
        let body = if self.app.program.is_some() { MEDIA_BODY } else { 32 << 20 };
        Router::new()
            .route("/health", get(health))
            .route("/v1/models", get(models))
            .route("/v1/completions", post(completions))
            .route("/v1/chat/completions", post(chat))
            .layer(axum::extract::DefaultBodyLimit::max(body))
            .layer(axum::middleware::from_fn_with_state(self.app.clone(), take_body))
            .with_state(self.app.clone())
    }

    /// Listen on the configured host and port until SIGINT / SIGTERM.
    pub fn run(self) -> Result<(), ServeError> {
        self.run_until(|| {}, std::future::pending())
    }

    /// Like [`Self::run`], also ending when `stop` does. An error of the backend as a whole ends it
    /// too, and is returned. `listening` is called once SIGINT and SIGTERM are taken care of here:
    /// ones that came earlier are the caller's.
    pub fn run_until(
        self,
        listening: impl FnOnce(),
        stop: impl Future<Output = ()> + Send + 'static,
    ) -> Result<(), ServeError> {
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
        runtime.block_on(async move {
            let signals = shutdown_signals()?;
            listening();
            let cfg = &self.app.cfg;
            let addr = format!("{}:{}", cfg.host, cfg.port);
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            eprintln!("openinfer: serving {} on http://{addr}", cfg.model);
            let (why_tx, why) = oneshot::channel();
            let failed = self.app.engine.failed();
            let end = async move {
                tokio::select! {
                    _ = signals => {}
                    _ = stop => {}
                    message = failed => { why_tx.send(message).ok(); }
                }
            };
            axum::serve(listener, self.router()).with_graceful_shutdown(end).await?;
            why.await.map_or(Ok(()), |message| Err(ServeError::Setup(message)))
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

/// Take over SIGINT and SIGTERM now; the future resolves with the first one from now on.
#[cfg(unix)]
fn shutdown_signals() -> std::io::Result<impl Future<Output = ()> + Send> {
    use tokio::signal::unix::{signal, SignalKind};
    let (mut int, mut term) = (signal(SignalKind::interrupt())?, signal(SignalKind::terminate())?);
    Ok(async move {
        tokio::select! { _ = int.recv() => {}, _ = term.recv() => {} }
    })
}

#[cfg(not(unix))]
fn shutdown_signals() -> std::io::Result<impl Future<Output = ()> + Send> {
    Ok(async {
        tokio::signal::ctrl_c().await.ok();
    })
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

/// The largest request body with media.
const MEDIA_BODY: usize = 128 << 20;

/// Room for a request's body, given back when its media are no longer needed.
#[derive(Clone)]
struct BodyRoom(#[allow(dead_code)] Option<Arc<OwnedSemaphorePermit>>);

/// Bodies with media are large, and are kept, decoded and copied until the program is done with
/// them: make sure of room before reading one.
async fn take_body(State(app): State<Arc<App>>, mut request: Request, next: Next) -> Response {
    /// Text requests do not count.
    const SMALL: u64 = 256 << 10;
    let mut room = BodyRoom(None);
    if app.program.is_some() && request.method() == Method::POST {
        let length = request.headers().get(header::CONTENT_LENGTH);
        let Some(length) = length.and_then(|l| l.to_str().ok()?.parse::<u64>().ok()) else {
            return ApiError { status: 411, ..ApiError::invalid("body", "a Content-Length is required") }
                .into_response();
        };
        if length > SMALL {
            let kib = u32::try_from(length.div_ceil(1024)).unwrap_or(u32::MAX);
            match app.bodies.clone().try_acquire_many_owned(kib) {
                Ok(permit) => room = BodyRoom(Some(Arc::new(permit))),
                Err(_) => {
                    // take the body all the same, a piece at a time: a client that is still sending
                    // would only see its connection break
                    let mut body = request.into_body().into_data_stream();
                    let mut left = length.min(MEDIA_BODY as u64);
                    while let Some(Ok(piece)) = body.next().await {
                        left = left.saturating_sub(piece.len() as u64);
                        if left == 0 {
                            break;
                        }
                    }
                    return ApiError::unavailable("too many large requests in flight").into_response();
                }
            }
        }
    }
    request.extensions_mut().insert(room);
    next.run(request).await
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

async fn completions(State(app): State<Arc<App>>, Extension(room): Extension<BodyRoom>, body: Bytes) -> Response {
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
        generate(
            app.clone(),
            trace,
            permit,
            Prompt { tokens: prompt, room: Some(room), ..Default::default() },
            params,
            false,
        )
        .await
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

// Tokenize the text and temporarily replace each image with a placeholder token.
async fn chat(State(app): State<Arc<App>>, Extension(room): Extension<BodyRoom>, body: Bytes) -> Response {
    let run = async {
        let trace = RequestTrace::begin(&app, true);
        let req: ChatRequest = parse(&body)?;
        check_model(&app, req.model.as_deref())?;
        let (mut input, params) = validate_chat(req, &app.cfg.defaults, app.program.is_some())?;
        let media = std::mem::take(&mut input.media);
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
        generate(app.clone(), trace, permit, Prompt { tokens: prompt, hints, media, room: Some(room) }, params, true)
            .await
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
    cancel: Arc<Cancel>,
    _permit: OwnedSemaphorePermit,
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.cancel.set();
    }
}

#[derive(Default)]
struct Prompt {
    tokens: Vec<u32>,
    /// [`Submission::checkpoint_hints`] for `tokens`.
    hints: Vec<u32>,
    media: Vec<Media>,
    /// Given back once the program has answered.
    room: Option<BodyRoom>,
}

/// Let the program decide what `prompt` becomes, if there is one.
async fn prepare(
    app: &Arc<App>,
    prompt: Prompt,
    deadline: Instant,
    param: &'static str,
) -> Result<(Generation, Vec<u32>), ApiError> {
    let Prompt { tokens, mut hints, media, room: _room } = prompt;
    if app.program.is_none() {
        return Ok((
            Generation { operations: None, part: 0, prompt: tokens, inputs: Vec::new(), keep: Box::new(()) },
            hints,
        ));
    }
    let (tx, rx) = oneshot::channel();
    let before = tokens.clone();
    let a = app.clone();
    let _run = blocking(move || {
        let program = a.program.as_ref().expect("checked");
        Ok(program.start(ProgramRequest { tokens, media }, ProgramReply(tx)))
    })
    .await?;
    let answer = tokio::select! {
        answer = tokio::time::timeout_at(deadline.into(), rx) => answer,
        // what `run` waits for may never come
        _ = app.engine.failed() => return Err(ApiError::internal("the program has failed")),
    };
    let answer = answer
        .map_err(|_| ApiError::internal("the request timed out"))?
        .map_err(|_| ApiError::internal("the program dropped the request"))?;
    let generation = answer.map_err(|e| match e {
        ProgramError::Request(message) => ApiError::invalid(param, message),
        ProgramError::Failed(message) => ApiError::internal(message),
    })?;
    // a hint counts tokens of the prompt as it was: it holds as far as the program left that alone
    let same = before.iter().zip(&generation.prompt).take_while(|(a, b)| a == b).count() as u32;
    hints.retain(|&h| h <= same);
    Ok((generation, hints))
}

async fn generate(
    app: Arc<App>,
    trace: RequestTrace,
    permit: OwnedSemaphorePermit,
    prompt: Prompt,
    params: GenParams,
    chat: bool,
) -> Result<Response, ApiError> {
    let deadline = Instant::now() + app.cfg.timeout;
    let param = if chat { "messages" } else { "prompt" };
    if prompt.tokens.is_empty() {
        return Err(ApiError::invalid(param, "the prompt is empty"));
    }
    let (generation, checkpoint_hints) = prepare(&app, prompt, deadline, param).await?;
    let Generation { operations, part, prompt, inputs, keep } = generation;
    let engine = app.engine.engine(part);
    let max_seq = engine.max_seq_len as usize;
    if prompt.is_empty() {
        return Err(ApiError::invalid(param, "the prompt is empty"));
    }
    if prompt.len() >= max_seq {
        return Err(ApiError::invalid(
            param,
            format!("the prompt has {} tokens; the limit is {max_seq}", prompt.len()),
        ));
    }
    if let (None, Some(limit)) = (&operations, engine.default_call_limit) {
        if prompt.len() > limit as usize {
            return Err(ApiError::invalid(
                param,
                format!("the prompt has {} tokens, exceeding max_tokens={limit} for a single call", prompt.len()),
            ));
        }
    }
    let room = (max_seq - prompt.len()) as u32;
    let max_new = params.max_tokens.unwrap_or(room);
    if max_new == 0 || max_new > room {
        return Err(ApiError::invalid(
            "max_tokens",
            format!("max_tokens must be 1..={room} for this prompt of {} tokens", prompt.len()),
        ));
    }
    let caps = engine;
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
    let cancel = Arc::new(Cancel::default());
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
        part,
        prompt,
        max_new_tokens: max_new,
        stop_tokens,
        sampling,
        inputs,
        checkpoint_hints,
        operations,
        output: OutputSpec { stop: params.stop.clone(), think: app.think.filter(|_| chat) },
        deadline,
        cancel: cancel.clone(),
        events: Box::new(move |event| {
            events.send(event).ok();
        }),
        trace_id: trace.id,
    });
    drop(keep);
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
