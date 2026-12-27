//! Programs (`oi.serve`): the front process's connection to its ranks, the HTTP server in front of
//! the user's `run`, and the entry of a rank's process.

use std::collections::BTreeMap;
use std::future::Future;
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use openinfer_server::backend::{Backend, EngineInfo, GivenInput, GivenRows, Submission};
use openinfer_server::http::{Generation, Program, ProgramError, ProgramReply, ProgramRequest, ServeConfig, Server};
use openinfer_server::program::{PartArchive, ProgramSpec};
use openinfer_server::remote::{CallArg, Remote};
use openinfer_server::worker::{run_rank, Connections};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tokio::sync::Notify;

use crate::engine::{host_tensor, runtime_err, value_err, Input, StageInput};
use crate::serve::{exit_with_parent, ServeSpec};

/// Check a program's description (openinfer_server::program).
#[pyfunction]
pub fn check_program(spec_json: &str) -> PyResult<()> {
    ProgramSpec::parse(spec_json).map(|_| ()).map_err(value_err)
}

/// Run rank `rank` of the program the front describes until it closes the connection. `front` and
/// `peers` (by rank) are inherited socket descriptors, which this takes over.
#[pyfunction]
#[pyo3(signature = (*, rank, front, peers, parent_pid))]
pub fn run_program_rank(
    py: Python<'_>,
    rank: usize,
    front: i32,
    peers: Vec<(usize, i32)>,
    parent_pid: u32,
) -> PyResult<()> {
    exit_with_parent(parent_pid);
    let connections =
        Connections { front: socket(front), peers: peers.into_iter().map(|(rank, fd)| (rank, socket(fd))).collect() };
    py.detach(move || run_rank(rank, connections)).map_err(PyRuntimeError::new_err)
}

fn socket(fd: i32) -> UnixStream {
    // SAFETY: the parent opened it for this and passed ownership (`oi.serve`)
    unsafe { UnixStream::from_raw_fd(fd) }
}

/// The front process's side of a program.
#[pyclass(frozen, module = "openinfer._core")]
pub struct Front {
    remote: Arc<Remote>,
    spec: ProgramSpec,
    stop: Arc<Notify>,
}

/// A stage call's output: name, number, shape, dtype.
#[derive(FromPyObject)]
enum Argument {
    Shards(BTreeMap<usize, Input>),
    One(Input),
}

fn given(inputs: BTreeMap<String, Argument>) -> PyResult<Vec<(String, GivenInput)>> {
    let convert = |input| {
        Ok::<_, PyErr>(match input {
            Input::Host(a) => GivenInput::Host(host_tensor(a)?),
            Input::Rows(r) => GivenInput::Rows(
                r.into_iter().map(|(value, token, row, len)| GivenRows { value, token, row, len }).collect(),
            ),
        })
    };
    inputs
        .into_iter()
        .map(|(name, arg)| {
            let value = match arg {
                Argument::One(v) => convert(v)?,
                Argument::Shards(m) => {
                    GivenInput::PerRank(m.into_iter().map(|(r, v)| Ok((r, convert(v)?))).collect::<PyResult<_>>()?)
                }
            };
            Ok((name, value))
        })
        .collect()
}

type ShardOutput = (String, Vec<u64>, Vec<i64>, &'static str);
type CallOutput = (String, u64, Vec<i64>, &'static str);

#[pymethods]
impl Front {
    /// Wait for the ranks at the other end of `sockets` (by rank; taken over) to build their parts.
    #[new]
    fn new(py: Python<'_>, spec_json: &str, sockets: Vec<i32>) -> PyResult<Self> {
        let spec = ProgramSpec::parse(spec_json).map_err(value_err)?;
        let streams = sockets.into_iter().map(socket).collect();
        // on a thread of its own, so that Ctrl-C ends the wait
        let s = spec.clone();
        let connecting = std::thread::spawn(move || Remote::connect(&s, streams).map(Box::new));
        while !connecting.is_finished() {
            py.check_signals()?;
            py.detach(|| std::thread::sleep(Duration::from_millis(50)));
        }
        let remote = connecting.join().map_err(|_| runtime_err("connecting to the ranks failed"))?;
        let remote = *remote.map_err(PyRuntimeError::new_err)?;
        Ok(Self { remote: Arc::new(remote), spec, stop: Arc::default() })
    }

    /// Call stage `part`; its outputs are held until `release`.
    fn call(&self, py: Python<'_>, part: usize, inputs: BTreeMap<String, StageInput>) -> PyResult<Vec<CallOutput>> {
        let arg = |input| match input {
            StageInput::Host(a) => Ok::<_, PyErr>(CallArg::Host(host_tensor(a)?)),
            StageInput::Rows((value, first, rows)) => Ok(CallArg::Rows { value, first, rows }),
        };
        let inputs: BTreeMap<_, _> = inputs.into_iter().map(|(n, a)| Ok((n, arg(a)?))).collect::<PyResult<_>>()?;
        let out = py.detach(|| self.remote.call(part, inputs)).map_err(value_err)?;
        Ok(out.into_iter().map(|(name, value, info)| (name, value, info.shape, info.dtype.name())).collect())
    }

    fn call_shards(
        &self,
        py: Python<'_>,
        part: usize,
        shards: Vec<BTreeMap<String, StageInput>>,
    ) -> PyResult<Vec<ShardOutput>> {
        let shards = shards
            .into_iter()
            .map(|inputs| {
                inputs
                    .into_iter()
                    .map(|(name, input)| {
                        let arg = match input {
                            StageInput::Host(a) => CallArg::Host(host_tensor(a)?),
                            StageInput::Rows((value, first, rows)) => CallArg::Rows { value, first, rows },
                        };
                        Ok((name, arg))
                    })
                    .collect::<PyResult<_>>()
            })
            .collect::<PyResult<_>>()?;
        let out = py.detach(|| self.remote.call_shards(part, shards)).map_err(value_err)?;
        Ok(out.into_iter().map(|(name, values, info)| (name, values, info.shape, info.dtype.name())).collect())
    }

    fn control<'py>(
        &self,
        py: Python<'py>,
        rank: usize,
        command: &str,
    ) -> PyResult<(String, Vec<Bound<'py, PyBytes>>)> {
        let op = serde_json::from_str(command).map_err(value_err)?;
        let (meta, data) = py.detach(|| self.remote.control(rank, op)).map_err(runtime_err)?;
        Ok((meta.to_string(), data.iter().map(|b| PyBytes::new(py, b)).collect()))
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_local(
        &self,
        py: Python<'_>,
        part: usize,
        prompt: Vec<u32>,
        max_new_tokens: u32,
        stop_tokens: Vec<u32>,
        priority: i32,
        options: &str,
        inputs: BTreeMap<String, Argument>,
        checkpoint_hints: Vec<u32>,
        plan_json: Option<&str>,
    ) -> PyResult<u64> {
        let inputs = given(inputs)?;
        let s = openinfer_server::ipc::Submit {
            part,
            id: 0,
            manual: Some(priority),
            peers: vec![],
            max_new_tokens,
            stop_tokens,
            sampling: serde_json::from_str(options).map_err(value_err)?,
            checkpoint_hints,
            operations: plan_json.map(serde_json::from_str).transpose().map_err(value_err)?,
            stop: vec![],
            think: None,
            timeout_ms: 0,
            trace_id: 0,
            inputs: vec![],
        };
        py.detach(|| self.remote.submit_local(s, prompt, inputs)).map_err(value_err)
    }

    fn healthy(&self) -> bool {
        self.remote.healthy()
    }
    fn release(&self, value: u64) {
        self.remote.release(value);
    }

    /// Call `done(bytes, None)` or `done(None, message)` on another thread when a value is there.
    fn read(&self, value: u64, done: Py<PyAny>) {
        self.remote.read(
            value,
            Box::new(move |result| {
                Python::attach(|py| {
                    let (data, error) = match &result {
                        Ok(data) => (Some(PyBytes::new(py, data)), None),
                        Err(e) => (None, Some(e.as_str())),
                    };
                    if let Err(e) = done.call1(py, (data, error)) {
                        e.write_unraisable(py, None);
                    }
                })
            }),
        );
    }

    /// Serve HTTP until SIGINT / SIGTERM, or raise when a rank fails. For each request
    /// `handler(request)` is called on some thread; it starts `run` and returns what `.cancel()`s
    /// it.
    ///
    /// `body_memory`: bytes of large request bodies taken in at once.
    fn serve(&self, py: Python<'_>, serve_json: &str, body_memory: u64, handler: Py<PyAny>) -> PyResult<()> {
        let settings: serde_json::Value = serde_json::from_str(serve_json).map_err(value_err)?;
        let serve = ServeSpec::parse(Some(&settings)).map_err(value_err)?;
        let max_seq_len = (0..self.spec.parts.len())
            .filter(|&i| matches!(self.spec.parts[i].archive, PartArchive::Engine(_)))
            .map(|i| self.remote.engine(i).max_seq_len)
            .max()
            .unwrap_or(0);
        let config = ServeConfig { body_memory, ..serve.config(self.spec.checkpoint.clone(), max_seq_len)? };
        let stop = self.stop.clone();
        let backend = Box::new(Shared(self.remote.clone()));
        py.detach(move || {
            let server = Server::program(config, backend, Box::new(Handler(handler))).map_err(|e| e.to_string())?;
            // a signal that came before the server took them over is with Python: let its handler run,
            // which calls `stop`
            let listening = || {
                Python::attach(|py| {
                    if let Err(e) = py.check_signals() {
                        e.write_unraisable(py, None);
                    }
                })
            };
            server.run_until(listening, async move { stop.notified().await }).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// End `serve`, now or as soon as it is called.
    fn stop(&self) {
        self.stop.notify_one();
    }
}

/// The HTTP server's hold on the ranks.
struct Shared(Arc<Remote>);

impl Backend for Shared {
    fn healthy(&self) -> bool {
        self.0.healthy()
    }
    fn engine(&self, part: usize) -> EngineInfo {
        self.0.engine(part)
    }
    fn samples(&self) -> bool {
        self.0.samples()
    }
    fn tracer(&self) -> &openinfer_core::api::trace::Tracer {
        self.0.tracer()
    }
    fn failed(&self) -> Pin<Box<dyn Future<Output = String> + Send>> {
        self.0.failed()
    }
    fn submit(&self, s: Submission) -> bool {
        self.0.submit(s)
    }
}

struct Handler(Py<PyAny>);

impl Program for Handler {
    fn start(&self, request: ProgramRequest, reply: ProgramReply) -> Box<dyn Send> {
        let ProgramRequest { tokens, media } = request;
        Python::attach(|py| {
            let media = media.into_iter().map(|m| (m.kind, m.format, m.data)).collect();
            let request = Request { tokens, media, reply: Mutex::new(Some(reply)) };
            let started = Py::new(py, request).and_then(|request| {
                let task = self.0.call1(py, (request.clone_ref(py),))?;
                Ok(task)
            });
            match started {
                Ok(task) => Box::new(Task(task)) as Box<dyn Send>,
                Err(e) => {
                    // the request is dropped with its reply: the client gets an error
                    e.write_unraisable(py, None);
                    Box::new(())
                }
            }
        })
    }
}

/// A started `run`, cancelled when dropped. (Cancelling one that is done does nothing.)
struct Task(Py<PyAny>);

impl Drop for Task {
    fn drop(&mut self) {
        Python::attach(|py| {
            if let Err(e) = self.0.call_method0(py, "cancel") {
                e.write_unraisable(py, None);
            }
        });
    }
}

/// Python objects that go as soon as this is dropped. Dropped on another thread, a `Py` waits for
/// the next time someone takes the GIL, which can be long; and a handle in it holds device memory.
struct Keep(Option<Py<PyAny>>);

impl Drop for Keep {
    fn drop(&mut self) {
        Python::attach(|py| drop(self.0.take().map(|o| o.into_bound(py))));
    }
}

/// A request as `run` gets it, and the way back for its answer.
#[pyclass(frozen, module = "openinfer._core")]
pub struct Request {
    /// The prompt's token ids, with one placeholder per medium.
    #[pyo3(get)]
    tokens: Vec<u32>,
    media: Vec<(&'static str, String, Vec<u8>)>,
    reply: Mutex<Option<ProgramReply>>,
}

impl Request {
    fn answer(&self, answer: Result<Generation, ProgramError>) -> PyResult<()> {
        let reply = self.reply.lock().expect("not poisoned").take();
        reply.ok_or_else(|| runtime_err("the request was answered already"))?.send(answer);
        Ok(())
    }
}

#[pymethods]
impl Request {
    /// (kind, format, data) of what the messages carry besides text, in order.
    #[getter]
    fn media<'py>(&self, py: Python<'py>) -> Vec<(&'static str, &str, Bound<'py, PyBytes>)> {
        self.media.iter().map(|(kind, format, data)| (*kind, format.as_str(), PyBytes::new(py, data))).collect()
    }

    /// Generate after `prompt` with engine `part`. `keep` is dropped once the request is on its
    /// way: until then it keeps the handles among `inputs` alive.
    fn generate(
        &self,
        part: usize,
        prompt: Vec<u32>,
        inputs: BTreeMap<String, Argument>,
        keep: Py<PyAny>,
        plan_json: &str,
    ) -> PyResult<()> {
        let inputs = given(inputs)?;
        if prompt.is_empty() {
            return Err(PyValueError::new_err("the prompt is empty"));
        }
        self.answer(Ok(Generation {
            operations: Some(
                serde_json::from_str(plan_json).map_err(|e| PyValueError::new_err(format!("invalid plan: {e}")))?,
            ),
            part,
            prompt,
            inputs,
            keep: Box::new(Keep(Some(keep))),
        }))
    }

    /// End the request with an error: the client's (`bad_request`), or the program's.
    fn fail(&self, message: String, bad_request: bool) -> PyResult<()> {
        self.answer(Err(if bad_request { ProgramError::Request(message) } else { ProgramError::Failed(message) }))
    }
}
