//! The inputs a model defines itself (`step.input` in Python).
//!
//! The framework knows one thing about such an input: the axis its values follow. One dimension
//! of its shape is `T` (a value for every token) or `B` (a value for every request); a request
//! brings the values with its prompt, as `[.., prompt length, ..]` or without the `B` dimension.
//! That is enough to cut them along with the tokens when a prompt takes several steps, to tell
//! prefixes of equal tokens and different values apart, and to have them again when a preempted
//! request is recomputed: they stay with the request until it ends.
//!
//! Where the request has no value, the input holds its declared `default`: every token if the
//! request did not give the input at all, generated tokens (or, if declared so, those repeat the
//! prompt's last value), and padding rows.
//!
//! Values per token can also come from device memory: rows of a [value](crate::values) placed at
//! given tokens. The request holds the value until it ends, and is not scheduled before its data
//! is there; each step copies the rows its tokens need straight into the graph's input.
//!
//! Prefix keys: a token whose values are not all the default gets an [`ExtraSpan`] of its own with
//! their digest, and values per request go into the request's namespace. So a key depends on the
//! values only: not on how they were given (left out, given as the default, or repeated), nor on
//! where the prompt ended. A row of a value counts as (the value's digest, row).

use std::collections::BTreeMap;
use std::ops::Range;

use openinfer_api::dtype::DType;
use openinfer_api::graph::{Bindings, Graph, Sym, TensorKind};
use openinfer_api::prefix::{ExtraSpan, NamespaceKey, Pos};
use sha2::{Digest, Sha256};

use crate::exec::{Base, Copy, InputContent};
use crate::values::{ValueDigest, ValueId, Values};

/// A dense tensor in host memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostTensor {
    pub shape: Vec<i64>,
    pub dtype: DType,
    pub bytes: Vec<u8>,
}

/// What a request gives for an input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputValue {
    /// All of it.
    Host(HostTensor),
    /// Rows of values at some of the tokens; the others hold the default. For an input whose first
    /// dimension is `T`.
    Rows(Vec<PlacedRows>),
}

impl From<HostTensor> for InputValue {
    fn from(t: HostTensor) -> Self {
        Self::Host(t)
    }
}

/// Rows `row .. row + len` (along the first dimension) of a value, at tokens `token .. token + len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedRows {
    pub value: ValueId,
    pub token: u32,
    pub row: u32,
    pub len: u32,
}

/// An input the model defines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInput {
    pub name: String,
    pub dtype: DType,
    /// The dimensions before and after the one that follows tokens or requests.
    before: Vec<i64>,
    after: Vec<i64>,
    /// One value per token, else one per request.
    per_token: bool,
    /// Elements in `before`, and bytes in `after`: a value is `outer` runs of `inner` bytes.
    outer: usize,
    inner: usize,
    /// One run of the default value.
    default: Vec<u8>,
    repeat_last: bool,
}

impl ModelInput {
    /// The graph's, in tensor order.
    pub fn of_graph(graph: &Graph) -> Vec<ModelInput> {
        let inputs = graph.tensors().iter().filter_map(|t| {
            let TensorKind::Input { name, fill: Some(fill) } = &t.kind else { return None };
            // `Graph` checked that the other dimensions are positive constants
            let dims: Vec<i64> = t.shape.iter().map(|d| d.eval(&Bindings::default()).unwrap_or(0)).collect();
            let (before, after) = (dims[..fill.axis].to_vec(), dims[fill.axis + 1..].to_vec());
            let count = |dims: &[i64]| dims.iter().product::<i64>() as usize;
            Some(ModelInput {
                name: name.clone(),
                dtype: t.dtype,
                per_token: fill.per == Sym::T,
                outer: count(&before),
                inner: count(&after) * fill.default.len(),
                default: fill.default.repeat(count(&after)),
                repeat_last: fill.repeat_last,
                before,
                after,
            })
        });
        inputs.collect()
    }

    /// Whether it has a value for every token (else for every request).
    pub fn per_token(&self) -> bool {
        self.per_token
    }

    /// The shape a request with `prompt` tokens gives.
    fn given_shape(&self, prompt: usize) -> Vec<i64> {
        let axis = self.per_token.then_some(prompt as i64);
        self.before.iter().copied().chain(axis).chain(self.after.iter().copied()).collect()
    }

    /// This input for a step of `count` tokens (or requests): `rows` are requests, each with the
    /// place its first value goes to and the tokens it advances by.
    pub(super) fn pack<'a>(
        &self,
        index: usize,
        count: usize,
        rows: impl Iterator<Item = (usize, Range<usize>, &'a RequestInputs)>,
    ) -> InputContent {
        let mut host: Option<Vec<u8>> = None;
        let mut copies = Vec::new();
        for (at, tokens, given) in rows {
            match given.values.get(index).and_then(Option::as_ref) {
                None => {}
                Some(Given::Host(values)) => {
                    let out = host.get_or_insert_with(|| self.default.repeat(self.outer * count));
                    self.pack_host(out, count, at, tokens, values, given.prompt);
                }
                Some(Given::Rows(rows)) => {
                    let place = |token: usize| ((at + token - tokens.start) * self.inner) as u64;
                    rows.iter().for_each(|r| r.copies(&tokens, self.inner as u64, place, &mut copies));
                }
            }
        }
        // a default whose bytes are all equal, zero above all, needs no upload
        let same = self.default.first().filter(|first| self.default.iter().all(|b| b == *first));
        let base = match (host, same) {
            (Some(bytes), _) => Base::Bytes(bytes),
            (None, Some(&byte)) => Base::Byte(byte),
            (None, None) => Base::Bytes(self.default.repeat(self.outer * count)),
        };
        InputContent { base, copies }
    }

    fn pack_host(&self, out: &mut [u8], count: usize, at: usize, tokens: Range<usize>, values: &[u8], prompt: usize) {
        let (from, len) = if self.per_token { (tokens, prompt) } else { (0..1, 1) };
        let known = from.start.min(len)..from.end.min(len);
        for o in 0..self.outer {
            let src = |i: usize| (o * len + i) * self.inner;
            let dst = |i: usize| (o * count + at + i - from.start) * self.inner;
            if !known.is_empty() {
                out[dst(known.start)..dst(known.end)].copy_from_slice(&values[src(known.start)..src(known.end)]);
            }
            if self.repeat_last {
                for i in from.start.max(len)..from.end {
                    out[dst(i)..dst(i + 1)].copy_from_slice(&values[src(len - 1)..src(len)]);
                }
            }
        }
    }

    /// Check rows of values against this input and a prompt of `prompt` tokens.
    fn rows(&self, rows: Vec<PlacedRows>, prompt: usize, values: &Values) -> Result<Vec<Rows>, String> {
        let name = &self.name;
        if !self.per_token || !self.before.is_empty() {
            return Err(format!("input {name:?}: rows of values are for inputs whose first dimension is T"));
        }
        if self.repeat_last {
            return Err(format!("input {name:?} repeats its last value, which needs an array for the whole prompt"));
        }
        let mut end = 0;
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let info = values.info(r.value).map_err(|e| format!("input {name:?}: {e}"))?;
            if info.dtype != self.dtype || info.shape.is_empty() || info.shape[1..] != self.after {
                return Err(format!(
                    "input {name:?} takes rows of {} {:?}, the value is {} {:?}",
                    self.dtype, self.after, info.dtype, info.shape
                ));
            }
            let (token, row, len) = (u64::from(r.token), u64::from(r.row), u64::from(r.len));
            if row + len > info.shape[0] as u64 {
                return Err(format!("input {name:?}: rows {row}..{} of a value of {}", row + len, info.shape[0]));
            }
            if token < end || token + len > prompt as u64 {
                return Err(format!(
                    "input {name:?}: rows must be placed in order of tokens, without overlap, within the {prompt} \
                     prompt tokens; got {token}..{} after {end}",
                    token + len
                ));
            }
            end = token + len;
            out.push(Rows { at: r, digest: info.digest, segments: Vec::new() });
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Given {
    /// Bytes of [`ModelInput::given_shape`].
    Host(Vec<u8>),
    Rows(Vec<Rows>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Rows {
    at: PlacedRows,
    digest: ValueDigest,
    /// Where the rows are, in order; empty until the value is ready.
    segments: Vec<(u64, u64)>,
}

impl Rows {
    /// Copies of the rows at `tokens`, `inner` bytes each; `place`: where a token's row goes.
    fn copies(&self, tokens: &Range<usize>, inner: u64, place: impl Fn(usize) -> u64, out: &mut Vec<Copy>) {
        let first = self.at.token as usize;
        let start = tokens.start.max(first);
        let end = tokens.end.min(first + self.at.len as usize);
        if start >= end {
            return;
        }
        // the wanted bytes, counted from the first segment's
        let (from, to) = ((start - first) as u64 * inner, (end - first) as u64 * inner);
        let base = place(start);
        let mut at = 0;
        for &(ptr, len) in &self.segments {
            let (a, b) = (from.max(at), to.min(at + len));
            if a < b {
                out.push(Copy { to: base + a - from, from: ptr + a - at, bytes: b - a });
            }
            at += len;
        }
        debug_assert!(at >= to, "a step read a value that is not ready");
    }

    /// The row at token `t`.
    fn row(&self, t: Pos) -> Option<u32> {
        (self.at.token..self.at.token + self.at.len).contains(&t).then(|| t - self.at.token + self.at.row)
    }
}

/// The values one request gave, by position in the engine's list of [`ModelInput`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestInputs {
    /// `None`: not given.
    values: Vec<Option<Given>>,
    /// Tokens the per-token values cover: the submitted prompt.
    prompt: usize,
    pub(crate) group: Option<GroupInputs>,
}

/// Prefix contributions, never device addresses. The tail uses exactly the
/// same encoding as a later prompt spelling out the repeated values.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct InputSummary {
    pub holds_values: bool,
    namespace: Option<[u8; 32]>,
    spans: Vec<(Pos, [u8; 32])>,
    tail: Option<[u8; 32]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupInputs {
    pub request: u64,
    pub peers: Vec<InputSummary>,
}

fn combine(local: Option<[u8; 32]>, peers: impl Iterator<Item = Option<[u8; 32]>>) -> Option<[u8; 32]> {
    let mut hash = Sha256::new_with_prefix(b"openinfer.inputs.by_rank.v1");
    let mut any = false;
    for (pos, digest) in std::iter::once(local).chain(peers).enumerate() {
        if let Some(digest) = digest {
            hash.update(pos.to_le_bytes());
            hash.update(digest);
            any = true;
        }
    }
    any.then(|| hash.finalize().into())
}

impl RequestInputs {
    /// Of a model without inputs of its own.
    pub const NONE: RequestInputs = RequestInputs { values: Vec::new(), prompt: 0, group: None };

    /// Check `given` against `inputs` and, for rows, `store`. The message names the input that does
    /// not fit. Holds nothing yet.
    pub fn new(
        inputs: &[ModelInput],
        mut given: BTreeMap<String, InputValue>,
        prompt: usize,
        store: &Values,
    ) -> Result<Self, String> {
        let mut values = Vec::with_capacity(inputs.len());
        for input in inputs {
            let t = match given.remove(&input.name) {
                None => {
                    values.push(None);
                    continue;
                }
                Some(InputValue::Rows(rows)) => {
                    values.push(Some(Given::Rows(input.rows(rows, prompt, store)?)));
                    continue;
                }
                Some(InputValue::Host(t)) => t,
            };
            let want = input.given_shape(prompt);
            let bytes = input.outer * input.inner * if input.per_token { prompt } else { 1 };
            if t.dtype != input.dtype || t.shape != want || t.bytes.len() != bytes {
                let what = if input.per_token { format!(" for {prompt} prompt tokens") } else { String::new() };
                return Err(format!(
                    "input {:?} is {} {want:?}{what}, got {} {:?} ({} bytes)",
                    input.name,
                    input.dtype,
                    t.dtype,
                    t.shape,
                    t.bytes.len()
                ));
            }
            values.push(Some(Given::Host(t.bytes)));
        }
        if let Some(name) = given.keys().next() {
            let known: Vec<&str> = inputs.iter().map(|i| i.name.as_str()).collect();
            return Err(format!("the model has no input {name:?} (its own inputs: {known:?})"));
        }
        Ok(Self { values, prompt, group: None })
    }

    /// The values it reads, once for every use.
    pub fn held(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.rows().map(|r| r.at.value)
    }

    fn rows(&self) -> impl Iterator<Item = &Rows> {
        self.values.iter().flatten().flat_map(|g| match g {
            Given::Rows(rows) => rows.as_slice(),
            Given::Host(_) => &[],
        })
    }

    /// Whether every value it reads is ready; then they are pinned, and from then on their places
    /// are known. The request must hold them.
    pub fn resolve(&mut self, inputs: &[ModelInput], store: &mut Values) -> bool {
        if !self.held().all(|id| store.is_ready(id).expect("held")) {
            return false;
        }
        self.held().for_each(|id| store.pin(id));
        for (input, given) in inputs.iter().zip(&mut self.values) {
            let Some(Given::Rows(rows)) = given else { continue };
            for r in rows {
                let bytes = |row: u32| u64::from(row) * input.inner as u64;
                let range = bytes(r.at.row)..bytes(r.at.row + r.at.len);
                r.segments = store.segments(r.at.value, range).expect("held");
            }
        }
        true
    }

    /// The namespace of the request's prefix keys: `base`, unless a value per request differs from
    /// its default.
    pub fn namespace(&self, inputs: &[ModelInput], base: NamespaceKey) -> NamespaceKey {
        if let Some(group) = &self.group {
            return combine(self.local_namespace(inputs), group.peers.iter().map(|p| p.namespace))
                .map(|d| NamespaceKey(Sha256::new_with_prefix(base.0).chain_update(d).finalize().into()))
                .unwrap_or(base);
        }
        let mut values = ValueHash::new(b"openinfer.prefix.request.v1\0");
        values.hash.update(base.0);
        for (input, given) in self.given(inputs).filter(|(i, _)| !i.per_token) {
            if let Given::Host(bytes) = given {
                values.add(input, bytes, 0, 1);
            }
        }
        values.finish().map_or(base, NamespaceKey)
    }

    fn local_namespace(&self, inputs: &[ModelInput]) -> Option<[u8; 32]> {
        let mut values = ValueHash::new(b"openinfer.rank.request.v1");
        for (input, given) in self.given(inputs).filter(|(i, _)| !i.per_token) {
            if let Given::Host(bytes) = given {
                values.add(input, bytes, 0, 1);
            }
        }
        values.finish()
    }
    pub fn summary(&self, inputs: &[ModelInput]) -> InputSummary {
        let n = self.prompt as Pos;
        InputSummary {
            holds_values: self.held().next().is_some(),
            namespace: self.local_namespace(inputs),
            spans: self.spans(inputs, 0..n).into_iter().map(|s| (s.start, s.digest)).collect(),
            tail: self.spans(inputs, n..n + 1).first().map(|s| s.digest),
        }
    }
    /// The spans that tell `tokens` with these values from the same tokens with others.
    pub fn spans(&self, inputs: &[ModelInput], tokens: Range<Pos>) -> Vec<ExtraSpan> {
        if self.given(inputs).all(|(i, _)| !i.per_token)
            && self.group.as_ref().is_none_or(|g| g.peers.iter().all(|p| p.spans.is_empty() && p.tail.is_none()))
        {
            return Vec::new();
        }
        let span = |t: Pos| {
            let mut values = ValueHash::new(b"openinfer.prefix.token.v1\0");
            for (input, given) in self.given(inputs).filter(|(i, _)| i.per_token) {
                let at = t as usize;
                match given {
                    Given::Host(bytes) if at < self.prompt || input.repeat_last => {
                        values.add(input, bytes, at.min(self.prompt - 1), self.prompt)
                    }
                    Given::Host(_) => {}
                    Given::Rows(rows) => {
                        // in order of tokens
                        let i = rows.partition_point(|r| r.at.token + r.at.len <= t);
                        if let Some((r, row)) = rows.get(i).and_then(|r| Some((r, r.row(t)?))) {
                            values.add_row(input, &r.digest, row);
                        }
                    }
                }
            }
            let local = values.finish();
            let digest = match &self.group {
                None => local,
                Some(g) => combine(
                    local,
                    g.peers.iter().map(|p| {
                        if (t as usize) < self.prompt {
                            p.spans.binary_search_by_key(&t, |s| s.0).ok().map(|i| p.spans[i].1)
                        } else {
                            p.tail
                        }
                    }),
                ),
            }?;
            Some(ExtraSpan { start: t, end: t + 1, modality: 0, atomic: false, digest })
        };
        tokens.filter_map(span).collect()
    }

    fn given<'a>(&'a self, inputs: &'a [ModelInput]) -> impl Iterator<Item = (&'a ModelInput, &'a Given)> {
        inputs.iter().zip(&self.values).filter_map(|(input, v)| Some((input, v.as_ref()?)))
    }
}

/// The digest of the values that are not the default, if there are any.
struct ValueHash {
    hash: Sha256,
    any: bool,
}

impl ValueHash {
    fn new(domain: &[u8]) -> Self {
        Self { hash: Sha256::new_with_prefix(domain), any: false }
    }

    /// Value `at` of the `len` in `given`.
    fn add(&mut self, input: &ModelInput, given: &[u8], at: usize, len: usize) {
        let runs = || (0..input.outer).map(|o| &given[(o * len + at) * input.inner..][..input.inner]);
        if runs().all(|run| run == input.default) {
            return;
        }
        self.start(input, 0);
        runs().for_each(|run| self.hash.update(run));
    }

    /// Row `row` of a value.
    fn add_row(&mut self, input: &ModelInput, value: &ValueDigest, row: u32) {
        self.start(input, 1);
        self.hash.update(value);
        self.hash.update(row.to_le_bytes());
    }

    fn start(&mut self, input: &ModelInput, kind: u8) {
        self.any = true;
        self.hash.update((input.name.len() as u32).to_le_bytes());
        self.hash.update(&input.name);
        self.hash.update([kind]);
    }

    fn finish(self) -> Option<[u8; 32]> {
        self.any.then(|| self.hash.finalize().into())
    }
}

#[cfg(test)]
mod tests;
