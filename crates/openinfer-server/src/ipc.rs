//! What the processes of a program say to each other: the front process, with HTTP
//! and the user's `run`, to each rank and back, and ranks among themselves. Every pair has a
//! socket of its own, made before the rank starts, so there is no address and nothing to
//! authenticate; the end of one side is the end of the connection.
//!
//! A frame is a JSON message with binary blobs after it, all lengths first, little-endian:
//! `u32 json length, u32 blobs, u64 length of each blob, json, blobs`.
//!
//! The front numbers values and requests, across all ranks. Messages on one socket keep their
//! order, so what a message refers to has been announced by the ones before it.

use std::io::{self, Read, Write};

use openinfer_core::api::graph::Bindings;
use openinfer_core::engine::lower::{HostInput, Lowered};
use openinfer_core::engine::Sampling;
use openinfer_core::exec::{Base, InputContent};
use openinfer_core::values::ValueInfo;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::program::ProgramSpec;
use crate::protocol::TokenLogprob;

/// Front to rank.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToRank {
    /// The first message: what to build.
    Program {
        spec: Box<ProgramSpec>,
    },
    Control {
        id: u64,
        op: Control,
    },
    /// Run a stage. The blobs hold its host arrays in input order.
    Call {
        id: u64,
        part: usize,
        items: i64,
        inputs: Vec<WireCallInput>,
        outputs: Vec<(u64, WireInfo)>,
    },
    /// The front holds it no longer.
    Release {
        value: u64,
    },
    /// Another rank is about to fetch it, or to return it: keep it until then.
    Lend {
        value: u64,
    },
    /// Send it back when it is there.
    Read {
        value: u64,
    },
    /// Blobs: the prompt (u32), then the host arrays among `inputs`.
    Submit(Box<Submit>),
    Cancel {
        id: u64,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WireCallInput {
    Host,
    /// Bytes `from .. from + bytes` of a value; `home`: the rank that has it.
    Value {
        value: u64,
        home: usize,
        info: WireInfo,
        from: u64,
        bytes: u64,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Submit {
    pub manual: Option<i32>,
    pub peers: Vec<openinfer_core::engine::inputs::InputSummary>,
    pub part: usize,
    pub id: u64,
    pub max_new_tokens: u32,
    pub stop_tokens: Vec<u32>,
    pub sampling: WireSampling,
    pub checkpoint_hints: Vec<u32>,
    pub operations: Option<Vec<openinfer_core::engine::plan::Operation>>,
    pub stop: Vec<String>,
    /// The ids of the thinking tags, if the reply is to be split.
    pub think: Option<(u32, u32)>,
    pub timeout_ms: u64,
    pub trace_id: u64,
    pub inputs: Vec<(String, WireInput)>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WireInput {
    Host { dtype: String, shape: Vec<i64> },
    Rows { rows: Vec<WireRows> },
}

/// Rows of a value at tokens of the prompt; `home`: the rank that has it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WireRows {
    pub value: u64,
    pub home: usize,
    pub info: WireInfo,
    pub token: u32,
    pub row: u32,
    pub len: u32,
}

/// Rank to front.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FromRank {
    Reply {
        id: u64,
        result: Result<serde_json::Value, String>,
    },
    /// Everything is built. By part: what its engine can do, and the bytes its stage has for outputs; `None`
    /// for others.
    Ready {
        engines: Vec<Option<EngineInfo>>,
        stages: Vec<Option<u64>>,
    },
    /// It could not be built, or broke: the process is about to end.
    Failed {
        message: String,
    },
    Delta {
        id: u64,
        content: String,
        reasoning: String,
        logprobs: Vec<WireLogprob>,
    },
    Done {
        id: u64,
        stopped: bool,
        completion_tokens: u32,
        cached_tokens: u32,
    },
    Error {
        id: u64,
        message: String,
    },
    /// The value a `Read` asked for. Blob: its bytes.
    Value {
        value: u64,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub enum Control {
    Register { part: usize, request: u64, len: usize, inputs: Vec<(String, WireInput)> },
    ReleaseInputs { request: u64 },
    Advance { part: usize },
    CancelLocal { part: usize, request: u64 },
    Info { part: usize },
    Trace { part: usize, stop: bool },
    LastOutputs { part: usize, seq: u64 },
    Ready { value: u64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StageMsg {
    Registered { id: u64, missing: bool },
    Skip { id: u64 },
    Prepare { ids: Vec<u64> },
    Vote { proposal: openinfer_core::stage::Proposal, wanted: bool },
    Abort { retry: Option<u64> },
    Aborted,
    Commit { seq: u64 },
    Done,
    Publish,
}

/// Rank to rank.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToPeer {
    Group {
        part: usize,
        msg: StageMsg,
    },
    Pin {
        part: usize,
        id: u64,
    },
    Pinned {
        id: u64,
        ok: bool,
    },
    Unpin {
        id: u64,
    },
    DropInputs {
        id: u64,
    },
    StepDone {
        seq: u64,
    },
    /// Send me the value lent for me when it is there.
    Fetch {
        value: u64,
    },
    /// I do not need the value lent for me.
    Return {
        value: u64,
    },
    /// Blob: the value's bytes.
    Data {
        value: u64,
    },
    /// Before the first rank of an engine on several builds it: where the others meet it.
    Meet {
        part: usize,
        address: String,
        token: String,
    },
    /// From the first rank to the others: run this step. Blobs: the inputs, but those of one byte.
    Step {
        seq: u64,
        rows: Vec<openinfer_core::engine::lower::RowSpec>,
        part: usize,
        entry: usize,
        transfers: Vec<openinfer_core::engine::plan::Transfer>,
        bindings: [Option<i64>; 3],
        inputs: Vec<(String, WireStepInput)>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireStepInput {
    I32,
    I64,
    F32,
    /// One of the model's own.
    Own,
    /// One of the model's own, every byte of which is this.
    Fill(u8),
}

impl ToPeer {
    /// `step`, which must not refer to device memory ([`openinfer_core::engine::device::Tell`]).
    pub fn step(part: usize, seq: u64, step: &Lowered) -> (Self, Vec<Vec<u8>>) {
        fn bytes<const N: usize, T: Copy>(values: &[T], to: impl Fn(T) -> [u8; N]) -> Vec<u8> {
            values.iter().flat_map(|&v| to(v)).collect()
        }
        let Bindings { t, b, p } = step.bindings;
        let mut blobs = Vec::with_capacity(step.inputs.len());
        let mut wire = |value: &HostInput| {
            let (kind, blob) = match value {
                HostInput::I32(v) => (WireStepInput::I32, bytes(v, i32::to_le_bytes)),
                HostInput::I64(v) => (WireStepInput::I64, bytes(v, i64::to_le_bytes)),
                HostInput::F32(v) => (WireStepInput::F32, bytes(v, f32::to_le_bytes)),
                HostInput::Own(InputContent { base, copies }) => {
                    assert!(copies.is_empty(), "a step for another rank refers to device memory");
                    match base {
                        Base::Byte(byte) => return WireStepInput::Fill(*byte),
                        Base::Bytes(bytes) => (WireStepInput::Own, bytes.clone()),
                    }
                }
            };
            blobs.push(blob);
            kind
        };
        let inputs = step.inputs.iter().map(|(name, value)| (name.clone(), wire(value))).collect();
        (
            Self::Step {
                seq,
                rows: step.rows.clone(),
                part,
                entry: step.entry,
                transfers: step.transfers.clone(),
                bindings: [t, b, p],
                inputs,
            },
            blobs,
        )
    }
}

pub(crate) fn decode_words<const N: usize, T>(bytes: &[u8], from: fn([u8; N]) -> T) -> Result<Vec<T>, String> {
    bytes.chunks(N).map(|word| word.try_into().map(from).map_err(|_| format!("truncated {N}-byte word"))).collect()
}

/// The step of a [`ToPeer::Step`].
pub fn read_step(
    entry: usize,
    transfers: Vec<openinfer_core::engine::plan::Transfer>,
    [t, b, p]: [Option<i64>; 3],
    inputs: Vec<(String, WireStepInput)>,
    blobs: Vec<Vec<u8>>,
) -> Result<Lowered, String> {
    let mut blobs = blobs.into_iter();
    let mut blob = || blobs.next().ok_or("a step without all of its inputs");
    let one = |(name, kind): (String, WireStepInput)| {
        let value = match kind {
            WireStepInput::I32 => HostInput::I32(decode_words(&blob()?, i32::from_le_bytes)?),
            WireStepInput::I64 => HostInput::I64(decode_words(&blob()?, i64::from_le_bytes)?),
            WireStepInput::F32 => HostInput::F32(decode_words(&blob()?, f32::from_le_bytes)?),
            WireStepInput::Own => HostInput::Own(InputContent { base: Base::Bytes(blob()?), copies: Vec::new() }),
            WireStepInput::Fill(byte) => HostInput::Own(InputContent { base: Base::Byte(byte), copies: Vec::new() }),
        };
        Ok::<_, String>((name, value))
    };
    let inputs = inputs.into_iter().map(one).collect::<Result<_, _>>()?;
    Ok(Lowered { rows: vec![], entry, transfers, bindings: Bindings { t, b, p }, inputs })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineInfo {
    pub sampling: bool,
    pub max_top_logprobs: Option<u32>,
    pub max_seq_len: u32,
    pub default_call_limit: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WireInfo {
    digest: [u8; 32],
    shape: Vec<i64>,
    dtype: String,
    bytes: u64,
}

impl From<&ValueInfo> for WireInfo {
    fn from(v: &ValueInfo) -> Self {
        Self { digest: v.digest, shape: v.shape.clone(), dtype: v.dtype.name().into(), bytes: v.bytes }
    }
}

impl WireInfo {
    pub fn info(self) -> Result<ValueInfo, String> {
        let dtype = self.dtype.parse().map_err(|e| format!("{e}"))?;
        Ok(ValueInfo { digest: self.digest, shape: self.shape, dtype, bytes: self.bytes })
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WireSampling {
    temperature: f32,
    top_p: f32,
    top_k: u32,
    min_p: f32,
    seed: u64,
    top_logprobs: Option<u32>,
}

impl From<Sampling> for WireSampling {
    fn from(s: Sampling) -> Self {
        let Sampling { temperature, top_p, top_k, min_p, seed, top_logprobs } = s;
        Self { temperature, top_p, top_k, min_p, seed, top_logprobs }
    }
}

impl From<WireSampling> for Sampling {
    fn from(s: WireSampling) -> Self {
        let WireSampling { temperature, top_p, top_k, min_p, seed, top_logprobs } = s;
        Self { temperature, top_p, top_k, min_p, seed, top_logprobs }
    }
}

/// Text, bytes, logprob; the alternatives; the offset. The numbers as their bits: JSON has no -inf.
pub type WireLogprob = (String, Vec<u8>, u32, Vec<(String, Vec<u8>, u32)>, usize);

impl From<TokenLogprob> for WireLogprob {
    fn from(t: TokenLogprob) -> Self {
        let top = t.top.into_iter().map(|(text, bytes, p)| (text, bytes, p.to_bits())).collect();
        (t.text, t.bytes, t.logprob.to_bits(), top, t.offset)
    }
}

impl From<WireLogprob> for TokenLogprob {
    fn from((text, bytes, logprob, top, offset): WireLogprob) -> Self {
        let top = top.into_iter().map(|(text, bytes, p)| (text, bytes, f32::from_bits(p))).collect();
        Self { text, bytes, logprob: f32::from_bits(logprob), top, offset }
    }
}

/// The largest JSON message and number of blobs a peer can send: beyond that it is not one.
const MAX_JSON: u32 = 256 << 20;
const MAX_BLOBS: u32 = 1 << 16;

pub fn write_frame(to: &mut impl Write, message: &impl Serialize, blobs: &[impl AsRef<[u8]>]) -> io::Result<()> {
    let json = serde_json::to_vec(message)?;
    let mut head = Vec::with_capacity(8 + 8 * blobs.len() + json.len());
    head.extend((json.len() as u32).to_le_bytes());
    head.extend((blobs.len() as u32).to_le_bytes());
    blobs.iter().for_each(|b| head.extend((b.as_ref().len() as u64).to_le_bytes()));
    head.extend(json);
    to.write_all(&head)?;
    blobs.iter().try_for_each(|b| to.write_all(b.as_ref()))?;
    to.flush()
}

/// The next frame; `None` when the other side has closed the connection.
pub fn read_frame<M: DeserializeOwned>(from: &mut impl Read) -> io::Result<Option<(M, Vec<Vec<u8>>)>> {
    let mut head = [0; 8];
    match from.read(&mut head[..1])? {
        0 => return Ok(None),
        _ => from.read_exact(&mut head[1..])?,
    }
    let word = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().expect("four bytes"));
    let (json, blobs) = (word(0), word(4));
    if json > MAX_JSON || blobs > MAX_BLOBS {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a frame"));
    }
    let mut lengths = vec![0; 8 * blobs as usize];
    from.read_exact(&mut lengths)?;
    let bytes = |from: &mut dyn Read, n: u64| {
        let mut out = Vec::new();
        // grows as data arrives, whatever the length claims
        (from.take(n).read_to_end(&mut out)? as u64 == n)
            .then_some(out)
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))
    };
    let message = serde_json::from_slice(&bytes(from, json.into())?)?;
    let blobs =
        lengths.as_chunks::<8>().0.iter().map(|n| bytes(from, u64::from_le_bytes(*n))).collect::<io::Result<_>>()?;
    Ok(Some((message, blobs)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_keep_their_order_and_end_cleanly() {
        let mut wire = Vec::new();
        write_frame(&mut wire, &ToRank::Read { value: 7 }, &[] as &[Vec<u8>]).unwrap();
        write_frame(&mut wire, &ToPeer::Data { value: 1 << 40 }, &[vec![1, 2, 3], vec![]]).unwrap();
        let mut from = wire.as_slice();
        let (first, blobs) = read_frame::<ToRank>(&mut from).unwrap().unwrap();
        assert!(matches!(first, ToRank::Read { value: 7 }) && blobs.is_empty());
        let (second, blobs) = read_frame::<ToPeer>(&mut from).unwrap().unwrap();
        assert!(matches!(second, ToPeer::Data { value } if value == 1 << 40));
        assert_eq!(blobs, [vec![1, 2, 3], vec![]]);
        assert!(read_frame::<ToPeer>(&mut from).unwrap().is_none());
        // cut anywhere, it is an error and not an end
        for cut in 1..wire.len() {
            let mut from = &wire[..cut];
            let end = std::iter::from_fn(|| read_frame::<serde_json::Value>(&mut from).transpose()).last().unwrap();
            assert!(end.is_err() || from.is_empty(), "cut at {cut}");
        }
        assert!(read_frame::<ToRank>(&mut [0xff; 64].as_slice()).is_err());
    }

    #[test]
    fn steps_arrive_as_they_were() {
        let own = |base| HostInput::Own(InputContent { base, copies: Vec::new() });
        let step = Lowered {
            rows: vec![],
            entry: 1,
            transfers: vec![openinfer_core::engine::plan::Transfer {
                req: 4,
                producer: 0,
                packed: 1,
                offset: 7,
                rows: 3,
                save: false,
            }],
            bindings: Bindings { t: Some(3), b: Some(1), p: None },
            inputs: vec![
                ("oi.token_ids".into(), HostInput::I32(vec![1, -2, i32::MAX])),
                ("oi.sample.seed".into(), HostInput::I64(vec![i64::MIN])),
                ("a".into(), own(Base::Byte(7))),
                ("oi.sample.temperature".into(), HostInput::F32(vec![0.5])),
                ("b".into(), own(Base::Bytes(vec![1, 2, 3]))),
                ("empty".into(), HostInput::I32(Vec::new())),
            ],
        };
        let (message, blobs) = ToPeer::step(4, 2, &step);
        let mut wire = Vec::new();
        write_frame(&mut wire, &message, &blobs).unwrap();
        let Some((ToPeer::Step { part: 4, seq: 2, entry, transfers, bindings, inputs, .. }, blobs)) =
            read_frame(&mut wire.as_slice()).unwrap()
        else {
            panic!("another message")
        };
        let mut truncated = blobs.clone();
        truncated[0].pop();
        assert!(read_step(entry, transfers.clone(), bindings, inputs.clone(), truncated).is_err());
        assert_eq!(read_step(entry, transfers.clone(), bindings, inputs.clone(), blobs).unwrap(), step);
        assert!(read_step(entry, transfers, bindings, inputs, Vec::new()).is_err());
    }

    #[test]
    fn any_logprob_arrives() {
        let top = vec![("a".into(), vec![97], f32::NEG_INFINITY), ("b".into(), vec![98], -0.5)];
        let sent = TokenLogprob { text: "b".into(), bytes: vec![98], logprob: f32::NEG_INFINITY, top, offset: 3 };
        let mut wire = Vec::new();
        let logprobs = vec![sent.clone().into()];
        let delta = FromRank::Delta { id: 1, content: "b".into(), reasoning: String::new(), logprobs };
        write_frame(&mut wire, &delta, &[] as &[Vec<u8>]).unwrap();
        let Some((FromRank::Delta { mut logprobs, .. }, _)) = read_frame(&mut wire.as_slice()).unwrap() else {
            panic!("another message")
        };
        assert_eq!(TokenLogprob::from(logprobs.remove(0)), sent);
    }
}
