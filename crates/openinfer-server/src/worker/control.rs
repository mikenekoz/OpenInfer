//! Per-replica input registration and the manual (local) engine driver.
use super::*;
use openinfer_core::engine::{inputs::RequestInputs, lower::RowSpec, Output};

pub(super) struct Manual {
    pub engine: Engine<ExecutorDevice>,
    pub now: u64,
    pub ids: HashMap<u64, u64>,
    cancelled: Vec<Value>,
}
impl Manual {
    pub fn new(engine: Engine<ExecutorDevice>) -> Self {
        Self { engine, now: 0, ids: HashMap::new(), cancelled: vec![] }
    }

    fn event(&mut self, o: Output) -> Value {
        let id = self.ids[&o.req];
        if o.finish.is_some() {
            self.ids.remove(&o.req);
        }
        // Keep infinities (impossible tokens) intact across JSON.
        let p = o
            .logprobs
            .map(|p| (p.logprob.to_bits(), p.top.into_iter().map(|(t, v)| (t, v.to_bits())).collect::<Vec<_>>()));
        json!([id, o.token, o.finish.map(|f| format!("{f:?}").to_lowercase()), p])
    }
    fn cancel(&mut self, request: u64) -> Result<Value, String> {
        let id = *self.ids.iter().find(|(_, r)| **r == request).ok_or("unknown request")?.0;
        self.now += 1;
        let o = self.engine.cancel(id, self.now).map_err(|e| e.to_string())?;
        let event = self.event(o);
        self.cancelled.push(event);
        Ok(Value::Null)
    }
}
impl Part {
    pub(super) fn engine_mut(&mut self) -> Option<&mut Engine<ExecutorDevice>> {
        match self {
            Self::Manual(m) => Some(&mut m.engine),
            Self::Engine(e) => Some(e.engine_mut()),
            _ => None,
        }
    }
    fn device(&self) -> Result<&ExecutorDevice, String> {
        match self {
            Self::Manual(m) => Ok(m.engine.device()),
            Self::Follower(f) => Ok(f.device()),
            _ => Err("not a local engine".into()),
        }
    }
}

pub(super) fn report_info(r: &BuildReport) -> Value {
    let groups = r.cache_groups.iter().map(|(n, b, u)| (n, json!({"bytes":b,"units":u}))).collect::<BTreeMap<_, _>>();
    json!({"weight_bytes":r.weight_bytes,"input_bytes":r.input_bytes,"activation_bytes":r.activation_bytes,
        "retained_bytes":r.retained_bytes,"comm_bytes":r.comm_bytes,"buckets":r.buckets,"cache_groups":groups,
        "load_report":{"bytes":r.load.bytes,"unused":r.load.unused}})
}

pub(super) struct Registered {
    pub part: usize,
    pub inputs: RequestInputs,
    pub pinned: bool,
}
#[derive(Clone, Copy)]
pub(super) struct Step {
    seq: u64,
    t: u32,
    b: usize,
}
impl Step {
    pub fn new(seq: u64, rows: &[RowSpec]) -> Self {
        Self { seq, t: rows.iter().map(|r| r.len).sum(), b: rows.len() }
    }
}
struct Pin {
    part: usize,
    id: u64,
    left: usize,
    ok: bool,
}
struct Turn {
    id: u64,
    left: usize,
    answer: Value,
}

pub(super) struct Coord {
    pub members: Vec<Vec<usize>>,
    pub manual: bool,
    pub inputs: BTreeMap<u64, Registered>,
    pub requests: HashMap<u64, usize>,
    pub steps: Vec<Rc<Cell<Option<Step>>>>,
    reports: Vec<Value>,
    sequences: HashMap<Vec<usize>, Rc<Cell<u64>>>,
    turns: HashMap<u64, Turn>,
    pin: Option<Pin>,
    pub pin_needed: bool,
    last_pin: Option<u64>,
}

impl Coord {
    pub fn new(spec: &ProgramSpec, me: usize, reports: Vec<Value>) -> Self {
        let members =
            spec.parts.iter().map(|p| p.replica_of(me).map(|(r, _)| r.to_vec()).unwrap_or_default()).collect();
        Self {
            members,
            manual: spec.manual,
            requests: HashMap::new(),
            inputs: BTreeMap::new(),
            sequences: HashMap::new(),
            steps: (0..reports.len()).map(|_| Rc::default()).collect(),
            reports,
            turns: HashMap::new(),
            pin: None,
            pin_needed: false,
            last_pin: None,
        }
    }
    // Intersecting multi-rank replicas have identical ordered membership.
    pub fn sequence(&mut self, part: usize) -> &Rc<Cell<u64>> {
        self.sequences.entry(self.members[part].clone()).or_default()
    }
    pub fn receive(&mut self, peer: usize, part: usize, seq: u64) -> Result<(), String> {
        if self.members[part].first() != Some(&peer) || seq != self.sequence(part).get() + 1 {
            return Err(format!("unexpected step {seq} for part {part} from rank {peer}"));
        }
        self.sequence(part).set(seq);
        Ok(())
    }
}

impl Worker {
    pub(super) fn broadcast(&self, part: usize, message: ToPeer) {
        for &peer in &self.coord.members[part][1..] {
            self.tell(peer, message.clone(), vec![]);
        }
    }
    pub(super) fn reply(&self, id: u64, result: Result<Value, String>, blobs: Blobs) {
        self.out.send((FromRank::Reply { id, result }, blobs)).ok();
    }

    fn info(&self, part: usize) -> Result<Value, String> {
        let mut v = self.coord.reports[part].clone();
        if matches!(&self.parts[part], Part::Group(_) | Part::Stage(_)) {
            return Ok(v);
        }
        let dev = self.parts[part].device()?;
        let stats = dev.stats();
        v["graph_steps"] = json!(stats.graph_steps);
        v["eager_steps"] = json!(stats.eager_steps);
        if let Part::Manual(m) = &self.parts[part] {
            v["pending"] = json!(m.engine.pending());
            let s = m.engine.stats();
            v["checkpoints_requested"] = json!(s.checkpoints_requested);
            v["checkpoints_reserved"] = json!(s.checkpoints_reserved);
            v["checkpoints_dropped"] = json!(s.checkpoints_dropped);
            v["checkpoints_evicted_probation"] = json!(s.checkpoints_evicted_probation);
            v["checkpoints_evicted_protected"] = json!(s.checkpoints_evicted_protected);
            v["checkpoint_tokens_lost"] = json!(s.checkpoint_tokens_lost);
        }
        if let (Some(s), Some((entry, t, b, graph))) = (self.coord.steps[part].get(), dev.last_step) {
            v["seq"] = json!(s.seq);
            v["entry"] = json!(entry);
            v["valid_t"] = json!(s.t);
            v["valid_b"] = json!(s.b);
            v["bucket_t"] = json!(t);
            v["bucket_b"] = json!(b);
            v["used_graph"] = json!(graph);
        }
        Ok(v)
    }

    fn register(
        &mut self,
        part: usize,
        request: u64,
        len: usize,
        inputs: Vec<(String, WireInput)>,
        mut blobs: Blobs,
    ) -> Result<Value, String> {
        blobs.reverse();
        let (given, held) = self.decode_inputs(request, inputs, &mut blobs)?;
        let defs = self.parts[part].device()?.model_inputs();
        let inputs = RequestInputs::new(defs, given, len, &self.rank.values().borrow()).and_then(|inputs| {
            self.rank.values().borrow().fit_together(&inputs.held().collect::<Vec<_>>(), &[]).map_err(
                |(have, need)| format!("rank {}: values need {need} bytes but the pool has {have}", self.me),
            )?;
            Ok(inputs)
        });
        if let Ok(v) = &inputs {
            for x in v.held() {
                self.hold(x);
            }
        }
        for x in held.into_values() {
            self.release(x);
        }
        let inputs = inputs?;
        let result = json!(inputs.summary(defs));
        self.coord.inputs.insert(request, Registered { part, inputs, pinned: false });
        Ok(result)
    }

    fn unpin(&mut self, id: u64, drop: bool) {
        if let Some(r) = self.coord.inputs.get_mut(&id) {
            if r.pinned {
                for v in r.inputs.held() {
                    self.rank.values().borrow_mut().unpin(v);
                }
                r.pinned = false;
            }
        }
        if drop {
            if let Some(r) = self.coord.inputs.remove(&id) {
                for v in r.inputs.held() {
                    self.release(v);
                }
            }
        }
    }
    pub(super) fn control(&mut self, id: u64, op: Control, blobs: Blobs) -> Result<(), String> {
        let mut data = vec![];
        let answer = match op {
            Control::Register { part, request, len, inputs } => self.register(part, request, len, inputs, blobs),
            Control::ReleaseInputs { request } => {
                self.unpin(request, true);
                Ok(Value::Null)
            }
            Control::Ready { value } => self
                .known(value)
                .and_then(|v| self.rank.values().borrow().is_ready(v).map(|b| json!(b)).map_err(|e| e.to_string())),
            Control::Advance { part } => return self.advance(part, id),
            Control::CancelLocal { part, request } => {
                let Part::Manual(m) = &mut self.parts[part] else { return Err("not a leader".into()) };
                let result = m.cancel(request);
                if result.is_ok() {
                    self.broadcast(part, ToPeer::DropInputs { id: request });
                }
                result
            }
            Control::Info { part } => self.info(part),
            Control::Trace { part, stop } => {
                let Some(engine) = self.parts[part].engine_mut() else {
                    return Err("expected an engine leader".into());
                };
                match engine.trace_status() {
                    None if stop => Err("this engine has no capture".into()),
                    None => Ok(Value::Null),
                    Some(s) if stop => engine.disarm(s.id).map(|_| Value::Null).map_err(|e| e.to_string()),
                    Some(s) => {
                        let mut v =
                            json!({"path":s.path.to_string_lossy(),"state":format!("{:?}",s.state).to_lowercase()});
                        match s.result {
                            Some(Ok(r)) => {
                                v["events"] = json!(r.events);
                                v["dropped"] = json!(r.dropped);
                                v["truncated"] = json!(r.truncated);
                                v["bytes"] = json!(r.bytes);
                            }
                            Some(Err(e)) => v["error"] = json!(e.to_string()),
                            None => {}
                        }
                        Ok(v)
                    }
                }
            }
            Control::LastOutputs { part, seq } => {
                if self.coord.steps[part].get().map(|s| s.seq) != Some(seq) {
                    Err("stale step".into())
                } else {
                    let mut meta = vec![];
                    for (name, t) in self.parts[part].device()?.last_outputs() {
                        meta.push((name, &t.shape, t.dtype.name()));
                        data.push(t.bytes.clone());
                    }
                    Ok(json!(meta))
                }
            }
        };
        self.reply(id, answer, data);
        Ok(())
    }

    // Never wait on a peer from this thread. It is the only one receiving
    // StepDone, value imports, registration and group preparation messages.
    fn advance(&mut self, part: usize, id: u64) -> Result<(), String> {
        let Part::Manual(m) = &mut self.parts[part] else { return Err("not a leader".into()) };
        self.coord.steps[part].set(None);
        m.now += 1;
        let mut events = std::mem::take(&mut m.cancelled);
        let mut ended = vec![];
        for o in m.engine.step(m.now).map_err(|e| e.to_string())? {
            if o.finish.is_some() {
                ended.push(m.ids[&o.req]);
            }
            events.push(m.event(o));
        }
        if m.engine.pending() > 0 && m.engine.stalled_steps() >= 2 {
            self.reply(id, Err("no pending request can advance within the cache budget".into()), vec![]);
            return Ok(());
        }
        for id in ended {
            self.broadcast(part, ToPeer::DropInputs { id });
        }
        let seq = self.coord.steps[part].get().map(|s| s.seq);
        let answer = json!({"seq":seq,"events":events});
        let left = self.coord.members[part].len() - 1;
        match seq {
            Some(seq) if left > 0 => {
                self.coord.turns.insert(seq, Turn { id, left, answer });
            }
            _ => self.reply(id, Ok(answer), vec![]),
        }
        Ok(())
    }

    pub(super) fn progress_pin(&mut self) -> Result<(), String> {
        if self.coord.pin.is_some() {
            return Ok(());
        }
        let mut candidates = Vec::new();
        for (p, part) in self.parts.iter_mut().enumerate() {
            if let Some(e) = part.engine_mut() {
                candidates.extend(e.waiting_group().map(|(id, _)| (id, p)));
            }
        }
        self.coord.pin_needed = !candidates.is_empty();
        // Cycle past a blocked request so another ready one may be admitted.
        let Some((id, part)) = candidates.into_iter().min_by_key(|(i, _)| (Some(*i) <= self.coord.last_pin, *i)) else {
            return Ok(());
        };
        self.coord.last_pin = Some(id);
        let left = self.coord.members[part].len() - 1;
        if left == 0 {
            self.admit(part, id);
        } else {
            self.coord.pin = Some(Pin { part, id, left, ok: true });
            self.broadcast(part, ToPeer::Pin { part, id });
        }
        Ok(())
    }

    fn admit(&mut self, part: usize, id: u64) -> bool {
        match &mut self.parts[part] {
            Part::Manual(m) => {
                m.now += 1;
                m.engine.admit_group(id, m.now)
            }
            Part::Engine(e) => e.admit_group(id),
            _ => false,
        }
    }
    pub(super) fn peer_control(&mut self, peer: usize, message: ToPeer) -> Result<(), String> {
        match message {
            ToPeer::Pin { id, part } => {
                let mut ok = false;
                if let Some(r) = self.coord.inputs.get_mut(&id) {
                    if r.part != part || r.pinned {
                        return Err("invalid input pin".into());
                    }
                    ok = r
                        .inputs
                        .resolve(self.parts[part].device()?.model_inputs(), &mut self.rank.values().borrow_mut());
                    r.pinned = ok;
                }
                self.tell(peer, ToPeer::Pinned { id, ok }, vec![]);
            }
            ToPeer::Pinned { id, ok } => {
                let pin = self.coord.pin.as_mut().filter(|p| p.id == id).ok_or("unexpected pin response")?;
                pin.left -= 1;
                pin.ok &= ok;
                if pin.left == 0 {
                    let pin = self.coord.pin.take().unwrap();
                    if !pin.ok || !self.admit(pin.part, id) {
                        self.broadcast(pin.part, ToPeer::Unpin { id });
                    }
                }
            }
            ToPeer::Unpin { id } => self.unpin(id, false),
            ToPeer::DropInputs { id } => self.unpin(id, true),
            ToPeer::StepDone { seq } => {
                let turn = self.coord.turns.get_mut(&seq).ok_or("unexpected step acknowledgement")?;
                turn.left -= 1;
                if turn.left == 0 {
                    let turn = self.coord.turns.remove(&seq).unwrap();
                    self.reply(turn.id, Ok(turn.answer), vec![]);
                }
            }
            _ => return Err("unexpected control message".into()),
        }
        Ok(())
    }
}
