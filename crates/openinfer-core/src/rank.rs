//! What the computations placed on one rank share: its device, one stream, and the values that
//! pass between them.
//!
//! Everything lives on the rank's device thread and runs on one stream, in the order it is
//! submitted. So a value a stage has filled can be read by whatever is submitted next, without
//! waiting; and two computations on one rank take turns ([`Rank::run_stages`] runs one batch per
//! stage). Keeping them from holding each other up takes different ranks.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::rc::Rc;

use crate::device::{ArenaError, BackendError, DeviceArena, HostArena, Stream};
use crate::engine::{EngineError, HostTensor};
use crate::stage::{CallValue, PreparedCall, StageRunner, ValueRows};
use crate::values::{PoolId, SharedValues, ValueId, ValueInfo, Values, UNIT};
use openinfer_api::memory::{HostRegion, MemTag};

pub struct Rank {
    device: u32,
    /// Made at first use, once the device is selected.
    stream: OnceCell<Rc<Stream>>,
    values: SharedValues,
    stages: RefCell<Vec<StageRunner>>,
    imports: RefCell<Imports>,
}

/// Values on their way from host memory.
#[derive(Default)]
struct Imports {
    pool: Option<PoolId>,
    /// Arrived, not uploaded yet.
    waiting: VecDeque<(ValueId, Vec<u8>)>,
    /// Pinned memory for copies of values to and from the host, which are waited for.
    staging: Option<HostRegion>,
}

/// What a waiter is after next: a call that can run, as all it reads is computed, or, when nothing is left to
/// compute, everything it waits for.
struct Target {
    /// What the call makes, and what has to be here for that, or for the waiter.
    makes: Vec<ValueId>,
    reads: Vec<ValueId>,
    /// These and all that the waiter will need after.
    needs: Vec<ValueId>,
}

/// At least `bytes` bytes of the staging memory, which grows as needed.
fn staging(region: &mut Option<HostRegion>, bytes: u64) -> Result<&HostRegion, EngineError> {
    if region.as_ref().is_none_or(|r| r.len() < bytes) {
        let err = |e: ArenaError| EngineError::Device(e.to_string());
        let bytes = bytes.next_power_of_two().max(1 << 20);
        *region = None;
        *region = Some(HostArena::reserve(bytes + 4096).map_err(err)?.carve(bytes, MemTag::Staging).map_err(err)?);
    }
    Ok(region.as_ref().expect("just made"))
}

impl Rank {
    pub fn new(device: u32) -> Self {
        Self {
            device,
            stream: OnceCell::new(),
            values: Values::shared(),
            stages: RefCell::default(),
            imports: RefCell::default(),
        }
    }

    pub fn device(&self) -> u32 {
        self.device
    }

    /// The stream everything on the rank runs on. The device must be selected.
    pub fn stream(&self) -> Result<Rc<Stream>, BackendError> {
        if let Some(s) = self.stream.get() {
            return Ok(s.clone());
        }
        let stream = Rc::new(Stream::new(self.device)?);
        Ok(self.stream.get_or_init(|| stream).clone())
    }

    pub fn values(&self) -> &SharedValues {
        &self.values
    }

    /// Add a stage built on this rank ([`crate::stage::build_stage`]); returns its number.
    pub fn add_stage(&self, stage: StageRunner) -> usize {
        let mut stages = self.stages.borrow_mut();
        stages.push(stage);
        stages.len() - 1
    }

    /// Call stage `stage` with `inputs`. Returns its outputs at once, by name, each held for the
    /// caller; [`Self::run_stages`] computes them. The error says what is wrong with the inputs.
    pub fn call(
        &self,
        stage: usize,
        inputs: BTreeMap<String, impl Into<CallValue>>,
    ) -> Result<Vec<(String, ValueId)>, EngineError> {
        let signature = self.stages.borrow()[stage].signature().clone();
        let inputs = inputs.into_iter().map(|(name, v)| (name, v.into())).collect();
        let call = signature.prepare(inputs).map_err(EngineError::Request)?;
        self.stages.borrow()[stage].check_room(&self.values.borrow(), &call).map_err(EngineError::Request)?;
        let ids = self.enqueue(stage, call);
        Ok(signature.output_names().map(str::to_owned).zip(ids).collect())
    }

    /// Rows of a value here, to call a stage with.
    pub fn rows(&self, id: ValueId, first: u32, rows: u32) -> Result<CallValue, EngineError> {
        let values = self.values.borrow();
        let info = values.info(id).map_err(|e| EngineError::Request(e.to_string()))?.clone();
        Ok(CallValue::Rows(ValueRows { value: id.0, info, first, rows }))
    }

    /// [`Self::call`] with inputs that are checked already, also for whether they can all be here at once.
    pub fn enqueue(&self, stage: usize, call: PreparedCall) -> Vec<ValueId> {
        self.stages.borrow_mut()[stage].enqueue(&mut self.values.borrow_mut(), call)
    }

    /// Make room of `bytes` for values that other ranks computed. The device must be selected.
    pub fn accept_imports(&self, bytes: u64) -> Result<(), ArenaError> {
        let units = bytes.div_ceil(UNIT);
        let arena = DeviceArena::with_capacity(self.device, units * UNIT + 4096)?;
        let pool = self.values.borrow_mut().add_pool(arena.carve(units * UNIT, MemTag::Encoder)?);
        self.imports.borrow_mut().pool = Some(pool);
        Ok(())
    }

    /// Hold a value of another rank. The flag: it is not here nor on its way, so its data has to be
    /// fetched and given to [`Self::import`]. `None`: this rank takes no imports.
    pub fn open_import(&self, info: ValueInfo) -> Option<(ValueId, bool)> {
        let pool = self.imports.borrow().pool?;
        Some(self.values.borrow_mut().open(pool, info))
    }

    /// Whether [`Self::accept_imports`] was called.
    pub fn takes_imports(&self) -> bool {
        self.imports.borrow().pool.is_some()
    }

    /// The data of a value [`Self::open_import`] found new. [`Self::run_imports`] uploads it.
    pub fn import(&self, id: ValueId, bytes: Vec<u8>) {
        self.imports.borrow_mut().waiting.push_back((id, bytes));
    }

    /// Whether data waits in host memory for room.
    pub fn waits_to_import(&self) -> bool {
        !self.imports.borrow().waiting.is_empty()
    }

    /// Upload the data that waits in host memory, as far as there is room for it: values that
    /// arrived from other ranks, and ones that were moved out of the way. Returns whether any was.
    pub fn run_imports(&self) -> Result<bool, EngineError> {
        let device_err = |e: BackendError| EngineError::Device(e.to_string());
        let mut imports = self.imports.borrow_mut();
        let Imports { waiting, staging: region, .. } = &mut *imports;
        let mut values = self.values.borrow_mut();
        let mut later = VecDeque::new();
        let mut ran = false;
        while let Some((id, bytes)) = waiting.pop_front() {
            let len = bytes.len() as u64;
            if !values.is_held(id) {
                // whoever wanted it is gone
                values.drop_unfilled(id);
                continue;
            }
            if values.info(id).expect("held").bytes != len {
                return Err(EngineError::Device(format!("{len} bytes arrived for a value of another size")));
            }
            if !values.allocate(&[id]) {
                // of one pool, nothing overtakes it but smaller ones
                later.push_back((id, bytes));
                continue;
            }
            if len > 0 {
                let stream = self.stream().map_err(device_err)?;
                let host = staging(region, len)?;
                // SAFETY: the last copy was waited for, so nothing uses the staging memory
                unsafe { host.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes) };
                let mut at = host.as_ptr() as u64;
                for (ptr, n) in values.segments(id, 0..len).expect("held") {
                    // SAFETY: the value's memory is its own; the copies are waited for below
                    unsafe { stream.copy_async(ptr, at, n).map_err(device_err)? };
                    at += n;
                }
                stream.synchronize().map_err(device_err)?;
            }
            values.fill(id);
            ran = true;
        }
        *waiting = later;
        Ok(ran)
    }

    /// What to get done next, of what can be done here, so that all of `ids` get ready. `None`: the rest is on
    /// its way from another rank.
    fn target(&self, values: &Values, ids: &[ValueId]) -> Option<Target> {
        let (stages, imports) = (self.stages.borrow(), self.imports.borrow());
        let parked: HashSet<ValueId> = imports.waiting.iter().map(|w| w.0).collect();
        let computed = |id: ValueId| parked.contains(&id) || values.is_ready(id).unwrap_or(true);
        // calls whose inputs are not computed either, back to the first that can run
        let (mut call, mut needs, mut seen) = (None, Vec::new(), HashSet::new());
        let mut open: Vec<ValueId> = ids.iter().rev().copied().collect();
        while let Some(id) = open.pop() {
            if !seen.insert(id) {
                continue;
            }
            needs.push(id);
            if computed(id) {
                continue;
            }
            let Some((makes, reads)) = stages.iter().find_map(|s| s.maker(id)) else { continue };
            open.extend(reads.iter().rev());
            if call.is_none() && reads.iter().all(|&r| computed(r)) {
                call = Some((makes, reads));
            }
        }
        let (makes, reads) = match call {
            Some(call) => call,
            None if ids.iter().all(|&id| computed(id)) => (Vec::new(), ids.to_vec()),
            None => return None,
        };
        Some(Target { makes, reads, needs })
    }

    /// Get pools going again that are full of values held for later, when those who need more wait
    /// for each other. `waiters`: what each waits for all of, the one that goes first first; ones
    /// that have everything must have pinned it. Returns whether anything changed.
    ///
    /// Each waiter is after one thing at a time ([`Target`]), all of whose values have to be here together. A pool
    /// where something did not fit, and that no running request will free, goes to the first waiter that is after
    /// something in it: values held by others, and by itself for later, move to host memory, and come back when
    /// there is room again. But never what it or a waiter ahead of it is after, so the first one gets that done.
    /// What is computed stays computed, here or in host memory: it has one thing less to do each time, and is
    /// done in the end, and then the next is first.
    pub fn unstick(&self, waiters: &[Vec<ValueId>]) -> Result<bool, EngineError> {
        let mut blocked = self.values.borrow_mut().take_blocked();
        let mut plan = Vec::new();
        {
            let values = self.values.borrow();
            blocked.retain(|&pool| !values.has_pins(pool));
            let (mut must, mut later) = (Vec::new(), Vec::new());
            for ids in waiters {
                if blocked.is_empty() {
                    break;
                }
                let Some(target) = self.target(&values, ids) else { continue };
                must.extend(target.makes.iter().chain(&target.reads));
                later.extend(target.needs);
                blocked.retain(|&pool| {
                    let here =
                        |id: &&ValueId| values.pool_of(**id) == Some(pool) && !values.is_ready(**id).unwrap_or(true);
                    let missing: BTreeSet<ValueId> =
                        target.makes.iter().chain(&target.reads).filter(here).copied().collect();
                    if missing.is_empty() {
                        return true;
                    }
                    let missing = Vec::from_iter(missing);
                    // what will be needed after it stays too, if it can
                    let all: Vec<ValueId> = must.iter().chain(&later).copied().collect();
                    let moved = values.to_move(pool, &missing, &all).or_else(|| values.to_move(pool, &missing, &must));
                    let Some(moved) = moved else { return true };
                    plan.push((pool, missing, moved));
                    false
                });
            }
        }
        let mut changed = false;
        for (pool, missing, moved) in plan {
            self.stages.borrow_mut().iter_mut().for_each(|s| s.promote(&missing));
            changed |= self.values.borrow_mut().reserve(pool, missing) || !moved.is_empty();
            for id in moved {
                let data = self.read(id)?.expect("ready");
                self.values.borrow_mut().unfill(id);
                self.import(id, data.bytes);
            }
        }
        Ok(changed)
    }

    /// Run one batch of each stage that has calls waiting and room for their outputs. Returns
    /// whether anything ran. After an error the rank's device state is unknown.
    pub fn run_stages(&self) -> Result<bool, EngineError> {
        let mut ran = false;
        for stage in self.stages.borrow_mut().iter_mut() {
            ran |= stage.step(&mut self.values.borrow_mut())?;
        }
        Ok(ran)
    }

    /// Calls no batch has taken yet, over all stages.
    pub fn waiting_calls(&self) -> usize {
        self.stages.borrow().iter().map(StageRunner::waiting).sum()
    }

    /// A value as a tensor on the host; `None` while it is not computed, or on its way.
    pub fn read(&self, id: ValueId) -> Result<Option<HostTensor>, EngineError> {
        let device_err = |e: BackendError| EngineError::Device(e.to_string());
        let values = self.values.borrow();
        let no_value = |e: crate::values::NoValue| EngineError::Request(e.to_string());
        let info = values.info(id).map_err(no_value)?;
        if !values.is_ready(id).map_err(no_value)? {
            let imports = self.imports.borrow();
            let parked = imports.waiting.iter().find(|w| w.0 == id);
            let tensor = |(_, bytes): &(_, Vec<u8>)| HostTensor {
                shape: info.shape.clone(),
                dtype: info.dtype,
                bytes: bytes.clone(),
            };
            return Ok(parked.map(tensor));
        }
        let mut bytes = vec![0; info.bytes as usize];
        if info.bytes > 0 {
            let stream = self.stream().map_err(device_err)?;
            let mut imports = self.imports.borrow_mut();
            let host = staging(&mut imports.staging, info.bytes)?;
            let mut at = host.as_ptr() as u64;
            for (ptr, len) in values.segments(id, 0..info.bytes).map_err(no_value)? {
                // SAFETY: the value is ready and borrowed; the copies are waited for below
                unsafe { stream.copy_async(at, ptr, len).map_err(device_err)? };
                at += len;
            }
            stream.synchronize().map_err(device_err)?;
            // SAFETY: the copies are done and nothing else uses the region
            bytes.copy_from_slice(unsafe { &host.as_slice()[..info.bytes as usize] });
        }
        Ok(Some(HostTensor { shape: info.shape.clone(), dtype: info.dtype, bytes }))
    }
}
