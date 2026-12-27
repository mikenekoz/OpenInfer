//! A member of a multi-rank stage. No member may independently remove, promote or
//! execute a call, even when all its outputs were already in the local value pool.

use super::*;
use crate::values::SharedValues;

pub fn identify(calls: &mut [PreparedCall], groups: &[u8]) -> Result<(), String> {
    let first = calls.first().ok_or("no stage ranks")?;
    let mut key = Sha256::new_with_prefix(b"openinfer.stage.group.v1");
    key.update(groups);
    for call in calls.iter() {
        if call.items != first.items
            || call.outputs.len() != first.outputs.len()
            || call.outputs.iter().zip(&first.outputs).any(|(a, b)| a.shape != b.shape || a.dtype != b.dtype)
        {
            return Err("stage ranks disagree about items or output shapes".into());
        }
        for output in &call.outputs {
            key.update(output.digest);
        }
    }
    for (pos, call) in calls.iter_mut().enumerate() {
        for (n, out) in call.outputs.iter_mut().enumerate() {
            out.digest = key.clone().chain_update(pos.to_le_bytes()).chain_update(n.to_le_bytes()).finalize().into();
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Proposal {
    Ready,
    NotReady,
    NoRoom,
}

pub struct GroupStage {
    runner: StageRunner,
    values: SharedValues,
    waiting: BTreeMap<u64, Call>,
    prepared: Vec<(u64, Call)>,
}

impl GroupStage {
    pub fn new(runner: StageRunner, values: SharedValues) -> Self {
        Self { runner, values, waiting: BTreeMap::new(), prepared: vec![] }
    }

    pub fn register(&mut self, id: u64, call: PreparedCall) -> (Vec<ValueId>, bool) {
        let mut values = self.values.borrow_mut();
        let mut fill = Vec::new();
        let outputs = call
            .outputs
            .into_iter()
            .enumerate()
            .map(|(i, info)| {
                let (value, new) = values.open(self.runner.pool, info);
                if new {
                    fill.push((i, value))
                }
                value
            })
            .collect();
        let needed = !fill.is_empty();
        let call = Call { items: call.items, inputs: call.inputs, fill };
        for value in call.reads() {
            values.hold(value).expect("input held");
        }
        self.waiting.insert(id, call);
        (outputs, needed)
    }

    pub fn discard(&mut self, id: u64) {
        let call = self.waiting.remove(&id).expect("registered");
        let mut values = self.values.borrow_mut();
        values.group_reserve(self.runner.pool, vec![]);
        for &(_, out) in &call.fill {
            values.drop_unfilled(out);
        }
        call.release(&mut values);
    }

    pub fn waiters(&self) -> impl Iterator<Item = (u64, Vec<ValueId>)> + '_ {
        self.waiting.iter().map(|(&id, c)| (id, c.reads().collect()))
    }

    /// The leader proposes a prefix of ready calls. Membership (not local queue
    /// positions) is sent to the peers. They can veto the batch but never edit it.
    pub fn batch(&self, ids: &[u64], limit: usize) -> Vec<u64> {
        let mut total = 0;
        let mut batch = vec![];
        let values = self.values.borrow();
        for &id in ids {
            let call = &self.waiting[&id];
            if !batch.is_empty() && call.reads().any(|input| !values.is_ready(input).expect("held")) {
                break;
            }
            let n = call.items;
            if batch.len() >= limit.min(self.runner.spec.max_calls as usize)
                || total + n > i64::from(self.runner.spec.max_items)
                || self.runner.signature.check_items(total + n, batch.len() as i64 + 1).is_err()
            {
                break;
            }
            batch.push(id);
            total += n;
        }
        batch
    }

    pub fn prepare(&mut self, ids: &[u64]) -> (Proposal, bool) {
        let mut values = self.values.borrow_mut();
        let missing: Vec<_> = ids.iter().flat_map(|i| self.waiting[i].fill.iter().map(|&(_, id)| id)).collect();
        let wanted = missing.iter().any(|&id| values.is_held(id));
        if !wanted {
            for &out in &missing {
                values.detach(out);
            }
        }
        let inputs: Vec<_> = ids.iter().flat_map(|i| self.waiting[i].reads()).collect();
        if inputs.iter().any(|&id| !values.is_ready(id).expect("held")) {
            return (Proposal::NotReady, wanted);
        }
        if !values.allocate(&missing) {
            return (Proposal::NoRoom, wanted);
        }
        for id in inputs {
            values.pin(id);
        }
        for &id in ids {
            self.prepared.push((id, self.waiting.remove(&id).expect("registered")));
        }
        (Proposal::Ready, wanted)
    }

    pub fn abort(&mut self) {
        let mut values = self.values.borrow_mut();
        for (id, call) in self.prepared.drain(..) {
            for input in call.reads() {
                values.unpin(input);
            }
            for &(_, out) in &call.fill {
                values.unallocate(&[out]);
            }
            self.waiting.insert(id, call);
        }
    }

    /// Reserve space only for the leader's retry. An unrelated local waiter
    /// cannot reorder the next collective on this pool.
    pub fn make_room(&self, rank: &Rank, id: u64) -> Result<(), String> {
        let call = &self.waiting[&id];
        let missing: Vec<_> = call.fill.iter().map(|&(_, id)| id).collect();
        let keep: Vec<_> = call.reads().collect();
        if missing.is_empty() {
            return Ok(());
        }
        let pool = self.runner.pool;
        let moved = {
            let mut v = self.values.borrow_mut();
            let moved = v.to_move(pool, &missing, &keep);
            v.group_reserve(pool, missing);
            moved
        };
        let Some(moved) = moved else { return Ok(()) }; // still pinned
        for value in moved {
            let data = rank.read(value).map_err(|e| e.to_string())?.ok_or("missing stage output")?;
            self.values.borrow_mut().unfill(value);
            rank.import(value, data.bytes);
        }
        Ok(())
    }

    pub fn commit(&mut self) -> Result<(), String> {
        let items = self.prepared.iter().map(|(_, c)| c.items).sum();
        let calls: Vec<_> = self.prepared.iter().map(|(_, c)| c).collect();
        self.runner.run(&calls, items, &self.values.borrow()).map_err(|e| e.to_string())?;
        // The ticket precedes the copies from executor outputs into the value pool.
        self.runner.stream.synchronize().map_err(|e| e.to_string())
    }

    pub fn publish(&mut self) {
        let mut values = self.values.borrow_mut();
        values.group_reserve(self.runner.pool, vec![]);
        for (_, call) in self.prepared.drain(..) {
            for &(_, out) in &call.fill {
                values.fill(out);
            }
            for input in call.reads() {
                values.unpin(input);
            }
            call.release(&mut values);
        }
    }
}
