//! One outstanding proposal per ordered replica. A member can veto a batch,
//! but it cannot edit the list or commit it without the leader's decision.
use super::*;
use openinfer_core::stage::Proposal;

#[derive(Default)]
pub(super) struct Groups {
    pub reg: BTreeMap<u64, (usize, usize, bool)>,
    pending: Option<Batch>,
    single: Option<u64>,
}
impl Groups {
    pub fn register(&mut self, part: usize, id: u64, missing: bool) {
        let r = self.reg.entry(id).or_insert((part, 0, false));
        r.1 += 1;
        r.2 |= missing;
    }
}

struct Batch {
    part: usize,
    ids: Vec<u64>,
    left: usize,
    state: Proposal,
    wanted: bool,
}

impl Worker {
    fn stage_group(&mut self, part: usize) -> Result<&mut GroupStage, String> {
        match &mut self.parts[part] {
            Part::Group(g) => Ok(g),
            _ => Err(format!("part {part} is not a group stage")),
        }
    }
    fn send_group(&self, part: usize, msg: StageMsg) {
        self.broadcast(part, ToPeer::Group { part, msg });
    }
    pub(super) fn progress_groups(&mut self) -> Result<(), String> {
        if self.groups.pending.is_some() {
            return Ok(());
        }
        // Calls have a global serial number. A producer is always registered
        // before its downstream consumers on the same replica.
        let Some((&id, &(part, count, missing))) = self.groups.reg.first_key_value() else { return Ok(()) };
        let width = self.coord.members[part].len();
        if count < width {
            return Ok(());
        }
        if !missing {
            self.groups.reg.remove(&id);
            self.stage_group(part)?.discard(id);
            self.send_group(part, StageMsg::Skip { id });
            return Ok(());
        }
        let candidates = self
            .groups
            .reg
            .iter()
            .take_while(|(_, r)| **r == (part, width, true))
            .map(|(&id, _)| id)
            .collect::<Vec<_>>();
        let limit = if self.groups.single == Some(id) { 1 } else { usize::MAX };
        let group = self.stage_group(part)?;
        let ids = group.batch(&candidates, limit);
        if ids.is_empty() {
            return Err(format!("part {part}: a single call cannot run"));
        }
        let (state, wanted) = group.prepare(&ids);
        self.send_group(part, StageMsg::Prepare { ids: ids.clone() });
        self.groups.pending = Some(Batch { part, ids, left: width - 1, state, wanted });
        Ok(())
    }

    pub(super) fn group_message(&mut self, peer: usize, part: usize, msg: StageMsg) -> Result<(), String> {
        use StageMsg::*;
        let lead = self.coord.members[part][0];
        let answer = matches!(msg, Registered { .. } | Vote { .. } | Aborted | Done);
        if (answer && (self.me != lead || !self.coord.members[part][1..].contains(&peer))) || (!answer && peer != lead)
        {
            return Err(format!("unexpected stage message for part {part} from {peer}"));
        }
        match msg {
            Registered { id, missing } => self.groups.register(part, id, missing),
            Skip { id } => self.stage_group(part)?.discard(id),
            Prepare { ids } => {
                let (proposal, wanted) = self.stage_group(part)?.prepare(&ids);
                self.tell(peer, ToPeer::Group { part, msg: Vote { proposal, wanted } }, vec![]);
            }
            Abort { retry } => {
                let Part::Group(g) = &mut self.parts[part] else { return Err("not a stage".into()) };
                g.abort();
                if let Some(id) = retry {
                    g.make_room(&self.rank, id)?;
                }
                self.tell(peer, ToPeer::Group { part, msg: Aborted }, vec![]);
            }
            Commit { seq } => {
                self.coord.receive(peer, part, seq)?;
                self.stage_group(part)?.commit()?;
                self.tell(peer, ToPeer::Group { part, msg: Done }, vec![]);
            }
            Publish => self.stage_group(part)?.publish(),
            Vote { .. } | Done | Aborted => {
                let b = self.groups.pending.as_mut().filter(|b| b.part == part).ok_or("no active stage batch")?;
                if let Vote { proposal, wanted } = msg {
                    b.wanted |= wanted;
                    // Wait for dependencies before reserving any memory for outputs.
                    if b.state == Proposal::Ready || proposal == Proposal::NotReady {
                        b.state = proposal;
                    }
                }
                b.left -= 1;
                if b.left > 0 {
                    return Ok(());
                }
                let mut b = self.groups.pending.take().unwrap();
                if matches!(msg, Vote { .. }) {
                    b.left = self.coord.members[part].len() - 1;
                    if b.wanted && b.state == Proposal::Ready {
                        let counter = self.coord.sequence(part);
                        let seq = counter.get() + 1;
                        counter.set(seq);
                        self.send_group(part, Commit { seq });
                        self.stage_group(part)?.commit()?;
                    } else {
                        // A follower can be waiting for an earlier call in this same
                        // batch. Retry only its first call, even on NotReady.
                        if b.wanted {
                            self.groups.single = Some(b.ids[0]);
                        }
                        let retry = (b.wanted && b.state == Proposal::NoRoom).then_some(b.ids[0]);
                        self.send_group(part, Abort { retry });
                        let Part::Group(g) = &mut self.parts[part] else { unreachable!() };
                        g.abort();
                        if let Some(id) = retry {
                            g.make_room(&self.rank, id)?;
                        }
                    }
                    self.groups.pending = Some(b);
                } else if matches!(msg, Aborted) && !b.wanted {
                    self.groups.single = None;
                    for id in b.ids {
                        self.groups.reg.remove(&id);
                        self.stage_group(part)?.discard(id);
                        self.send_group(part, Skip { id });
                    }
                } else if matches!(msg, Done) {
                    self.send_group(part, Publish);
                    self.stage_group(part)?.publish();
                    self.groups.single = None;
                    for id in b.ids {
                        self.groups.reg.remove(&id);
                    }
                }
            }
        }
        Ok(())
    }
}
