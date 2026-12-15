//! A fixed-capacity single-producer single-consumer ring of [`Record`]s.
//!
//! The producer is the one thread that created the ring (it reaches the ring only through its
//! thread-local cache). The consumer is whoever holds the owning session's ring list lock.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use super::Record;

/// Keeps the producer's and the consumer's positions on separate cache lines.
#[repr(align(128))]
struct Padded<T>(T);

/// The thread a ring belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreadInfo {
    /// Numbered by the tracer from 1, in the order threads first emitted.
    pub tid: u32,
    /// The name given with [`super::Tracer::name_current_thread`], else the thread's own name, else
    /// `thread-<tid>`.
    pub name: String,
}

pub(super) struct Ring {
    tid: u32,
    /// Renamed by the producer ([`super::Tracer::name_current_thread`]), read by the consumer.
    pub(super) name: Mutex<String>,
    slots: Box<[UnsafeCell<MaybeUninit<Record>>]>,
    /// Next slot the consumer reads.
    head: Padded<AtomicUsize>,
    /// Next slot the producer writes.
    tail: Padded<AtomicUsize>,
    /// Records the producer dropped because the ring was full.
    pub(super) dropped: AtomicU64,
}

// Each slot is written by the single producer before `tail` is released past it, and read by the
// single consumer only after acquiring that `tail` and before releasing `head` past it.
unsafe impl Sync for Ring {}
unsafe impl Send for Ring {}

impl Ring {
    /// `capacity` is a power of two.
    pub(super) fn new(thread: ThreadInfo, capacity: usize) -> Self {
        debug_assert!(capacity.is_power_of_two());
        let slots = (0..capacity).map(|_| UnsafeCell::new(MaybeUninit::uninit())).collect();
        Self {
            tid: thread.tid,
            name: Mutex::new(thread.name),
            slots,
            head: Padded(AtomicUsize::new(0)),
            tail: Padded(AtomicUsize::new(0)),
            dropped: AtomicU64::new(0),
        }
    }

    /// Producer only.
    pub(super) fn push(&self, record: Record) {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) == self.slots.len() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let slot = &self.slots[tail & (self.slots.len() - 1)];
        // the consumer released this slot (head passed it) and does not read it until tail does
        unsafe { (*slot.get()).write(record) };
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
    }

    /// Consumer only: hand every record pushed so far to `f`, oldest first.
    pub(super) fn drain(&self, f: &mut dyn FnMut(&ThreadInfo, &Record)) {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head == tail {
            return;
        }
        let thread = ThreadInfo { tid: self.tid, name: self.name.lock().unwrap_or_else(|e| e.into_inner()).clone() };
        let mut i = head;
        while i != tail {
            let slot = &self.slots[i & (self.slots.len() - 1)];
            // written by the producer before it released tail past this slot
            let record = unsafe { (*slot.get()).assume_init_read() };
            f(&thread, &record);
            i = i.wrapping_add(1);
        }
        self.head.0.store(tail, Ordering::Release);
    }
}
