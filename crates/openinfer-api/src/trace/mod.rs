//! Unified timeline tracing, the instrumentation side (docs/design.md 7.8).
//!
//! Each engine owns one [`Tracer`]; every component of that engine keeps a clone and emits through
//! the macros:
//!
//! ```
//! use openinfer_api::trace::{self, Track, Tracer};
//! use openinfer_api::{trace_counter, trace_instant, trace_span};
//!
//! let tracer = Tracer::new();
//! let rows = 3usize;
//! {
//!     let _s = trace_span!(tracer, trace::ENGINE, "engine.commit", rows = rows);
//!     trace_instant!(tracer, trace::REQUEST, "request.first_token" on Track::Request(7));
//!     trace_counter!(tracer, trace::KV, "kv.units", free = 10u32, evictable = 2u32);
//! }
//! ```
//!
//! - A site whose category is off costs one relaxed atomic load and a branch; its arguments and
//!   track are not evaluated. Every category is off until a capture (`openinfer_core::trace`)
//!   turns some on.
//! - A site is a `static` [`Site`] declared by the macro: category, name, argument names. A record
//!   carries a pointer to it, so emitting never allocates, locks or interns strings.
//! - Arguments are scalars or [`Tag`]s (strings registered with [`Tracer::tag`] at setup), so
//!   prompts and token ids cannot end up in a trace. A site takes at most [`MAX_ARGS`].
//! - Records go into a ring per (tracer, thread); a full ring drops and counts. The capture drains
//!   the rings ([`Tracer::drain`]) on its own thread.
//! - A [`Span`] guard records one complete interval when dropped. Do not hold it across `.await`:
//!   use [`trace_begin!`] / [`trace_end!`] on a request track instead.

mod ring;

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ring::Ring;
pub use ring::ThreadInfo;

/// Most arguments a site takes.
pub const MAX_ARGS: usize = 3;

/// Records each thread can hold between two drains, by default.
pub const DEFAULT_RING_RECORDS: usize = 1 << 14;

// ---------------------------------------------------------------------------------------------
// categories

/// What a site belongs to; captures turn categories on and off.
///
/// Built-in categories have fixed bits. A component's own category is a `static`
/// [`Category::external`] whose name contains a dot (`"acme.storage"`); it takes a free bit, shared
/// by every tracer of the process, the first time it is used or named by a capture.
pub struct Category {
    name: &'static str,
    /// The category's bit; zero until an external category claims one.
    mask: AtomicU64,
}

impl Category {
    const fn builtin(name: &'static str, bit: u32) -> Self {
        Self { name, mask: AtomicU64::new(1 << bit) }
    }

    /// A component's own category. The name must contain a dot.
    pub const fn external(name: &'static str) -> Self {
        Self { name, mask: AtomicU64::new(0) }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The category's bit.
    #[inline(always)]
    pub fn mask(&self) -> u64 {
        let m = self.mask.load(Ordering::Relaxed);
        if m != 0 {
            m
        } else {
            self.claim()
        }
    }

    #[cold]
    #[inline(never)]
    fn claim(&self) -> u64 {
        let m = category_mask(self.name).unwrap_or_else(|e| panic!("trace category {:?}: {e}", self.name));
        self.mask.store(m, Ordering::Relaxed);
        m
    }
}

impl std::fmt::Debug for Category {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Category").field(&self.name).finish()
    }
}

/// HTTP handling: parsing, templating, tokenizing, streaming.
pub static SERVER: Category = Category::builtin("server", 0);
/// The engine's rounds: admission, allocation, lowering, commit.
pub static ENGINE: Category = Category::builtin("engine", 1);
/// Scheduling decisions.
pub static SCHED: Category = Category::builtin("sched", 2);
/// Cache units: budgets, eviction.
pub static KV: Category = Category::builtin("kv", 3);
/// Device steps on the CPU side: staging inputs, launching, waiting, reading outputs.
pub static EXEC: Category = Category::builtin("exec", 4);
/// Request lifetimes and milestones (on request tracks).
pub static REQUEST: Category = Category::builtin("request", 5);

/// GPU timing (stamps around device steps, clock calibrations). Not named in a capture's
/// categories: the capture's GPU detail turns it on, since the device must prepare for it.
pub static GPU: Category = Category::builtin("gpu", 6);
/// GPU timing at the prepared layer or op detail (on with [`GPU`]). Like [`GPU`], turned on by
/// the capture's `gpu` detail only; no site records under it.
pub static GPU_DETAIL: Category = Category::builtin("gpu_detail", 7);

/// Every built-in category a capture can name, in bit order ([`GPU`] is not one of them).
/// The name the engine gives its thread ([`Tracer::name_current_thread`]): the capture file puts
/// this thread first, next to the GPU tracks.
pub const ENGINE_THREAD: &str = "engine";

pub static BUILTIN: [&Category; 6] = [&SERVER, &ENGINE, &SCHED, &KV, &EXEC, &REQUEST];

/// External categories take bits from here on.
const FIRST_EXTERNAL_BIT: u32 = 8;
/// External categories a process can have.
const MAX_EXTERNAL: usize = (64 - FIRST_EXTERNAL_BIT) as usize;

static EXTERNAL: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// The bit of the category called `name`: a built-in category, or an external one (a name with a
/// dot), which gets a bit now if it has none yet.
pub fn category_mask(name: &str) -> Result<u64, String> {
    if let Some(c) = BUILTIN.iter().find(|c| c.name == name) {
        return Ok(c.mask.load(Ordering::Relaxed));
    }
    if name == GPU.name || name == GPU_DETAIL.name {
        return Err("GPU timing is chosen with the capture's `gpu` detail, not in categories".into());
    }
    if !name.contains('.') {
        let names: Vec<_> = BUILTIN.iter().map(|c| c.name).collect();
        return Err(format!("not a built-in category ({names:?}); external category names contain a dot"));
    }
    let mut external = EXTERNAL.lock().unwrap_or_else(|e| e.into_inner());
    let i = match external.iter().position(|&n| n == name) {
        Some(i) => i,
        None => {
            // check before leaking the name: a full table must not grow on every refusal
            if external.len() == MAX_EXTERNAL {
                return Err(format!("more than {MAX_EXTERNAL} external trace categories"));
            }
            external.push(Box::leak(name.to_owned().into_boxed_str()));
            external.len() - 1
        }
    };
    Ok(1 << (FIRST_EXTERNAL_BIT + i as u32))
}

/// The name of the category whose bit is `mask`, if one has it.
pub fn category_name(mask: u64) -> Option<&'static str> {
    if let Some(c) = BUILTIN.iter().chain([&&GPU, &&GPU_DETAIL]).find(|c| c.mask.load(Ordering::Relaxed) == mask) {
        return Some(c.name);
    }
    let bit = mask.trailing_zeros();
    if !mask.is_power_of_two() || bit < FIRST_EXTERNAL_BIT {
        return None;
    }
    EXTERNAL.lock().unwrap_or_else(|e| e.into_inner()).get((bit - FIRST_EXTERNAL_BIT) as usize).copied()
}

// ---------------------------------------------------------------------------------------------
// sites, tracks, arguments, records

/// What a site records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiteKind {
    /// A complete interval on a thread ([`trace_span!`]).
    Span,
    /// A point in time ([`trace_instant!`]).
    Instant,
    /// Counter values, one series per argument ([`trace_counter!`]).
    Counter,
    /// Opens an interval on an async track, closed by an [`SiteKind::End`] of the same name.
    Begin,
    End,
}

/// One instrumentation point, declared as a `static` by the macros.
#[derive(Debug)]
pub struct Site {
    pub category: &'static Category,
    pub name: &'static str,
    /// Argument names, in order.
    pub args: &'static [&'static str],
    pub kind: SiteKind,
}

/// A site whose name is known only at run time (a GPU span named after a layer or an op): one
/// `static` site per distinct (category, name, argument names, kind) in the process, made on
/// first use and never freed, so the number of distinct names bounds the memory. For setup, not
/// for hot paths (it takes a lock).
pub fn intern_site(
    category: &'static Category,
    name: &str,
    args: &'static [&'static str],
    kind: SiteKind,
) -> &'static Site {
    type Key = (&'static str, String, &'static [&'static str], u8);
    static SITES: Mutex<Option<HashMap<Key, &'static Site>>> = Mutex::new(None);
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let key = (category.name, name.to_owned(), args, kind as u8);
    sites.get_or_insert_with(HashMap::new).entry(key).or_insert_with(|| {
        let name: &'static str = Box::leak(name.to_owned().into_boxed_str());
        Box::leak(Box::new(Site::new(category, name, args, kind)))
    })
}

impl Site {
    pub const fn new(
        category: &'static Category,
        name: &'static str,
        args: &'static [&'static str],
        kind: SiteKind,
    ) -> Self {
        assert!(args.len() <= MAX_ARGS, "a trace site takes at most 3 arguments");
        Self { category, name, args, kind }
    }
}

/// A string registered with a tracer ([`Tracer::tag`]), usable as an argument or a track name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tag(pub u32);

/// Where an event goes on the timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Track {
    /// The emitting thread.
    Thread,
    /// One request's async track; the id is the request's trace id (the HTTP request number when
    /// served, otherwise the engine's request id).
    Request(u64),
    /// A named track (a GPU stream, a component's queue); counters on it are separate series.
    Named(Tag),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ArgKind {
    U64,
    I64,
    F64,
    Bool,
    Tag,
}

/// An argument value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arg {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Tag(Tag),
}

impl Arg {
    fn encode(self) -> (ArgKind, u64) {
        match self {
            Arg::U64(v) => (ArgKind::U64, v),
            Arg::I64(v) => (ArgKind::I64, v as u64),
            Arg::F64(v) => (ArgKind::F64, v.to_bits()),
            Arg::Bool(v) => (ArgKind::Bool, v as u64),
            Arg::Tag(t) => (ArgKind::Tag, t.0 as u64),
        }
    }

    fn decode(kind: ArgKind, bits: u64) -> Self {
        match kind {
            ArgKind::U64 => Arg::U64(bits),
            ArgKind::I64 => Arg::I64(bits as i64),
            ArgKind::F64 => Arg::F64(f64::from_bits(bits)),
            ArgKind::Bool => Arg::Bool(bits != 0),
            ArgKind::Tag => Arg::Tag(Tag(bits as u32)),
        }
    }
}

/// Scalars and tags convert into arguments.
pub trait IntoArg {
    fn into_arg(self) -> Arg;
}

macro_rules! into_arg {
    ($variant:ident as $as:ty: $($t:ty),*) => {
        $(impl IntoArg for $t {
            #[inline(always)]
            fn into_arg(self) -> Arg {
                Arg::$variant(self as $as)
            }
        })*
    };
}
into_arg!(U64 as u64: u8, u16, u32, u64, usize);
into_arg!(I64 as i64: i8, i16, i32, i64, isize);
into_arg!(F64 as f64: f32, f64);

impl IntoArg for bool {
    fn into_arg(self) -> Arg {
        Arg::Bool(self)
    }
}

impl IntoArg for Tag {
    fn into_arg(self) -> Arg {
        Arg::Tag(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum TrackKind {
    Thread,
    Request,
    Named,
}

/// One event, as stored in a ring (64 bytes).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Record {
    /// Nanoseconds since the tracer was created ([`Tracer::now`]); a span's start.
    pub ts: u64,
    /// A span's length in nanoseconds; zero for other kinds.
    pub dur: u64,
    pub site: &'static Site,
    track_id: u64,
    args: [u64; MAX_ARGS],
    arg_kinds: [ArgKind; MAX_ARGS],
    track: TrackKind,
}

const _: () = assert!(std::mem::size_of::<Record>() == 64);

impl Record {
    pub fn track(&self) -> Track {
        match self.track {
            TrackKind::Thread => Track::Thread,
            TrackKind::Request => Track::Request(self.track_id),
            TrackKind::Named => Track::Named(Tag(self.track_id as u32)),
        }
    }

    /// The arguments, paired with the site's argument names.
    pub fn args(&self) -> impl Iterator<Item = (&'static str, Arg)> + '_ {
        self.site.args.iter().enumerate().map(|(i, &name)| (name, Arg::decode(self.arg_kinds[i], self.args[i])))
    }

    fn new(site: &'static Site, track: Track, ts: u64, dur: u64, args: &[Arg]) -> Self {
        let (track, track_id) = match track {
            Track::Thread => (TrackKind::Thread, 0),
            Track::Request(id) => (TrackKind::Request, id),
            Track::Named(tag) => (TrackKind::Named, tag.0 as u64),
        };
        let mut r = Record { ts, dur, site, track_id, args: [0; MAX_ARGS], arg_kinds: [ArgKind::U64; MAX_ARGS], track };
        for (i, a) in args.iter().take(site.args.len()).enumerate() {
            (r.arg_kinds[i], r.args[i]) = a.encode();
        }
        r
    }
}

// ---------------------------------------------------------------------------------------------
// the tracer

static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

struct Session {
    /// Process-unique, keys the thread-local ring cache.
    id: u64,
    /// Bits of the categories that are on.
    mask: AtomicU64,
    /// How many times categories were turned on: tells one window from the next.
    windows: AtomicU64,
    origin: Instant,
    ring_records: usize,
    /// Registered by threads on their first record; held only to add or list rings, never while
    /// draining, so a thread's first record never waits for the capture's file I/O.
    rings: Mutex<Vec<Arc<Ring>>>,
    /// One consumer at a time (each ring is single-consumer).
    draining: Mutex<()>,
    next_tid: AtomicU32,
    tags: Mutex<Tags>,
    /// Names given with [`Tracer::name_current_thread`], for rings not created yet.
    thread_names: Mutex<HashMap<std::thread::ThreadId, String>>,
}

#[derive(Default)]
struct Tags {
    names: Vec<String>,
    ids: HashMap<String, Tag>,
}

/// An engine's tracer. Clones share it.
#[derive(Clone)]
pub struct Tracer(Arc<Session>);

impl std::fmt::Debug for Tracer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tracer").field("mask", &self.mask()).finish()
    }
}

impl Default for Tracer {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    /// This thread's ring of each tracer it emitted to.
    static RINGS: RefCell<Vec<(u64, Arc<Ring>)>> = const { RefCell::new(Vec::new()) };
}

impl Tracer {
    /// Every category off; rings of [`DEFAULT_RING_RECORDS`].
    pub fn new() -> Self {
        Self::with_ring_records(DEFAULT_RING_RECORDS)
    }

    /// `records` per thread between two drains, rounded up to a power of two (at least 2).
    pub fn with_ring_records(records: usize) -> Self {
        Self(Arc::new(Session {
            id: NEXT_SESSION.fetch_add(1, Ordering::Relaxed),
            mask: AtomicU64::new(0),
            windows: AtomicU64::new(0),
            origin: Instant::now(),
            ring_records: records.max(2).next_power_of_two(),
            rings: Mutex::new(Vec::new()),
            draining: Mutex::new(()),
            next_tid: AtomicU32::new(1),
            tags: Mutex::new(Tags::default()),
            thread_names: Mutex::new(HashMap::new()),
        }))
    }

    /// Whether sites of `category` record.
    ///
    /// The load is `Relaxed` on purpose: this is the whole cost of a disabled site. A site that
    /// finds its category on then goes through [`Tracer::enter`], [`Tracer::emit`] or
    /// [`Tracer::emit_at`], which issue the acquire fence that pairs with [`Tracer::set_mask`]'s
    /// release store (see there for why that ordering matters).
    #[inline(always)]
    pub fn enabled(&self, category: &Category) -> bool {
        let on = self.0.mask.load(Ordering::Relaxed);
        on != 0 && on & category.mask() != 0
    }

    /// Nanoseconds since this tracer was created (monotonic clock).
    pub fn now(&self) -> u64 {
        self.0.origin.elapsed().as_nanos() as u64
    }

    /// When this tracer was created: `now()` counts from here.
    pub fn origin(&self) -> Instant {
        self.0.origin
    }

    /// Register `name` (idempotent). For setup: names that are known only at run time (cache
    /// groups, graph stages).
    pub fn tag(&self, name: &str) -> Tag {
        let mut tags = self.0.tags.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&t) = tags.ids.get(name) {
            return t;
        }
        let t = Tag(tags.names.len() as u32);
        tags.names.push(name.to_owned());
        tags.ids.insert(name.to_owned(), t);
        t
    }

    /// The string `tag` stands for.
    pub fn tag_name(&self, tag: Tag) -> Option<String> {
        self.0.tags.lock().unwrap_or_else(|e| e.into_inner()).names.get(tag.0 as usize).cloned()
    }

    // --- the capture side --------------------------------------------------------------------

    /// Turn on exactly the categories in `mask` (zero turns tracing off).
    ///
    /// Memory ordering, which no test can pin down (it depends on how stores become visible across
    /// cores; ARM64, as on Apple silicon and Grace, reorders more than x86):
    ///
    /// - The capture reads the window start from this tracer's clock *before* it turns categories
    ///   on, and keeps only records stamped at or after it (older ones are left over from before
    ///   the window). If turning on were a relaxed store, nothing would order another core's clock
    ///   read after the capture's: an emitter that already sees the new mask could stamp a record
    ///   "before" the window start, and the first events of the window would be dropped silently.
    /// - Hence this store is `Release`, and every emitting path runs `fence(Acquire)` after its
    ///   relaxed check found the category on. A relaxed load that reads a release store, followed
    ///   by an acquire fence in the same thread, synchronizes with that store. So the capture's
    ///   clock read happens-before the emitter's, and the record's time is not earlier than the
    ///   window start; the ring push is a release that the capture's drain acquires, so the
    ///   capture sees the whole record.
    /// - Disabled sites keep their single relaxed load: the fence is only on the enabled path,
    ///   and this store runs twice per capture.
    /// - Turning off (`mask == 0`) has nothing to publish, and cannot stop a thread that already
    ///   passed its check: such a record may still arrive after the capture closed. The capture
    ///   handles that (see `Capture::close` in openinfer-core).
    ///
    /// Turning categories on also starts a new window ([`Tracer::window`]); the count is bumped
    /// before the release store, so whoever sees the new mask sees the new count too.
    pub fn set_mask(&self, mask: u64) {
        if mask != 0 {
            self.0.windows.fetch_add(1, Ordering::Relaxed);
        }
        self.0.mask.store(mask, Ordering::Release);
    }

    /// Which window is on: a number that changes each time categories are turned on, so a
    /// component can redo per-window setup (the GPU clock calibration) even when two captures
    /// follow each other with nothing in between. Call it after [`Tracer::enabled`] returned true.
    pub fn window(&self) -> u64 {
        // pairs with set_mask's release store, like the emitting paths
        fence(Ordering::Acquire);
        self.0.windows.load(Ordering::Relaxed)
    }

    pub fn mask(&self) -> u64 {
        self.0.mask.load(Ordering::Relaxed)
    }

    /// Hand every record emitted so far to `f`, ring by ring (oldest first within a thread). One
    /// caller at a time drains; emitting threads are never blocked.
    pub fn drain(&self, mut f: impl FnMut(&ThreadInfo, &Record)) {
        let _one_consumer = self.0.draining.lock().unwrap_or_else(|e| e.into_inner());
        // a snapshot: `f` may write to disk, and threads must be able to register meanwhile
        let rings = self.0.rings.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for ring in &rings {
            ring.drain(&mut f);
        }
    }

    /// Name the current thread in this tracer's captures (instead of its own name). Cheap enough
    /// to call once per thread; allocates no ring.
    pub fn name_current_thread(&self, name: &str) {
        RINGS.with(|rings| {
            if let Some((_, ring)) = rings.borrow().iter().find(|(id, _)| *id == self.0.id) {
                *ring.name.lock().unwrap_or_else(|e| e.into_inner()) = name.to_owned();
            }
        });
        let mut names = self.0.thread_names.lock().unwrap_or_else(|e| e.into_inner());
        names.insert(std::thread::current().id(), name.to_owned());
    }

    /// Records dropped so far because a thread's ring was full.
    pub fn dropped(&self) -> u64 {
        let rings = self.0.rings.lock().unwrap_or_else(|e| e.into_inner());
        rings.iter().map(|r| r.dropped.load(Ordering::Relaxed)).sum()
    }

    // --- emitting (through the macros) -------------------------------------------------------

    /// Start a span at `site` (whose category the caller checked). Use [`trace_span!`].
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn enter(&self, site: &'static Site, args: &[Arg]) -> Span {
        // pairs with set_mask's release store: see set_mask
        fence(Ordering::Acquire);
        let mut active = Active { tracer: self.clone(), site, start: 0, args: [Arg::U64(0); MAX_ARGS] };
        active.args[..args.len().min(MAX_ARGS)].copy_from_slice(&args[..args.len().min(MAX_ARGS)]);
        active.start = self.now();
        Span(Some(active))
    }

    /// Record an event at `site` now (whose category the caller checked). Use the macros.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn emit(&self, site: &'static Site, track: Track, args: &[Arg]) {
        // pairs with set_mask's release store: see set_mask
        fence(Ordering::Acquire);
        self.push(Record::new(site, track, self.now(), 0, args));
    }

    /// Record an event with explicit times in nanoseconds since [`Tracer::origin`] (an interval
    /// measured elsewhere, such as on a GPU). Checks the category itself.
    pub fn emit_at(&self, site: &'static Site, track: Track, ts: u64, dur: u64, args: &[Arg]) {
        if self.enabled(site.category) {
            // pairs with set_mask's release store: see set_mask
            fence(Ordering::Acquire);
            self.push(Record::new(site, track, ts, dur, args));
        }
    }

    fn push(&self, record: Record) {
        RINGS.with(|rings| {
            let mut rings = rings.borrow_mut();
            if let Some((_, ring)) = rings.iter().find(|(id, _)| *id == self.0.id) {
                ring.push(record);
                return;
            }
            // rings of tracers that are gone are held only here
            rings.retain(|(_, ring)| Arc::strong_count(ring) > 1);
            let ring = self.new_ring();
            ring.push(record);
            rings.push((self.0.id, ring));
        });
    }

    /// A ring for the current thread, registered with the session for draining.
    fn new_ring(&self) -> Arc<Ring> {
        let tid = self.0.next_tid.fetch_add(1, Ordering::Relaxed);
        let thread = std::thread::current();
        let given = self.0.thread_names.lock().unwrap_or_else(|e| e.into_inner()).get(&thread.id()).cloned();
        let name = given.or_else(|| thread.name().map(str::to_owned)).unwrap_or_else(|| format!("thread-{tid}"));
        let ring = Arc::new(Ring::new(ThreadInfo { tid, name }, self.0.ring_records));
        self.0.rings.lock().unwrap_or_else(|e| e.into_inner()).push(ring.clone());
        ring
    }
}

/// Records a complete interval on the current thread when dropped (if its category was on).
#[must_use = "a span measures until it is dropped: bind it with `let _s = ...`"]
pub struct Span(Option<Active>);

struct Active {
    tracer: Tracer,
    site: &'static Site,
    start: u64,
    args: [Arg; MAX_ARGS],
}

impl Span {
    /// A span that records nothing.
    #[inline(always)]
    pub fn none() -> Self {
        Span(None)
    }
}

impl Drop for Span {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(a) = self.0.take() {
            a.finish();
        }
    }
}

impl Active {
    #[cold]
    #[inline(never)]
    fn finish(self) {
        let end = self.tracer.now();
        let record = Record::new(self.site, Track::Thread, self.start, end - self.start, &self.args);
        self.tracer.push(record);
    }
}

// ---------------------------------------------------------------------------------------------
// macros

/// `let _s = trace_span!(tracer, CATEGORY, "name", arg = value, ...);` records the time until `_s`
/// is dropped on the current thread. Arguments are evaluated only when the category is on.
#[macro_export]
macro_rules! trace_span {
    ($tracer:expr, $cat:path, $name:literal $(, $k:ident = $v:expr)* $(,)?) => {{
        let tracer: &$crate::trace::Tracer = &$tracer;
        if tracer.enabled(&$cat) {
            static SITE: $crate::trace::Site =
                $crate::trace::Site::new(&$cat, $name, &[$(stringify!($k)),*], $crate::trace::SiteKind::Span);
            tracer.enter(&SITE, &[$($crate::trace::IntoArg::into_arg($v)),*])
        } else {
            $crate::trace::Span::none()
        }
    }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! __trace_event {
    ($kind:ident, $tracer:expr, $cat:path, $name:literal, $track:expr $(, $k:ident = $v:expr)*) => {{
        let tracer: &$crate::trace::Tracer = &$tracer;
        if tracer.enabled(&$cat) {
            static SITE: $crate::trace::Site =
                $crate::trace::Site::new(&$cat, $name, &[$(stringify!($k)),*], $crate::trace::SiteKind::$kind);
            tracer.emit(&SITE, $track, &[$($crate::trace::IntoArg::into_arg($v)),*]);
        }
    }};
}

/// `trace_instant!(tracer, CATEGORY, "name" [on track], arg = value, ...);` records a point in
/// time, on the current thread unless a track is given.
#[macro_export]
macro_rules! trace_instant {
    ($tracer:expr, $cat:path, $name:literal on $track:expr $(, $k:ident = $v:expr)* $(,)?) => {
        $crate::__trace_event!(Instant, $tracer, $cat, $name, $track $(, $k = $v)*)
    };
    ($tracer:expr, $cat:path, $name:literal $(, $k:ident = $v:expr)* $(,)?) => {
        $crate::__trace_event!(Instant, $tracer, $cat, $name, $crate::trace::Track::Thread $(, $k = $v)*)
    };
}

/// `trace_counter!(tracer, CATEGORY, "name" [on track], series = value, ...);` records counter
/// values; on a [`Track::Named`] track they form separate series of that name.
#[macro_export]
macro_rules! trace_counter {
    ($tracer:expr, $cat:path, $name:literal on $track:expr $(, $k:ident = $v:expr)* $(,)?) => {
        $crate::__trace_event!(Counter, $tracer, $cat, $name, $track $(, $k = $v)*)
    };
    ($tracer:expr, $cat:path, $name:literal $(, $k:ident = $v:expr)* $(,)?) => {
        $crate::__trace_event!(Counter, $tracer, $cat, $name, $crate::trace::Track::Thread $(, $k = $v)*)
    };
}

/// `trace_begin!(tracer, CATEGORY, "name" on track, arg = value, ...);` opens an interval on an
/// async track (usually [`Track::Request`]), closed by [`trace_end!`] with the same name.
///
/// Intervals on one track must nest: viewers keep a stack per track. A request track already
/// holds the engine's `request` interval, so mark other milestones of a request (whose order
/// against the engine's is not fixed) with [`trace_instant!`].
#[macro_export]
macro_rules! trace_begin {
    ($tracer:expr, $cat:path, $name:literal on $track:expr $(, $k:ident = $v:expr)* $(,)?) => {
        $crate::__trace_event!(Begin, $tracer, $cat, $name, $track $(, $k = $v)*)
    };
}

/// Closes the interval [`trace_begin!`] opened with the same name on the same track.
#[macro_export]
macro_rules! trace_end {
    ($tracer:expr, $cat:path, $name:literal on $track:expr $(, $k:ident = $v:expr)* $(,)?) => {
        $crate::__trace_event!(End, $tracer, $cat, $name, $track $(, $k = $v)*)
    };
}

#[cfg(test)]
mod tests;
