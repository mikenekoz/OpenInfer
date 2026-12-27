//! Device backend: safe wrappers over the runtime shim.
//!
//! - With the `cuda` feature: calls `openinfer-cuda-sys`, i.e. the real CUDA runtime.
//! - Without it: a device simulated in host memory with the exact same API, so the layers
//!   above can be tested on machines without a GPU.
//!
//! Only the few functions the kernel needs live here, added on demand.

use std::fmt;

/// Device properties.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub ordinal: u32,
    pub name: String,
    pub total_bytes: u64,
    /// Compute capability, e.g. (12, 0) for sm_120
    pub compute_capability: (i32, i32),
    pub sm_count: i32,
}

/// A failed backend call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendError {
    pub call: &'static str,
    pub code: i32,
    pub message: String,
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed (error {}): {}", self.call, self.code, self.message)
    }
}

impl std::error::Error for BackendError {}

pub type Result<T> = std::result::Result<T, BackendError>;

/// Opaque stream handle (`cudaStream_t`); null is the default stream.
pub type RawStream = *mut std::ffi::c_void;
/// Opaque event handle (`cudaEvent_t`).
pub type RawEvent = *mut std::ffi::c_void;
/// An instantiated CUDA Graph.
pub type RawGraphExec = *mut std::ffi::c_void;

/// Whether a stream is capturing work into a graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureStatus {
    None,
    Active,
    /// Something that cannot be captured (a synchronization, an allocation, ...) ran while
    /// capturing; ending the capture will fail.
    Invalidated,
}

pub use imp::*;

#[cfg(feature = "cuda")]
mod imp {
    use super::*;
    use openinfer_cuda_sys as sys;
    use std::ffi::{c_void, CStr};

    fn check(call: &'static str, code: i32) -> Result<()> {
        if code == sys::OIRT_OK {
            return Ok(());
        }
        // SAFETY: cudaGetErrorString returns a static string
        let message = unsafe { CStr::from_ptr(sys::oirt_error_string(code)) }.to_string_lossy().into_owned();
        Err(BackendError { call, code, message })
    }

    pub fn device_count() -> Result<u32> {
        let mut n = 0;
        check("cudaGetDeviceCount", unsafe { sys::oirt_device_count(&mut n) })?;
        Ok(n as u32)
    }

    pub fn device_info(ordinal: u32) -> Result<DeviceInfo> {
        let mut info = std::mem::MaybeUninit::<sys::oirt_device_info_t>::uninit();
        check("cudaGetDeviceProperties", unsafe { sys::oirt_device_info(ordinal as i32, info.as_mut_ptr()) })?;
        let info = unsafe { info.assume_init() };
        let name = unsafe { CStr::from_ptr(info.name.as_ptr()) }.to_string_lossy().into_owned();
        Ok(DeviceInfo {
            ordinal,
            name,
            total_bytes: info.total_bytes,
            compute_capability: (info.cc_major, info.cc_minor),
            sm_count: info.sm_count,
        })
    }

    /// Set the calling thread's current device.
    pub fn set_device(ordinal: u32) -> Result<()> {
        check("cudaSetDevice", unsafe { sys::oirt_set_device(ordinal as i32) })
    }

    /// The calling thread's current device.
    pub fn current_device() -> Result<u32> {
        let mut d = 0;
        check("cudaGetDevice", unsafe { sys::oirt_get_device(&mut d) })?;
        Ok(d as u32)
    }

    pub fn device_synchronize() -> Result<()> {
        check("cudaDeviceSynchronize", unsafe { sys::oirt_device_synchronize() })
    }

    /// (free, total) bytes of the current device.
    pub fn mem_info() -> Result<(u64, u64)> {
        let (mut free, mut total) = (0, 0);
        check("cudaMemGetInfo", unsafe { sys::oirt_mem_info(&mut free, &mut total) })?;
        Ok((free, total))
    }

    /// # Safety
    /// The returned memory must be released exactly once with [`device_free`].
    pub unsafe fn device_malloc(bytes: u64) -> Result<u64> {
        let mut p: *mut c_void = std::ptr::null_mut();
        check("cudaMalloc", sys::oirt_device_malloc(&mut p, bytes))?;
        Ok(p as u64)
    }

    /// # Safety
    /// `ptr` must come from [`device_malloc`] and no GPU work may still be using it.
    pub unsafe fn device_free(ptr: u64) -> Result<()> {
        check("cudaFree", sys::oirt_device_free(ptr as *mut c_void))
    }

    /// # Safety
    /// The returned memory must be released exactly once with [`host_free`].
    pub unsafe fn host_alloc(bytes: u64) -> Result<*mut u8> {
        let mut p: *mut c_void = std::ptr::null_mut();
        check("cudaHostAlloc", sys::oirt_host_alloc(&mut p, bytes))?;
        Ok(p.cast())
    }

    /// # Safety
    /// `ptr` must come from [`host_alloc`] and no GPU work may still be using it.
    pub unsafe fn host_free(ptr: *mut u8) -> Result<()> {
        check("cudaFreeHost", sys::oirt_host_free(ptr.cast()))
    }

    /// Blocking copy on the default stream; the direction is inferred from the addresses.
    ///
    /// # Safety
    /// Source and destination must be valid device or host addresses, `bytes` long.
    pub unsafe fn memcpy(dst: u64, src: u64, bytes: u64) -> Result<()> {
        let null = std::ptr::null_mut();
        check("cudaMemcpyAsync", sys::oirt_memcpy_async(dst as *mut c_void, src as *const c_void, bytes, null))?;
        check("cudaStreamSynchronize", sys::oirt_stream_synchronize(null))
    }

    /// Copy on `s` without waiting; the direction is inferred from the addresses.
    ///
    /// # Safety
    /// Source and destination must be valid device or pinned host addresses, `bytes` long,
    /// until the copy has run.
    pub unsafe fn memcpy_async(dst: u64, src: u64, bytes: u64, s: RawStream) -> Result<()> {
        check("cudaMemcpyAsync", sys::oirt_memcpy_async(dst as *mut c_void, src as *const c_void, bytes, s))
    }

    /// Set every byte on `s` without waiting.
    ///
    /// # Safety
    /// `dst` must be a valid device address, `bytes` long, until the write has run.
    pub unsafe fn memset_async(dst: u64, value: u8, bytes: u64, s: RawStream) -> Result<()> {
        check("cudaMemsetAsync", sys::oirt_memset_async(dst as *mut c_void, i32::from(value), bytes, s))
    }

    pub fn stream_create() -> Result<RawStream> {
        let mut s: *mut c_void = std::ptr::null_mut();
        check("cudaStreamCreateWithFlags", unsafe { sys::oirt_stream_create(&mut s) })?;
        Ok(s)
    }

    /// # Safety
    /// `s` must come from [`stream_create`] and must not be used afterwards.
    pub unsafe fn stream_destroy(s: RawStream) -> Result<()> {
        check("cudaStreamDestroy", sys::oirt_stream_destroy(s))
    }

    /// # Safety
    /// `s` must be a live stream.
    pub unsafe fn stream_synchronize(s: RawStream) -> Result<()> {
        check("cudaStreamSynchronize", sys::oirt_stream_synchronize(s))
    }

    /// # Safety
    /// `s` and `e` must be live.
    pub unsafe fn stream_wait_event(s: RawStream, e: RawEvent) -> Result<()> {
        check("cudaStreamWaitEvent", sys::oirt_stream_wait_event(s, e))
    }

    pub fn event_create(timing: bool) -> Result<RawEvent> {
        let mut e: *mut c_void = std::ptr::null_mut();
        check("cudaEventCreateWithFlags", unsafe { sys::oirt_event_create(&mut e, timing as i32) })?;
        Ok(e)
    }

    /// # Safety
    /// `e` must come from [`event_create`] and must not be used afterwards.
    pub unsafe fn event_destroy(e: RawEvent) -> Result<()> {
        check("cudaEventDestroy", sys::oirt_event_destroy(e))
    }

    /// # Safety
    /// `e` and `s` must be live.
    pub unsafe fn event_record(e: RawEvent, s: RawStream) -> Result<()> {
        check("cudaEventRecord", sys::oirt_event_record(e, s))
    }

    /// `Ok(true)` once all work captured by the last record has completed.
    ///
    /// # Safety
    /// `e` must be live.
    pub unsafe fn event_query(e: RawEvent) -> Result<bool> {
        match sys::oirt_event_query(e) {
            sys::OIRT_NOT_READY => Ok(false),
            code => check("cudaEventQuery", code).map(|_| true),
        }
    }

    /// # Safety
    /// `e` must be live.
    pub unsafe fn event_synchronize(e: RawEvent) -> Result<()> {
        check("cudaEventSynchronize", sys::oirt_event_synchronize(e))
    }

    /// # Safety
    /// Both events must be live, created with timing, and recorded.
    pub unsafe fn event_elapsed_ms(start: RawEvent, end: RawEvent) -> Result<f32> {
        let mut ms = 0.0;
        check("cudaEventElapsedTime", sys::oirt_event_elapsed_ms(&mut ms, start, end))?;
        Ok(ms)
    }

    /// Graphs replay the work captured into them.
    pub const GRAPHS_RECORD_WORK: bool = true;

    /// # Safety
    /// `s` must be a live stream that is not capturing.
    pub unsafe fn stream_begin_capture(s: RawStream) -> Result<()> {
        check("cudaStreamBeginCapture", sys::oirt_stream_begin_capture(s))
    }

    /// # Safety
    /// `s` must be a live stream.
    pub unsafe fn stream_capture_status(s: RawStream) -> Result<CaptureStatus> {
        let mut status = 0;
        check("cudaStreamIsCapturing", sys::oirt_stream_capture_status(s, &mut status))?;
        Ok(match status {
            sys::OIRT_CAPTURE_ACTIVE => CaptureStatus::Active,
            sys::OIRT_CAPTURE_INVALIDATED => CaptureStatus::Invalidated,
            _ => CaptureStatus::None,
        })
    }

    /// End the capture and instantiate the graph. The capture ends even when this fails.
    ///
    /// # Safety
    /// `s` must be a live stream that is capturing.
    pub unsafe fn stream_end_capture(s: RawStream) -> Result<RawGraphExec> {
        let mut graph: *mut c_void = std::ptr::null_mut();
        if let Err(e) = check("cudaStreamEndCapture", sys::oirt_stream_end_capture(s, &mut graph)) {
            sys::oirt_get_last_error(); // a failed capture is not a sticky error: clear it
            if !graph.is_null() {
                sys::oirt_graph_destroy(graph);
            }
            return Err(e);
        }
        let mut exec: *mut c_void = std::ptr::null_mut();
        let r = check("cudaGraphInstantiate", sys::oirt_graph_instantiate(&mut exec, graph));
        sys::oirt_graph_destroy(graph); // the instantiated graph does not need its template
        r.map(|_| exec)
    }

    /// # Safety
    /// `exec` must be live, `s` a live stream of the device it was captured on.
    pub unsafe fn graph_launch(exec: RawGraphExec, s: RawStream) -> Result<()> {
        check("cudaGraphLaunch", sys::oirt_graph_launch(exec, s))
    }

    /// # Safety
    /// `exec` must be live and no longer running.
    pub unsafe fn graph_exec_destroy(exec: RawGraphExec) -> Result<()> {
        check("cudaGraphExecDestroy", sys::oirt_graph_exec_destroy(exec))
    }

    /// Enqueue a write of the GPU's nanosecond timer (`%globaltimer`) to `dst`. The first call in
    /// the process loads the kernel, so it must not be made inside a capture.
    ///
    /// # Safety
    /// `dst` must be 8 bytes of device memory that stay valid until the write has run; `s` a live
    /// stream.
    pub unsafe fn stamp(dst: u64, s: RawStream) -> Result<()> {
        check("oirt_stamp", sys::oirt_stamp(dst as *mut c_void, s))
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    //! A device simulated in host memory: one device with a fixed capacity; allocations are
    //! 256-byte aligned heap memory.
    use super::*;
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Total memory of the fake device.
    pub const FAKE_TOTAL_BYTES: u64 = 1 << 30;
    /// Memory the fake device pretends is taken by the CUDA context and the like.
    pub const FAKE_RESERVED_BYTES: u64 = 64 << 20;
    const ALIGN: usize = 256;

    // address -> (size, is device memory); one table for both kinds, like UVA
    static ALLOCS: Mutex<Option<HashMap<u64, (u64, bool)>>> = Mutex::new(None);

    fn err(call: &'static str, message: &str) -> BackendError {
        BackendError { call, code: -1, message: message.to_owned() }
    }

    fn device_allocated() -> u64 {
        let allocs = ALLOCS.lock().unwrap();
        allocs.as_ref().map_or(0, |m| m.values().filter(|(_, dev)| *dev).map(|(b, _)| b).sum())
    }

    pub fn device_count() -> Result<u32> {
        Ok(1)
    }

    pub fn device_info(ordinal: u32) -> Result<DeviceInfo> {
        if ordinal != 0 {
            return Err(err("cudaGetDeviceProperties", "invalid device ordinal"));
        }
        Ok(DeviceInfo {
            ordinal,
            name: "Fake Host Device".to_owned(),
            total_bytes: FAKE_TOTAL_BYTES,
            compute_capability: (0, 0),
            sm_count: 1,
        })
    }

    thread_local! {
        // like CUDA: every thread starts on device 0
        static CURRENT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    pub fn set_device(ordinal: u32) -> Result<()> {
        device_info(ordinal)?;
        CURRENT.with(|c| c.set(ordinal));
        Ok(())
    }

    pub fn current_device() -> Result<u32> {
        Ok(CURRENT.with(|c| c.get()))
    }

    pub fn device_synchronize() -> Result<()> {
        Ok(())
    }

    pub fn mem_info() -> Result<(u64, u64)> {
        let free = FAKE_TOTAL_BYTES.saturating_sub(FAKE_RESERVED_BYTES + device_allocated());
        Ok((free, FAKE_TOTAL_BYTES))
    }

    unsafe fn alloc(call: &'static str, bytes: u64, device: bool) -> Result<u64> {
        let size = bytes.max(1);
        let layout = Layout::from_size_align(size as usize, ALIGN).map_err(|_| err(call, "invalid size"))?;
        let p = alloc_zeroed(layout);
        if p.is_null() {
            return Err(err(call, "out of memory"));
        }
        ALLOCS.lock().unwrap().get_or_insert_with(HashMap::new).insert(p as u64, (size, device));
        Ok(p as u64)
    }

    unsafe fn free(call: &'static str, ptr: u64, device: bool) -> Result<()> {
        let size = {
            let mut allocs = ALLOCS.lock().unwrap();
            let map = allocs.as_mut().ok_or_else(|| err(call, "invalid pointer"))?;
            match map.get(&ptr) {
                Some(&(size, d)) if d == device => {
                    map.remove(&ptr);
                    size
                }
                _ => return Err(err(call, "invalid pointer")),
            }
        };
        dealloc(ptr as *mut u8, Layout::from_size_align_unchecked(size as usize, ALIGN));
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn device_malloc(bytes: u64) -> Result<u64> {
        if bytes > mem_info()?.0 {
            return Err(err("cudaMalloc", "out of memory"));
        }
        alloc("cudaMalloc", bytes, true)
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn device_free(ptr: u64) -> Result<()> {
        free("cudaFree", ptr, true)
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn host_alloc(bytes: u64) -> Result<*mut u8> {
        alloc("cudaHostAlloc", bytes, false).map(|p| p as *mut u8)
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn host_free(ptr: *mut u8) -> Result<()> {
        free("cudaFreeHost", ptr as u64, false)
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn memcpy(dst: u64, src: u64, bytes: u64) -> Result<()> {
        // ptr::copy needs valid pointers even for 0 bytes; callers may pass null for empty
        if bytes > 0 {
            std::ptr::copy(src as *const u8, dst as *mut u8, bytes as usize);
        }
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version. Fake streams run everything at once.
    pub unsafe fn memcpy_async(dst: u64, src: u64, bytes: u64, _s: RawStream) -> Result<()> {
        memcpy(dst, src, bytes)
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn memset_async(dst: u64, value: u8, bytes: u64, _s: RawStream) -> Result<()> {
        if bytes > 0 {
            std::ptr::write_bytes(dst as *mut u8, value, bytes as usize);
        }
        Ok(())
    }

    // Fake streams run everything synchronously, but each stream has a distinct handle and
    // tracks synchronize counts plus fork/join capture state (mirroring CUDA's event-based
    // cross-stream capture rules) so multi-stream execution, capture, and draining are tested
    // on the CPU backend.

    use std::sync::atomic::{AtomicU64, Ordering};

    struct FakeStream {
        capture: Mutex<FakeCapture>,
        syncs: AtomicU64,
    }

    #[derive(Default)]
    struct FakeCapture {
        group: Option<u64>,
        invalidated: bool,
        joined: Vec<usize>,
    }

    static NEXT_CAPTURE: AtomicU64 = AtomicU64::new(1);
    // capture group id -> (origin stream addr, all forked stream addrs)
    type Captures = HashMap<u64, (usize, Vec<usize>)>;
    static CAPTURES: Mutex<Option<Captures>> = Mutex::new(None);

    pub fn stream_create() -> Result<RawStream> {
        let s = FakeStream { capture: Mutex::new(FakeCapture::default()), syncs: AtomicU64::new(0) };
        Ok(Box::into_raw(Box::new(s)).cast())
    }

    /// Number of times `stream_synchronize` has been called on fake stream `s` (for CPU tests).
    ///
    /// # Safety
    /// `s` must be a live stream from [`stream_create`].
    pub unsafe fn fake_stream_syncs(s: RawStream) -> u64 {
        if s.is_null() {
            return 0;
        }
        (*s.cast::<FakeStream>()).syncs.load(Ordering::Relaxed)
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn stream_destroy(s: RawStream) -> Result<()> {
        if s.is_null() {
            return Ok(());
        }
        let addr = s as usize;
        if let Some(map) = CAPTURES.lock().unwrap().as_mut() {
            for (_, forked) in map.values_mut() {
                forked.retain(|&p| p != addr);
            }
        }
        drop(Box::from_raw(s.cast::<FakeStream>()));
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn stream_synchronize(s: RawStream) -> Result<()> {
        if s.is_null() {
            return Ok(());
        }
        let stream = &*s.cast::<FakeStream>();
        stream.syncs.fetch_add(1, Ordering::Relaxed);
        let mut cap = stream.capture.lock().unwrap();
        if cap.group.is_some() {
            cap.invalidated = true;
        }
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn stream_wait_event(s: RawStream, e: RawEvent) -> Result<()> {
        if s.is_null() || e.is_null() {
            return Ok(());
        }
        let ev_cap = *(*e.cast::<FakeEvent>()).capture.lock().unwrap();
        let Some((group, src)) = ev_cap else { return Ok(()) };
        let stream = &*s.cast::<FakeStream>();
        let addr = s as usize;
        let mut cap = stream.capture.lock().unwrap();
        match cap.group {
            None => {
                // Fork: secondary stream joins the capture group via event dependency.
                cap.group = Some(group);
                cap.invalidated = false;
                cap.joined.clear();
                drop(cap);
                let mut captures = CAPTURES.lock().unwrap();
                if let Some((_, forked)) = captures.as_mut().and_then(|m| m.get_mut(&group)) {
                    if !forked.contains(&addr) {
                        forked.push(addr);
                    }
                }
            }
            Some(g) if g == group => {
                if src != addr && !cap.joined.contains(&src) {
                    cap.joined.push(src);
                }
            }
            Some(_) => {
                cap.invalidated = true;
            }
        }
        Ok(())
    }

    struct FakeEvent {
        recorded: Mutex<Option<std::time::Instant>>,
        capture: Mutex<Option<(u64, usize)>>,
    }

    pub fn event_create(_timing: bool) -> Result<RawEvent> {
        let ev = FakeEvent { recorded: Mutex::new(None), capture: Mutex::new(None) };
        Ok(Box::into_raw(Box::new(ev)).cast())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn event_destroy(e: RawEvent) -> Result<()> {
        drop(Box::from_raw(e.cast::<FakeEvent>()));
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn event_record(e: RawEvent, s: RawStream) -> Result<()> {
        let ev = &*e.cast::<FakeEvent>();
        *ev.recorded.lock().unwrap() = Some(std::time::Instant::now());
        let cap = if s.is_null() {
            None
        } else {
            let st = (*s.cast::<FakeStream>()).capture.lock().unwrap();
            st.group.filter(|_| !st.invalidated).map(|g| (g, s as usize))
        };
        *ev.capture.lock().unwrap() = cap;
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn event_query(_e: RawEvent) -> Result<bool> {
        Ok(true)
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn event_synchronize(_e: RawEvent) -> Result<()> {
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn event_elapsed_ms(start: RawEvent, end: RawEvent) -> Result<f32> {
        let t = |e: RawEvent| *(*e.cast::<FakeEvent>()).recorded.lock().unwrap();
        match (t(start), t(end)) {
            (Some(a), Some(b)) => Ok(b.saturating_duration_since(a).as_secs_f32() * 1e3),
            _ => Err(err("cudaEventElapsedTime", "event not recorded")),
        }
    }

    /// Fake graphs record nothing: everything runs while it is "captured", and replaying is
    /// up to the caller (the executor re-issues its recorded launches).
    pub const GRAPHS_RECORD_WORK: bool = false;

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn stream_begin_capture(s: RawStream) -> Result<()> {
        if s.is_null() {
            return Err(err("cudaStreamBeginCapture", "cannot capture null stream"));
        }
        let stream = &*s.cast::<FakeStream>();
        let mut cap = stream.capture.lock().unwrap();
        if cap.group.is_some() {
            return Err(err("cudaStreamBeginCapture", "stream is already capturing"));
        }
        let group = NEXT_CAPTURE.fetch_add(1, Ordering::Relaxed);
        cap.group = Some(group);
        cap.invalidated = false;
        cap.joined.clear();
        drop(cap);
        CAPTURES.lock().unwrap().get_or_insert_with(HashMap::new).insert(group, (s as usize, Vec::new()));
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn stream_capture_status(s: RawStream) -> Result<CaptureStatus> {
        if s.is_null() {
            return Ok(CaptureStatus::None);
        }
        let cap = (*s.cast::<FakeStream>()).capture.lock().unwrap();
        Ok(if cap.invalidated {
            CaptureStatus::Invalidated
        } else if cap.group.is_some() {
            CaptureStatus::Active
        } else {
            CaptureStatus::None
        })
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn stream_end_capture(s: RawStream) -> Result<RawGraphExec> {
        if s.is_null() {
            return Err(err("cudaStreamEndCapture", "stream is not capturing"));
        }
        let stream = &*s.cast::<FakeStream>();
        let (group, invalidated, joined) = {
            let mut cap = stream.capture.lock().unwrap();
            let g = cap.group.take();
            let inv = std::mem::take(&mut cap.invalidated);
            let j = std::mem::take(&mut cap.joined);
            (g, inv, j)
        };
        let Some(group) = group else {
            return Err(err("cudaStreamEndCapture", "stream is not capturing"));
        };
        let entry = CAPTURES.lock().unwrap().as_mut().and_then(|m| m.remove(&group));
        let mut any_invalidated = invalidated;
        let mut unjoined = false;
        if let Some((_, forked)) = entry {
            for addr in forked {
                let st = &*(addr as *const FakeStream);
                let mut cap = st.capture.lock().unwrap();
                if cap.group == Some(group) {
                    any_invalidated |= cap.invalidated;
                    cap.group = None;
                    cap.invalidated = false;
                    cap.joined.clear();
                }
                if !joined.contains(&addr) {
                    unjoined = true;
                }
            }
        }
        if any_invalidated {
            return Err(err("cudaStreamEndCapture", "operation failed due to a previous error during capture"));
        }
        if unjoined {
            return Err(err("cudaStreamEndCapture", "secondary stream was not joined back to the origin stream"));
        }
        Ok(std::ptr::NonNull::<u8>::dangling().as_ptr().cast())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn graph_launch(_exec: RawGraphExec, _s: RawStream) -> Result<()> {
        Ok(())
    }

    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn graph_exec_destroy(_exec: RawGraphExec) -> Result<()> {
        Ok(())
    }

    /// Where the fake GPU timer starts: far from the CPU clock's values, like `%globaltimer`
    /// (which counts from about the Unix epoch), so sign and underflow mistakes in clock
    /// conversion show up without a GPU.
    pub const FAKE_TIMER_EPOCH: u64 = 1_000_000_000_000_000_000;

    /// Writes the fake GPU timer at once: [`FAKE_TIMER_EPOCH`] plus the nanoseconds since the
    /// first call.
    ///
    /// # Safety
    /// Same as the CUDA version.
    pub unsafe fn stamp(dst: u64, _s: RawStream) -> Result<()> {
        static ORIGIN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let ns = ORIGIN.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64;
        (dst as *mut u64).write_unaligned(FAKE_TIMER_EPOCH + ns);
        Ok(())
    }
}
