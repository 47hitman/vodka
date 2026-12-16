//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy is placed at the next free offset of the heap made last, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap (`crate::poolheap::hold`), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heap being filled; a committed buffer each kept the bytes alive.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// Legacy and system memory heap capacity.
const HEAP: u64 = 16 << 20;
/// Maximum size eligible for placement.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
    // Includes unpublished heaps during CreateHeap. Never use this as a
    // DXGI sample baseline: the driver may not have allocated them yet.
    reserved: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
    reserved: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
    capacity: u64,
    published: bool,
}

impl Drop for Book {
    fn drop(&mut self) {
        if self.published {
            self.counts.kept.fetch_sub(self.capacity, Relaxed);
        }
        self.counts.reserved.fetch_sub(self.capacity, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64, capacity: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= capacity).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64, capacity: u64) -> bool {
    kept.saturating_add(capacity)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

const CLASSES: usize = (LARGEST / ALIGN) as usize;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Shared,
    Legacy,
    Owned,
    Uploaded,
}

impl Kind {
    fn bin(self, bytes: u64) -> usize {
        match self {
            Self::Shared | Self::Legacy => 0,
            Self::Owned => (bytes / ALIGN - 1) as usize,
            Self::Uploaded => CLASSES + (bytes / ALIGN - 1) as usize,
        }
    }

    // Adapted from likecrank-dotcom (#2008). Only shrink new heaps.
    fn capacity(self, bytes: u64, slack: u64) -> u64 {
        if matches!(self, Self::Legacy | Self::Shared) {
            return HEAP;
        }
        let slots = if slack >= 128 << 20 { 2 } else if slack >= 64 << 20 { 4 } else { 8 };
        bytes * slots.min((2 << 20) / bytes)
    }
}

struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
    last_used: u64,
}

impl<H: Clone> Now<H> {
    fn place(&mut self, bytes: u64) -> Option<(H, u64, Placed)> {
        let (at, end) = fit(self.next, bytes, self.book.capacity)?;
        self.next = end;
        self.last_used = crate::host::moment();
        self.book.counts.live.fetch_add(bytes, Relaxed);
        Some((self.heap.clone(), at, Placed { book: self.book.clone(), bytes }))
    }
}

struct Slabs<H> {
    counts: &'static Counts,
    bins: [Option<Now<H>>; CLASSES * 2],
}

impl<H> Slabs<H> {
    const fn new(counts: &'static Counts) -> Self {
        Self { counts, bins: [const { None }; CLASSES * 2] }
    }
}

/// Reserve while serialized with other producers. The unpublished book
/// rolls back on failure, unwind or losing a race. Neither creation nor
/// final driver release runs under the placement lock (#1644).
fn allocate<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    kind: Kind,
    allow: impl FnOnce(u64) -> bool,
    make: impl FnOnce(u64) -> Option<H>,
) -> Option<(H, u64, Placed)> {
    if size == 0 || size > LARGEST {
        return None;
    }
    let bytes = size.next_multiple_of(ALIGN);
    let index = kind.bin(bytes);
    let mut locked = slabs.lock().unwrap_or_else(|e| e.into_inner());
    let counts = locked.counts;
    let bin = &mut locked.bins[index];
    if let Some(hit) = bin.as_mut().and_then(|n| n.place(bytes)) {
        // Full heaps need no open-bin reference.
        let full = bin.take_if(|n| n.next == n.book.capacity);
        drop(locked);
        drop(full);
        return Some(hit);
    }
    // Release the book before checking the budget. Keep the driver
    // reference until the lock is free, even if growth is refused.
    let gone = bin.take().map(|n| n.heap);
    let live = counts.live.load(Relaxed);
    let reserved = counts.reserved.load(Relaxed);
    let capacity = kind.capacity(bytes, reserved.saturating_sub(live));
    let admitted = may_grow(live, reserved, bytes, capacity)
        && (kind == Kind::Shared || allow(capacity));
    let reservation = admitted.then(|| {
        counts.reserved.fetch_add(capacity, Relaxed);
        Book { counts, capacity, published: false }
    });
    drop(locked);
    drop(gone);
    let mut book = reservation?;
    let heap = make(capacity)?;
    let mut locked = slabs.lock().unwrap_or_else(|e| e.into_inner());
    let bin = &mut locked.bins[index];
    if let Some(hit) = bin.as_mut().and_then(|n| n.place(bytes)) {
        let full = bin.take_if(|n| n.next == n.book.capacity);
        drop(locked);
        drop(full);
        // The unused heap drops before its reservation.
        return Some(hit);
    }
    counts.kept.fetch_add(capacity, Relaxed);
    book.published = true;
    let mut now = Now { heap, next: 0, book: Arc::new(book), last_used: 0 };
    let placed = now.place(bytes);
    let replaced = bin.replace(now);
    drop(locked);
    drop(replaced);
    placed
}

// The two heap types have different budgets and mapping requirements.
// Do not let system memory occupancy prevent a VRAM allocation or vice
// versa. A slab never reuses a range, so a partial copy still starts zeroed.
static SHARED_COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
    reserved: AtomicU64::new(0),
};
static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::new(&COUNTS));
static SHARED: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::new(&SHARED_COUNTS));

pub(crate) fn stats() -> (u64, u64) {
    (COUNTS.live.load(Relaxed), COUNTS.kept.load(Relaxed))
}

pub(crate) fn reserved() -> u64 {
    COUNTS.reserved.load(Relaxed)
}

fn budget_gate_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_COPY_SLAB_BUDGET").is_ok_and(|v| v.trim() == "1");
        tracing::info!(on, "perf: gate copy slab growth on card budget (LARP_COPY_SLAB_BUDGET)");
        on
    })
}

fn trim_idle<H>(slabs: &Mutex<Slabs<H>>, idle: impl Fn(u64) -> bool) {
    let Ok(mut locked) = slabs.try_lock() else { return };
    let mut gone = Vec::new();
    for bin in &mut locked.bins {
        if let Some(now) = bin.take_if(|n| Arc::strong_count(&n.book) == 1 && idle(n.last_used)) {
            gone.push(now);
        }
    }
    drop(locked);
    drop(gone);
}

/// Called by the once-per-second host sweep. External resource references
/// still retain their heap through poolheap::hold, independently of Book.
pub(crate) fn sweep() {
    if !enabled() {
        return;
    }
    let Some(f) = crate::cardmem::figures().filter(|f| f.budget != 0) else { return };
    let (ms, frames) = if f.used > f.target() {
        (2_000, 60)
    } else if crate::cardmem::tight_budget() {
        (10_000, 300)
    } else {
        return;
    };
    trim_idle(&SLABS, |stamp| crate::host::long_ago(stamp, ms, frames));
}

/// Owned-copy slab placement defaults on (VGLALALA, vodka#1634).
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_COPY_SLAB", "owned-copy slab heaps")
}

/// A fresh range for an owned copy, or None to commit on its own.
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    local_place(size, Kind::Owned)
}

fn local_place(size: u64, kind: Kind) -> Option<(ID3D12Heap, u64, Placed)> {
    // Opt in for the hardware comparison against the legacy heap layout.
    static BINS: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("LARP_COPY_SLAB_BINS").is_ok_and(|v| v.trim() == "1"));
    let kind = if *BINS { kind } else { Kind::Legacy };
    let gate = budget_gate_enabled();
    place_owned(&SLABS, size, enabled(), kind, |cap| !gate || crate::cardmem::may_grow(cap), |cap| make(false, cap))
}

fn place_owned<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    enabled: bool,
    kind: Kind,
    allow: impl FnOnce(u64) -> bool,
    make: impl FnOnce(u64) -> Option<H>,
) -> Option<(H, u64, Placed)> {
    if !enabled {
        return None;
    }
    allocate(slabs, size, kind, allow, make)
}

/// Adapted from larpcity/larp#5400. Retain the heap on the resource
/// itself before publishing it, including when it is a staging buffer
/// whose lifetime can extend past the shadow's.
pub(crate) fn shadow_buffer(size: u64, shared: bool) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Placed)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if size == 0 || size > LARGEST || !crate::perf_flags::env_bool(&ON, "LARP_SHADOW_SLABS", "pool small shadow buffers") {
        return None;
    }
    let (heap, offset, placed) = if shared {
        allocate(&SHARED, size, Kind::Shared, |_| unreachable!(), |cap| make(true, cap))?
    } else {
        local_place(size, Kind::Uploaded)?
    };
    let buffer = crate::host::host()?.uav_buffer_from(&heap, offset, size)?;
    if !crate::poolheap::hold(&buffer, &heap) {
        return None;
    }
    crate::host::note_buffer(if shared { "shared" } else { "unordered access" }, &buffer, size);
    Some((buffer, placed))
}

fn properties(shared: bool) -> D3D12_HEAP_PROPERTIES {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    };
    if shared {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    } else {
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
    }
}

fn make(shared: bool, capacity: u64) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let counts = if shared { &SHARED_COUNTS } else { &COUNTS };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: capacity,
        Properties: properties(shared),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SAID[usize::from(shared)].call_once(|| {
            tracing::warn!(error = ?made.err(), shared, "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || if shared { "shared buffer copies".to_owned() } else { "GPU buffer copies".to_owned() });
    tracing::debug!(
        shared,
        live_mb = counts.live.load(Relaxed) >> 20,
        kept_mb = (counts.kept.load(Relaxed) + capacity) >> 20,
        "host copies: a heap made for buffer copies"
    );
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy<H: Clone>(
        slabs: &Mutex<Slabs<H>>, size: u64, enabled: bool, make: impl FnOnce() -> Option<H>,
    ) -> Option<(H, u64, Placed)> {
        place_owned(slabs, size, enabled, Kind::Legacy, |_| true, |_| make())
    }

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn class_and_capacity_follow_producer_size_and_slack() {
        for i in 1..=16 {
            let bytes = i * ALIGN;
            assert_eq!(Kind::Owned.bin(bytes), (i - 1) as usize);
            assert_eq!(Kind::Uploaded.bin(bytes), (i - 1) as usize + CLASSES);
            for (gap, slots) in [(0, 8), ((64 << 20) - 1, 8), (64 << 20, 4), (128 << 20, 2), (u64::MAX, 2)] {
                let cap = Kind::Owned.capacity(bytes, gap);
                assert_eq!(cap, Kind::Uploaded.capacity(bytes, gap));
                assert_eq!(cap, slots.min((2 << 20) / bytes) * bytes);
                assert!((2 * bytes..=2 << 20).contains(&cap));
                assert_eq!(Kind::Shared.capacity(bytes, gap), HEAP);
            }
        }
    }

    #[test]
    fn only_fresh_default_heaps_require_admission_and_failed_attachment_never_rewinds() {
        let c = counts();
        let slabs = Mutex::new(Slabs::new(c));
        for size in [0, LARGEST + 1] {
            assert!(allocate(&slabs, size, Kind::Owned, |_| unreachable!(), |_| unreachable!()).is_none());
        }
        let allow = |cap| {
            assert_eq!(cap, 8 * ALIGN);
            true
        };
        let (heap, at, charge) = allocate(&slabs, 1, Kind::Owned, allow, |cap| {
            assert!(slabs.try_lock().is_ok());
            assert_eq!(cap, c.reserved.load(Relaxed));
            Some(Arc::new(vec![0u8; cap as usize]))
        }).unwrap();
        assert_eq!(at, 0);
        drop(charge); // Failed attachment. The resource may still retain the heap.
        let second = allocate(&slabs, ALIGN, Kind::Owned, |_| unreachable!(), |_| unreachable!()).unwrap();
        assert!(Arc::ptr_eq(&heap, &second.0));
        assert_eq!(second.1, ALIGN);
        assert!(second.0[second.1 as usize..][..ALIGN as usize].iter().all(|&x| x == 0));
        assert!(allocate(&slabs, ALIGN, Kind::Uploaded, |_| false, |_| unreachable!()).is_none());
        assert!(allocate(&slabs, ALIGN + 1, Kind::Owned, |_| false, |_| unreachable!()).is_none());
        trim_idle(&slabs, |_| true);
        assert_eq!(c.kept.load(Relaxed), 8 * ALIGN);
        drop(second);
        trim_idle(&slabs, |_| false);
        assert_eq!(c.kept.load(Relaxed), 8 * ALIGN);
        trim_idle(&slabs, |_| true);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed), c.reserved.load(Relaxed)), (0, 0, 0));
        assert_eq!(Arc::strong_count(&heap), 1);
        let shared = Mutex::new(Slabs::new(counts()));
        let hit = allocate(&shared, ALIGN, Kind::Shared, |_| unreachable!(), Some).unwrap();
        assert_eq!(hit.0, HEAP);
    }

    #[test]
    fn competing_creators_publish_one_heap_and_release_loser_and_idle_heap_off_lock() {
        struct Probe(std::sync::Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);
        impl Drop for Probe {
            fn drop(&mut self) {
                let slabs = self.0.upgrade().unwrap();
                assert!(slabs.try_lock().is_ok());
                self.1.fetch_add(1, Relaxed);
            }
        }
        let c = counts();
        let slabs = Arc::new(Mutex::new(Slabs::new(c)));
        let released = Arc::new(AtomicU64::new(0));
        let (tx, rx) = std::sync::mpsc::channel();
        let (resume, go) = std::sync::mpsc::channel();
        let make = || Arc::new(Probe(Arc::downgrade(&slabs), released.clone()));
        let (first, second) = std::thread::scope(|scope| {
            let pool = &slabs;
            let slow = scope.spawn(move || {
                allocate(pool, ALIGN, Kind::Uploaded, |_| true, |cap| {
                    assert!(pool.try_lock().is_ok());
                    tx.send(cap).unwrap();
                    go.recv().unwrap();
                    Some(make())
                }).unwrap()
            });
            let capacity = rx.recv().unwrap();
            assert_eq!(c.reserved.load(Relaxed), capacity);
            assert_eq!(c.kept.load(Relaxed), 0);
            trim_idle(&slabs, |_| true);
            let fast = allocate(&slabs, ALIGN, Kind::Uploaded, |cap| cap == capacity, |_| Some(make())).unwrap();
            assert_eq!(c.reserved.load(Relaxed), capacity * 2);
            resume.send(()).unwrap();
            (fast, slow.join().unwrap())
        });
        assert!(Arc::ptr_eq(&first.0, &second.0));
        assert_eq!((first.1, second.1), (0, ALIGN));
        assert_eq!(released.load(Relaxed), 1);
        assert_eq!(c.reserved.load(Relaxed), 8 * ALIGN);
        drop(first);
        trim_idle(&slabs, |_| true);
        assert_eq!(c.live.load(Relaxed), ALIGN);
        drop(second);
        trim_idle(&slabs, |_| true);
        assert_eq!(released.load(Relaxed), 2);
        assert_eq!(c.reserved.load(Relaxed), 0);
    }

    #[test]
    fn concurrent_growth_cannot_oversubscribe_and_failure_rolls_back() {
        let c = counts();
        let slabs = Mutex::new(Slabs::<u32>::new(c));
        let cap = 8 * ALIGN;
        let allow = |bytes| c.reserved.load(Relaxed) + bytes <= cap;
        let miss = allocate(&slabs, ALIGN, Kind::Owned, allow, |_| {
            assert!(allocate(&slabs, ALIGN, Kind::Uploaded, allow, |_| unreachable!()).is_none());
            None
        });
        assert!(miss.is_none());
        assert_eq!(c.reserved.load(Relaxed), 0);
        let panic = std::panic::catch_unwind(|| {
            allocate(&slabs, ALIGN, Kind::Owned, allow, |_| panic!("creation failed"))
        });
        assert!(panic.is_err());
        assert_eq!(c.reserved.load(Relaxed), 0);
        let mut placements = Vec::new();
        for slot in 0..8 {
            let hit = allocate(&slabs, ALIGN, Kind::Owned, allow, |_| Some(1)).unwrap();
            assert_eq!(hit.1, slot * ALIGN);
            placements.push(hit);
        }
        assert!(allocate(&slabs, ALIGN, Kind::Owned, allow, |_| unreachable!()).is_none());
        placements.swap_remove(3);
        assert_eq!(c.reserved.load(Relaxed), cap);
        drop(placements);
        assert_eq!(c.reserved.load(Relaxed), 0);
        assert_eq!(allocate(&slabs, ALIGN, Kind::Owned, allow, |_| Some(2)).unwrap().0, 2);
    }

    #[test]
    fn parallel_churn_never_reuses_a_range_or_loses_capacity() {
        let c = counts();
        let slabs = Mutex::new(Slabs::new(c));
        let next = AtomicU64::new(0);
        let ranges = Mutex::new(std::collections::HashSet::new());
        std::thread::scope(|scope| {
            for producer in 0..4 {
                let kind = if producer % 2 == 0 { Kind::Owned } else { Kind::Uploaded };
                let (pool, serial, ranges) = (&slabs, &next, &ranges);
                scope.spawn(move || {
                    let mut live = std::collections::VecDeque::new();
                    for i in 0..2500 {
                        let size = (1 + i % 16) * ALIGN - 1;
                        let result = allocate(pool, size, kind, |_| true, |cap| {
                            Some((serial.fetch_add(1, Relaxed), cap))
                        });
                        if let Some(((id, cap), offset, placed)) = result {
                            let bytes = size.next_multiple_of(ALIGN);
                            assert!(offset + bytes <= cap && offset % bytes == 0);
                            assert!(ranges.lock().unwrap().insert((id, offset)));
                            live.push_back(placed);
                        }
                        if live.len() > 24 {
                            live.pop_front();
                        }
                        if i % 13 == 0 {
                            trim_idle(pool, |_| true);
                        }
                    }
                });
            }
        });
        assert!(ranges.lock().unwrap().len() > 1000);
        trim_idle(&slabs, |_| true);
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed), c.reserved.load(Relaxed)), (0, 0, 0));
    }

    #[test]
    fn replaced_heap_releases_after_unlock_even_when_growth_fails() {
        use std::sync::Weak;

        struct Probe(Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);
        impl Drop for Probe {
            fn drop(&mut self) {
                if let Some(slabs) = self.0.upgrade() {
                    assert!(slabs.try_lock().is_ok(), "heap released under the placement lock");
                    self.1.fetch_add(1, Relaxed);
                }
            }
        }

        for grow in [true, false] {
            let c = counts();
            let slabs = Arc::new(Mutex::new(Slabs::new(c)));
            let released = Arc::new(AtomicU64::new(0));
            let make = || Arc::new(Probe(Arc::downgrade(&slabs), released.clone()));
            drop(legacy(&slabs, ALIGN, true, || Some(make())).unwrap());
            slabs.lock().unwrap().bins[0].as_mut().unwrap().next = HEAP;
            let next = legacy(&slabs, ALIGN, true, || grow.then(make));
            assert_eq!(released.load(Relaxed), 1);
            assert_eq!(next.is_some(), grow);
            assert_eq!(slabs.lock().unwrap().bins[0].is_some(), grow);
            assert_eq!(c.kept.load(Relaxed), if grow { HEAP } else { 0 });
            assert_eq!(c.live.load(Relaxed), if grow { ALIGN } else { 0 });
        }
    }

    #[test]
    fn failed_growth_preserves_outstanding_placements_and_allows_retry() {
        let c = counts();
        let slabs = Mutex::new(Slabs::new(c));
        let old = legacy(&slabs, ALIGN, true, || Some(1)).unwrap();
        slabs.lock().unwrap().bins[0].as_mut().unwrap().next = HEAP;
        assert!(legacy(&slabs, ALIGN, true, || None).is_none());
        assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
        let new = legacy(&slabs, ALIGN, true, || Some(2)).unwrap();
        assert_eq!((new.0, new.1), (2, 0));
        assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
        drop(old);
        assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
    }

    #[test]
    fn disabled_copy_slabs_fall_back_without_allocating_or_consuming_a_range() {
        let c = counts();
        let slabs = Mutex::new(Slabs::new(c));
        assert!(legacy(&slabs, ALIGN, false, || unreachable!()).is_none());
        assert!(legacy(&slabs, ALIGN, true, || None).is_none());
        let a = legacy(&slabs, ALIGN, true, || Some(1u32)).unwrap();
        assert!(legacy(&slabs, ALIGN, false, || unreachable!()).is_none());
        let b = legacy(&slabs, ALIGN, true, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (2 * ALIGN, HEAP));
    }

    #[test]
    fn shared_placements_match_the_committed_buffer_mapping_and_have_their_own_budget() {
        use windows::Win32::Graphics::Direct3D12::*;
        let shared = properties(true);
        assert_eq!(shared.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(shared.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(shared.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        assert_eq!(properties(false).Type, D3D12_HEAP_TYPE_DEFAULT);
        assert!(!std::ptr::eq(&COUNTS, &SHARED_COUNTS));
        assert!(shadow_buffer(0, true).is_none());
        assert!(shadow_buffer(LARGEST + 1, false).is_none());
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1, HEAP), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN, HEAP), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN, HEAP), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN, HEAP), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1, HEAP), None);
        assert_eq!(fit(HEAP, 1, HEAP), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN, HEAP), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST, HEAP), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let slabs = Mutex::new(Slabs::<u32>::new(c));
        let a = legacy(&slabs, 1, true, || Some(1)).unwrap();
        let b = legacy(&slabs, ALIGN + 1, true, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(legacy(&slabs, LARGEST + 1, true, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.lock().unwrap().bins[0] = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let slabs = Mutex::new(Slabs::<u32>::new(c));
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match legacy(&slabs, ALIGN, true, || Some(n)) {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
    }
}
