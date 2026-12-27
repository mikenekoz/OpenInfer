//! Offset assignment for buffers with known lifetimes.
//!
//! Greedy by size: the largest buffers are placed first, each into the smallest gap (best
//! fit) among the already placed buffers whose lifetimes overlap its own, or after all of
//! them. Buffers that are never alive at the same time may share addresses.

/// A buffer to place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    pub size: u64,
    /// A power of two.
    pub align: u64,
    /// Alive at times `first..=last`.
    pub first: usize,
    pub last: usize,
}

impl Buffer {
    fn overlaps(&self, other: &Buffer) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

/// Where each buffer goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Offset of each buffer, in the order given.
    pub offsets: Vec<u64>,
    /// Bytes the region needs.
    pub size: u64,
    /// The most bytes alive at any one time: no layout fits in less, so `size / lower_bound`
    /// tells how much the layout wastes.
    pub lower_bound: u64,
}

/// Place `buffers`. Empty buffers get offset 0 and take no space.
///
/// # Panics
/// If an alignment is not a power of two, `first > last`, or the region would not fit in
/// `u64`.
pub fn layout(buffers: &[Buffer]) -> Layout {
    layout_with(buffers, |i, j| buffers[i].overlaps(&buffers[j]))
}

/// Place `buffers` using a custom symmetric conflict predicate: two buffers may share memory
/// only when `conflicts(i, j)` is `false`. Preserves size-descending deterministic ordering,
/// alignment, and the topological-sweep [`Layout::lower_bound`].
///
/// # Panics
/// If an alignment is not a power of two, `first > last`, or the region would not fit in
/// `u64`.
pub fn layout_with(buffers: &[Buffer], conflicts: impl Fn(usize, usize) -> bool) -> Layout {
    for (i, b) in buffers.iter().enumerate() {
        assert!(b.align.is_power_of_two(), "buffer {i}: alignment {} is not a power of two", b.align);
        assert!(b.first <= b.last, "buffer {i}: lifetime {}..={} is empty", b.first, b.last);
    }

    // largest first; ties by earlier start, then by index, so the result is deterministic
    let mut order: Vec<usize> = (0..buffers.len()).filter(|&i| buffers[i].size > 0).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(buffers[i].size), buffers[i].first, i));

    let mut offsets = vec![0u64; buffers.len()];
    let mut placed: Vec<usize> = Vec::with_capacity(order.len());
    let mut size = 0u64;
    for &i in &order {
        let b = &buffers[i];
        let mut busy: Vec<(u64, u64)> =
            placed.iter().filter(|&&j| conflicts(j, i)).map(|&j| (offsets[j], offsets[j] + buffers[j].size)).collect();
        busy.sort_unstable();

        // best fit: the smallest gap that holds the buffer; otherwise after everything
        let mut best: Option<(u64, u64)> = None; // (gap size, offset)
        let mut end = 0u64;
        for &(start, stop) in &busy {
            let at = align_up(end, b.align);
            if at.checked_add(b.size).is_some_and(|e| e <= start) {
                let gap = start - end;
                if best.is_none_or(|(g, _)| gap < g) {
                    best = Some((gap, at));
                }
            }
            end = end.max(stop);
        }
        let at = best.map(|(_, at)| at).unwrap_or_else(|| align_up(end, b.align));
        offsets[i] = at;
        size = size.max(at.checked_add(b.size).expect("region size overflows u64"));
        placed.push(i);
    }

    Layout { offsets, size, lower_bound: lower_bound(buffers) }
}

/// The most bytes alive at any one time (alignment padding not counted).
fn lower_bound(buffers: &[Buffer]) -> u64 {
    // sweep: +size at first, -size after last
    let mut events: Vec<(usize, i8, u64)> = Vec::with_capacity(buffers.len() * 2);
    for b in buffers.iter().filter(|b| b.size > 0) {
        events.push((b.first, 1, b.size));
        events.push((b.last + 1, -1, b.size));
    }
    // at equal times, frees (-1) before allocations (+1)
    events.sort_unstable_by_key(|&(t, kind, _)| (t, kind));
    let (mut live, mut peak) = (0u64, 0u64);
    for (_, kind, size) in events {
        if kind > 0 {
            live += size;
            peak = peak.max(live);
        } else {
            live -= size;
        }
    }
    peak
}

fn align_up(x: u64, align: u64) -> u64 {
    x.checked_add(align - 1).expect("region size overflows u64") & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buf(size: u64, first: usize, last: usize) -> Buffer {
        Buffer { size, align: 256, first, last }
    }

    /// Buffers alive at the same time never share bytes, and every offset is aligned.
    fn check(buffers: &[Buffer], l: &Layout) {
        assert_eq!(l.offsets.len(), buffers.len());
        for (i, a) in buffers.iter().enumerate() {
            assert_eq!(l.offsets[i] % a.align, 0, "buffer {i} misaligned");
            assert!(l.offsets[i] + a.size <= l.size, "buffer {i} outside the region");
            for (j, b) in buffers.iter().enumerate().skip(i + 1) {
                if a.size == 0 || b.size == 0 || !a.overlaps(b) {
                    continue;
                }
                let (x, y) = (l.offsets[i], l.offsets[j]);
                assert!(x + a.size <= y || y + b.size <= x, "buffers {i} and {j} overlap: {a:?}@{x} {b:?}@{y}");
            }
        }
        assert!(l.size >= l.lower_bound);
    }

    #[test]
    fn a_chain_reuses_memory() {
        // x0 -> x1 -> x2 -> x3: each tensor lives from its producer to its reader
        let bufs = [buf(1024, 0, 1), buf(1024, 1, 2), buf(1024, 2, 3), buf(1024, 3, 4)];
        let l = layout(&bufs);
        check(&bufs, &l);
        assert_eq!(l.size, 2048);
        assert_eq!(l.lower_bound, 2048);
    }

    #[test]
    fn best_fit_picks_the_smallest_gap() {
        let bufs = [
            buf(4096, 0, 9), // x @ 0
            buf(2048, 0, 2), // y @ 4096, dead after 2: a 2048-byte gap
            buf(1024, 0, 9), // z @ 6144
            buf(512, 0, 2),  // w @ 7168, dead after 2: a 512-byte gap
            buf(512, 0, 9),  // v @ 7680
            buf(512, 5, 9),  // u: first fit would take y's gap, best fit takes w's
        ];
        let l = layout(&bufs);
        check(&bufs, &l);
        assert_eq!(l.offsets, vec![0, 4096, 6144, 7168, 7680, 7168]);
        assert_eq!(l.size, 8192);
    }

    #[test]
    fn alignment_and_empty_buffers() {
        let bufs = [
            Buffer { size: 100, align: 256, first: 0, last: 1 },
            Buffer { size: 0, align: 256, first: 0, last: 1 },
            Buffer { size: 1, align: 4096, first: 0, last: 1 },
        ];
        let l = layout(&bufs);
        check(&bufs, &l);
        assert_eq!(l.offsets[1], 0);
        assert_eq!(l.offsets[2] % 4096, 0);
        assert_eq!(layout(&[]).size, 0);
    }

    #[test]
    fn random_layouts_are_valid_and_tight() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut next = |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % n
        };
        let mut worst = 1.0f64;
        for _ in 0..200 {
            let n = 1 + next(60) as usize;
            let bufs: Vec<Buffer> = (0..n)
                .map(|_| {
                    let first = next(40) as usize;
                    let len = next(8) as usize;
                    Buffer { size: next(1 << 20), align: 1 << (4 + next(9)), first, last: first + len }
                })
                .collect();
            let l = layout(&bufs);
            check(&bufs, &l);
            if l.lower_bound > 0 {
                worst = worst.max(l.size as f64 / l.lower_bound as f64);
            }
        }
        // greedy-by-size is not optimal, but on these it stays well under 2x
        assert!(worst < 1.6, "worst ratio {worst}");
    }
}
