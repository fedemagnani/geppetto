//! Count allocations globally, so allocations per token are measurable with profiling compiled out.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

/// Count every allocation before delegating it to the system allocator.
pub struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = layout.size() as u64;
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(size, Ordering::Relaxed);
        // SAFETY: the caller upholds GlobalAlloc's contract; we only count and delegate.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as above, delegated unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        // SAFETY: as above, delegated unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Snapshot the allocation count and bytes since process start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocStats {
    pub count: u64,
    pub bytes: u64,
}

impl AllocStats {
    /// Read the totals now, `None` when [`CountingAllocator`] is not the global allocator.
    pub fn now() -> Option<AllocStats> {
        let is_uncounted = !is_installed();
        if is_uncounted {
            return None;
        }
        let count = ALLOC_COUNT.load(Ordering::Relaxed);
        let bytes = ALLOC_BYTES.load(Ordering::Relaxed);
        let stats = AllocStats { count, bytes };
        Some(stats)
    }

    /// Count the totals accumulated since the `before` snapshot, `None` when allocations are not counted.
    pub fn since_snapshot(before: Option<AllocStats>) -> Option<AllocStats> {
        let before = before?;
        let now = AllocStats::now()?;
        let accumulated = now.since(before);
        Some(accumulated)
    }

    /// Count the totals accumulated since `earlier`, saturating at zero.
    pub fn since(self, earlier: AllocStats) -> AllocStats {
        let count = self.count.saturating_sub(earlier.count);
        let bytes = self.bytes.saturating_sub(earlier.bytes);
        AllocStats { count, bytes }
    }
}

/// Tell whether the `bench` binary installs [`CountingAllocator`], false when `hotpath-alloc` owns the global allocator.
pub const fn is_installed() -> bool {
    !cfg!(feature = "hotpath-alloc")
}

#[cfg(all(test, not(feature = "hotpath-alloc")))]
mod tests {
    use super::*;

    #[test]
    fn counter_counts_allocs_and_moving_reallocs_but_not_deallocs() {
        let small = Layout::from_size_align(64, 8).expect("valid layout");
        let grown = Layout::from_size_align(256, 8).expect("valid layout");
        let before_alloc = AllocStats::now().expect("counting allocator compiled in");

        // SAFETY: a non-zero-sized layout.
        let ptr = unsafe { CountingAllocator.alloc(small) };
        let is_allocated = !ptr.is_null();
        assert!(is_allocated, "allocation failed");
        let after_alloc = AllocStats::now().expect("counting allocator compiled in");
        let grown_size = grown.size();
        // SAFETY: `ptr` came from `alloc` with `small`.
        let grown_ptr = unsafe { CountingAllocator.realloc(ptr, small, grown_size) };
        let is_reallocated = !grown_ptr.is_null();
        assert!(is_reallocated, "reallocation failed");
        let after_realloc = AllocStats::now().expect("counting allocator compiled in");
        // SAFETY: `grown_ptr` came from `realloc` to `grown.size()`.
        unsafe { CountingAllocator.dealloc(grown_ptr, grown) };
        let after_dealloc = AllocStats::now().expect("counting allocator compiled in");

        let alloc_delta = after_alloc.since(before_alloc);
        let realloc_delta = after_realloc.since(after_alloc);
        let dealloc_delta = after_dealloc.since(after_realloc);
        let expected_alloc = AllocStats {
            count: 1,
            bytes: 64,
        };
        let expected_realloc = AllocStats {
            count: 1,
            bytes: 256,
        };
        let expected_dealloc = AllocStats { count: 0, bytes: 0 };
        assert_eq!(
            alloc_delta, expected_alloc,
            "an alloc counts once, with its size"
        );
        assert_eq!(
            realloc_delta, expected_realloc,
            "a realloc counts as a fresh allocation of the new size"
        );
        assert_eq!(
            dealloc_delta, expected_dealloc,
            "a dealloc is never counted"
        );
    }
}
