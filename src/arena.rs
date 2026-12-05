//! The pre-allocated f32 arena backing all forward-pass memory.
//!
//! One allocation at model load, zero allocations on the hot path: a model's
//! `Layout` sizes the arena once, splits it into a scratch partition (dead
//! after every pass) and a persistent tail (the KV cache), and carves the
//! scratch into named worst-case regions. The arena itself is dumb storage --
//! all layout intelligence lives with the model.

/// A fixed span of f32s whose start is 64-byte aligned. `Vec<f32>` only
/// guarantees 4-byte alignment, so the buffer over-allocates by up to one
/// cacheline and exposes the aligned subslice.
pub struct Arena {
    buf: Vec<f32>,
    start: usize,
    len: usize,
}

impl Arena {
    /// The alignment target: one cacheline.
    pub const CACHELINE_BYTES: usize = 64;

    /// How many [`f32`] can be contained by a single cacheline; region sizes
    /// round up to this.
    pub const ALIGN_FLOATS: usize = Self::CACHELINE_BYTES / size_of::<f32>();

    /// Rounds a region size up to a whole number of cachelines: sizes that
    /// are multiples of [`Self::ALIGN_FLOATS`] keep every region start
    /// 64-byte aligned when carved from the arena's aligned base.
    pub const fn round_up(n_floats: usize) -> usize {
        n_floats.next_multiple_of(Self::ALIGN_FLOATS)
    }

    /// Allocates `len` usable floats starting on a 64-byte boundary.
    pub fn new(len: usize) -> Self {
        let buf = vec![0.0f32; len + Self::ALIGN_FLOATS - 1];

        // leading padding so the exposed span starts on a cacheline boundary
        let start = buf.as_ptr().align_offset(Self::CACHELINE_BYTES);
        Self { buf, start, len }
    }

    /// The usable, aligned span; all carving starts here.
    pub fn floats_mut(&mut self) -> &mut [f32] {
        &mut self.buf[self.start..self.start + self.len]
    }

    pub fn floats(&self) -> &[f32] {
        &self.buf[self.start..self.start + self.len]
    }
}

/// Debug-build write-before-read tripwire: fills a scratch region with NaN so
/// a read of stale data poisons everything downstream.
///
/// This must be a no-op in release builds
pub fn poison(region: &mut [f32]) {
    if cfg!(debug_assertions) {
        region.fill(f32::NAN);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_starts_on_a_cacheline_boundary() {
        for len in [0, 1, 15, 16, 1000] {
            let mut arena = Arena::new(len);
            let span = arena.floats_mut();
            assert_eq!(
                span.len(),
                len,
                "the span must expose exactly the requested floats"
            );
            let addr = span.as_ptr() as usize;
            assert_eq!(
                addr % Arena::CACHELINE_BYTES,
                0,
                "the span must start on a cacheline boundary, len {len}"
            );
        }
    }

    #[test]
    fn poison_is_a_debug_tripwire() {
        let mut region = vec![1.0f32; 8];
        poison(&mut region);
        if cfg!(debug_assertions) {
            let is_all_nan = region.iter().all(|v| v.is_nan());
            assert!(
                is_all_nan,
                "debug builds must fill a poisoned region with NaN"
            );
        } else {
            let is_untouched = region.iter().all(|&v| v == 1.0);
            assert!(
                is_untouched,
                "release builds must leave a poisoned region untouched"
            );
        }
    }
}
