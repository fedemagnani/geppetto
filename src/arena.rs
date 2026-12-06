//! Pre-allocates the f32 arena backing all forward-pass memory.

/// Owns an over-allocated f32 arena buffer, hides its leading alignment padding, exposes the cacheline-aligned span.
pub struct Arena {
    buf: Vec<f32>,
    start: usize,
    len: usize,
}

impl Arena {
    /// Counts the bytes of one cacheline, the alignment target.
    pub const CACHELINE_BYTES: usize = 64;

    /// Counts the floats per cacheline, the granularity region sizes align to.
    pub const ALIGN_FLOATS: usize = Self::CACHELINE_BYTES / size_of::<f32>();

    /// Allocates `len` usable floats starting on a 64-byte boundary.
    pub fn new(len: usize) -> Self {
        let max_leading_padding = Self::ALIGN_FLOATS - 1;
        let buf = vec![0.0f32; len + max_leading_padding];
        let leading_padding = buf.as_ptr().align_offset(Self::CACHELINE_BYTES);
        Self {
            buf,
            start: leading_padding,
            len,
        }
    }

    /// Rounds a region size up to whole cachelines: `ceil(n_floats / ALIGN_FLOATS) * ALIGN_FLOATS`.
    pub const fn round_up(n_floats: usize) -> usize {
        n_floats.next_multiple_of(Self::ALIGN_FLOATS)
    }

    /// Borrows the aligned floats mutably; all carving starts here.
    pub fn floats_mut(&mut self) -> &mut [f32] {
        &mut self.buf[self.start..self.start + self.len]
    }

    /// Borrows the aligned floats.
    pub fn floats(&self) -> &[f32] {
        &self.buf[self.start..self.start + self.len]
    }
}

/// Poisons a scratch region with NaN in debug builds so stale reads propagate.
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
            let is_all_nan = region.iter().all(|float| float.is_nan());
            assert!(
                is_all_nan,
                "debug builds must fill a poisoned region with NaN"
            );
        } else {
            let is_untouched = region.iter().all(|&float| float == 1.0);
            assert!(
                is_untouched,
                "release builds must leave a poisoned region untouched"
            );
        }
    }
}
