//! Holds the per-sequence inference state, so one immutable model can serve many sequences.

use crate::arena::Arena;
use crate::gpt2::HParams;
use crate::gpt2::layout::{Gpt2KvCache, Gpt2Layout, Gpt2Views};

/// Owns one sequence's arena and cached position count, hides the arena layout, exposes per-pass views.
pub struct Gpt2State {
    layout: Gpt2Layout,
    arena: Arena,
    n_past: usize,
}

impl Gpt2State {
    /// Creates a state sized for `hparams`, `n_vocab` logits and `kernel_scratch` matmul scratch floats.
    pub fn new(hparams: HParams, n_vocab: usize, kernel_scratch: usize) -> Gpt2State {
        let layout = Gpt2Layout::new(&hparams, n_vocab, kernel_scratch);
        let arena = Arena::new(layout.total());
        Gpt2State {
            layout,
            arena,
            n_past: 0,
        }
    }

    /// Commits `n_new` positions and carves the arena for their pass: poisoned scratch views plus the KV cache.
    pub(crate) fn begin_pass(&mut self, n_new: usize) -> (Gpt2Views<'_>, Gpt2KvCache<'_>) {
        self.n_past += n_new;
        let (mut scratch, persistent) = self.layout.split(&mut self.arena);
        scratch.poison();
        let views = self.layout.carve_scratch(scratch);
        let kv_cache = self.layout.mount_kv_cache(persistent);
        (views, kv_cache)
    }

    /// Clears all cached positions, reusing the arena as is.
    pub fn clear(&mut self) {
        self.n_past = 0;
    }

    /// Returns the number of past positions stored in the KV cache.
    pub fn n_past(&self) -> usize {
        self.n_past
    }
}
