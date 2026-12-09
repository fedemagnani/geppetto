//! Holds the per-sequence inference state, so one immutable model can serve many sequences.

use crate::arena::Arena;
use crate::gpt2::HParams;
use crate::gpt2::layout::{Gpt2KvCache, Gpt2Layout, Gpt2ScratchRegions};
use crate::tensor::MatMulNtKernel;

/// Owns one sequence's arena and cached position count, hides the arena layout, exposes per-pass regions.
pub struct Gpt2State {
    layout: Gpt2Layout,
    arena: Arena,
    n_past: usize,
}

impl Gpt2State {
    // TODO: the `K` generic is temporary until step 2.
    /// Creates a state sized for `hparams`, `n_vocab` logits and the matmul scratch `K` asks for.
    pub fn new<K: MatMulNtKernel>(hparams: HParams, n_vocab: usize) -> Gpt2State {
        let layout = Gpt2Layout::new::<K>(&hparams, n_vocab);
        let arena = Arena::new(layout.total());
        Gpt2State {
            layout,
            arena,
            n_past: 0,
        }
    }

    /// Commits `n_new` more positions to the KV cache.
    pub(crate) fn advance(&mut self, n_new: usize) {
        self.n_past += n_new;
    }

    /// Carves the arena into this pass's scratch regions and the KV cache.
    pub(crate) fn carve(&mut self) -> (Gpt2ScratchRegions<'_>, Gpt2KvCache<'_>) {
        self.layout.carve(&mut self.arena)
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
