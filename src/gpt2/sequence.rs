//! Holds one sequence's inference memory, so one immutable model can serve many sequences.

use crate::arena::Arena;
use crate::gpt2::HParams;
use crate::gpt2::layout::{Gpt2KvCache, Gpt2Layout, Gpt2ScratchRegions};

/// Owns one sequence's arena and cached position count, hides the arena layout, exposes per-pass regions.
pub struct Gpt2Sequence {
    layout: Gpt2Layout,
    arena: Arena,
    n_past: usize,
}

impl Gpt2Sequence {
    /// Creates an empty sequence sized for `hparams`, `n_vocab` logits and `operator_scratch_len` floats of operator scratch; reached only through [`Gpt2Model::new_sequence`](crate::gpt2::Gpt2Model::new_sequence).
    pub(super) fn new(
        hparams: HParams,
        n_vocab: usize,
        operator_scratch_len: usize,
    ) -> Gpt2Sequence {
        let layout = Gpt2Layout::new(&hparams, n_vocab, operator_scratch_len);
        let arena = Arena::new(layout.total());
        Gpt2Sequence {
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
