//! Per-sequence inference state: the arena, its layout, and the KV position
//! count. The model stays immutable during a forward pass -- everything a
//! pass writes lives here, so two sequences over one model are two states.

use crate::arena::Arena;
use crate::gpt2::HParams;
use crate::gpt2::layout::{Gpt2KvCache, Gpt2Layout, Gpt2Views};

pub struct Gpt2State {
    /// Stored once here, never rebuilt per call: a rebuilt layout with a
    /// tweaked size would silently relocate the KV cache under the data.
    layout: Gpt2Layout,
    arena: Arena,
    n_past: usize,
}

impl Gpt2State {
    /// `kernel_scratch` is the worst-case float count the model's matmul
    /// kernel needs per call, already maxed over its call shapes -- a plain
    /// size, so state and layout stay kernel-agnostic.
    pub fn new(hp: HParams, n_vocab: usize, kernel_scratch: usize) -> Gpt2State {
        let layout = Gpt2Layout::new(&hp, n_vocab, kernel_scratch);
        let arena = Arena::new(layout.total());
        Gpt2State {
            layout,
            arena,
            n_past: 0,
        }
    }

    /// Positions stored in the KV cache; what the next pass builds on.
    pub fn n_past(&self) -> usize {
        self.n_past
    }

    /// Forgets all cached positions, reusing the arena as is.
    pub fn clear(&mut self) {
        self.n_past = 0;
    }

    /// Commits `n_new` positions and carves the arena for their pass: poisoned scratch views plus the KV cache.
    pub(crate) fn begin_pass(&mut self, n_new: usize) -> (Gpt2Views<'_>, Gpt2KvCache<'_>) {
        self.n_past += n_new;
        let (mut scratch, persistent) = self.layout.split(&mut self.arena);
        scratch.poison();
        let views = self.layout.carve_scratch(scratch);
        let kv = self.layout.mount_kv_cache(persistent);
        (views, kv)
    }
}
