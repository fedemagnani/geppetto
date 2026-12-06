//! Plans the fixed arena layout of the GPT-2 forward pass.

use crate::arena::{Arena, poison};
use crate::gpt2::HParams;

/// Wraps the scratch partition, obtainable only from [`Gpt2Layout::split`].
pub struct Gpt2Scratch<'a>(&'a mut [f32]);

impl Gpt2Scratch<'_> {
    /// Poisons the whole scratch partition with NaN in debug builds.
    pub fn poison(&mut self) {
        poison(self.0);
    }
}

/// Wraps the persistent partition holding the KV cache, obtainable only from [`Gpt2Layout::split`].
pub struct Gpt2Persistent<'a>(&'a mut [f32]);

#[cfg(test)]
impl Gpt2Persistent<'_> {
    fn floats(&self) -> &[f32] {
        self.0
    }
}

/// Addresses the persistent partition as the single-sequence KV cache.
pub struct Gpt2KvCache<'a> {
    data: &'a mut [f32],
    n_ctx: usize,
    n_embd: usize,
}

impl Gpt2KvCache<'_> {
    /// Writes one position's key and value rows for `layer` at `pos`.
    pub fn write_row_at(&mut self, layer: usize, pos: usize, k_row: &[f32], v_row: &[f32]) {
        assert!(pos < self.n_ctx, "kv: position {pos} beyond n_ctx");
        assert_eq!(k_row.len(), self.n_embd, "kv: key width");
        assert_eq!(v_row.len(), self.n_embd, "kv: value width");
        let layer_base = self.layer_base(layer);
        let k_at = layer_base + pos * self.n_embd;
        let v_at = k_at + self.n_ctx * self.n_embd;
        self.data[k_at..k_at + self.n_embd].copy_from_slice(k_row);
        self.data[v_at..v_at + self.n_embd].copy_from_slice(v_row);
    }

    /// Returns `layer`'s first `n_kv` keys as a row-major `[n_kv, n_embd]` slice.
    pub fn keys(&self, layer: usize, n_kv: usize) -> &[f32] {
        let keys_base = self.layer_base(layer);
        &self.data[keys_base..keys_base + n_kv * self.n_embd]
    }

    /// Returns `layer`'s first `n_kv` values as a row-major `[n_kv, n_embd]` slice.
    pub fn values(&self, layer: usize, n_kv: usize) -> &[f32] {
        let layer_base = self.layer_base(layer);
        let values_base = layer_base + self.n_ctx * self.n_embd;
        &self.data[values_base..values_base + n_kv * self.n_embd]
    }

    fn layer_base(&self, layer: usize) -> usize {
        layer * 2 * self.n_ctx * self.n_embd
    }
}

/// Holds the scratch partition's named worst-case regions; each pass mounts views over their active prefixes.
pub struct Gpt2Views<'a> {
    /// Residual stream `[n_ctx, n_embd]`; updated in place only.
    pub x: &'a mut [f32],
    /// `[n_ctx, n_embd]`; remounted for ln1, ln2, ln_f.
    pub norm_out: &'a mut [f32],
    /// `[n_ctx, 3 * n_embd]`; rows are `q | k | v`.
    pub qkv: &'a mut [f32],
    /// `[n_ctx, n_ctx]`; one head at a time (sequential per-head loop).
    pub scores: &'a mut [f32],
    /// `[n_ctx, n_embd]`; heads write strided column blocks.
    pub attn_out: &'a mut [f32],
    /// `[n_ctx, n_ff]`; gelu applied in place.
    pub ffn_up: &'a mut [f32],
    /// `[n_ctx, n_embd]`; remounted for the attention and FFN-down projections.
    pub proj_out: &'a mut [f32],
    /// `[n_vocab]`, last token only; valid until the next forward call overwrites it.
    pub logits: &'a mut [f32],
    /// Matmul-kernel scratch, worst case over the five weight matmuls; empty if the kernel needs none.
    pub matmul_kernel_scratch: &'a mut [f32],
}

/// Holds the arena layout: each region's size in floats, pre-rounded, in carve order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gpt2Layout {
    // scratch partition
    x: usize,
    norm_out: usize,
    qkv: usize,
    scores: usize,
    attn_out: usize,
    ffn_up: usize,
    proj_out: usize,
    logits: usize,
    matmul_kernel_scratch: usize,
    // persistent partition
    kv_cache: usize,
    n_ctx: usize,
    n_embd: usize,
}

impl Gpt2Layout {
    /// Creates the layout, sizing every region from `hparams`, `n_vocab` and the kernel's scratch float count.
    pub fn new(hparams: &HParams, n_vocab: usize, matmul_kernel_scratch: usize) -> Gpt2Layout {
        let n_ctx = hparams.n_ctx;
        let n_embd = hparams.n_embd;
        Gpt2Layout {
            x: Arena::round_up(n_ctx * n_embd),
            norm_out: Arena::round_up(n_ctx * n_embd),
            qkv: Arena::round_up(n_ctx * 3 * n_embd),
            scores: Arena::round_up(n_ctx * n_ctx),
            attn_out: Arena::round_up(n_ctx * n_embd),
            ffn_up: Arena::round_up(n_ctx * hparams.n_ff),
            proj_out: Arena::round_up(n_ctx * n_embd),
            logits: Arena::round_up(n_vocab),
            matmul_kernel_scratch: Arena::round_up(matmul_kernel_scratch),
            kv_cache: Arena::round_up(hparams.n_layer * 2 * n_ctx * n_embd),
            n_ctx,
            n_embd,
        }
    }

    /// Splits the arena's aligned span into its scratch and persistent partitions.
    pub fn split<'a>(&self, arena: &'a mut Arena) -> (Gpt2Scratch<'a>, Gpt2Persistent<'a>) {
        let span = arena.floats_mut();
        let span_len = span.len();
        let layout_total = self.total();
        assert_eq!(
            span_len, layout_total,
            "layout: arena span does not match the layout total"
        );
        let scratch_total = self.scratch_total();
        let (scratch, persistent) = span.split_at_mut(scratch_total);
        (Gpt2Scratch(scratch), Gpt2Persistent(persistent))
    }

    /// Carves the scratch partition into its named regions, asserting they exhaust it exactly.
    pub fn carve_scratch<'a>(&self, scratch: Gpt2Scratch<'a>) -> Gpt2Views<'a> {
        let (x, rest) = scratch.0.split_at_mut(self.x);
        let (norm_out, rest) = rest.split_at_mut(self.norm_out);
        let (qkv, rest) = rest.split_at_mut(self.qkv);
        let (scores, rest) = rest.split_at_mut(self.scores);
        let (attn_out, rest) = rest.split_at_mut(self.attn_out);
        let (ffn_up, rest) = rest.split_at_mut(self.ffn_up);
        let (proj_out, rest) = rest.split_at_mut(self.proj_out);
        let (logits, rest) = rest.split_at_mut(self.logits);
        let (matmul_kernel_scratch, rest) = rest.split_at_mut(self.matmul_kernel_scratch);
        assert!(rest.is_empty(), "carve must exhaust the scratch partition");
        Gpt2Views {
            x,
            norm_out,
            qkv,
            scores,
            attn_out,
            ffn_up,
            proj_out,
            logits,
            matmul_kernel_scratch,
        }
    }

    /// Mounts the KV cache over the persistent partition: per layer, `[n_ctx, n_embd]` keys then values.
    pub fn mount_kv_cache<'a>(&self, persistent: Gpt2Persistent<'a>) -> Gpt2KvCache<'a> {
        Gpt2KvCache {
            data: persistent.0,
            n_ctx: self.n_ctx,
            n_embd: self.n_embd,
        }
    }

    /// Returns the total float count of the arena this layout needs.
    pub fn total(&self) -> usize {
        self.scratch_total() + self.kv_cache
    }

    /// Returns the float count of the scratch partition.
    pub fn scratch_total(&self) -> usize {
        self.x
            + self.norm_out
            + self.qkv
            + self.scores
            + self.attn_out
            + self.ffn_up
            + self.proj_out
            + self.logits
            + self.matmul_kernel_scratch
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;

    const N_VOCAB: usize = 50257;

    /// Kernel scratch ask, deliberately not a multiple of [`Arena::ALIGN_FLOATS`] to exercise the round-up.
    const KERNEL_SCRATCH: usize = 1000;

    #[test]
    fn regions_match_the_dataflow_table() {
        let layout = Gpt2Layout::new(&small(), N_VOCAB, KERNEL_SCRATCH);
        let mut arena = Arena::new(layout.total());
        let (scratch, persistent) = layout.split(&mut arena);
        let kv_cache_len = persistent.floats().len();
        let views = layout.carve_scratch(scratch);
        let regions = [
            ("kv_cache", kv_cache_len, 12 * 2 * 1024 * 768),
            ("x", views.x.len(), 1024 * 768),
            ("norm_out", views.norm_out.len(), 1024 * 768),
            ("qkv", views.qkv.len(), 1024 * 2304),
            ("scores", views.scores.len(), 1024 * 1024),
            ("attn_out", views.attn_out.len(), 1024 * 768),
            ("ffn_up", views.ffn_up.len(), 1024 * 3072),
            ("proj_out", views.proj_out.len(), 1024 * 768),
            // n_vocab and the kernel ask are not multiples of 16: both round up
            ("logits", views.logits.len(), 50272),
            (
                "matmul_kernel_scratch",
                views.matmul_kernel_scratch.len(),
                1008,
            ),
        ];
        for (name, actual_len, expected_len) in regions {
            assert_eq!(
                actual_len, expected_len,
                "region {name} must match the dataflow table"
            );
        }
    }

    #[test]
    fn every_region_start_is_cacheline_aligned() {
        // odd hparams force rounding on every region
        let odd_hparams = HParams {
            n_ctx: 3,
            n_embd: 5,
            n_ff: 7,
            n_head: 1,
            n_layer: 2,
            eps: 1e-5,
        };
        let layout = Gpt2Layout::new(&odd_hparams, 11, 13);
        let mut arena = Arena::new(layout.total());
        let (scratch, persistent) = layout.split(&mut arena);
        let views = layout.carve_scratch(scratch);
        let regions: [&[f32]; 10] = [
            views.x,
            views.norm_out,
            views.qkv,
            views.scores,
            views.attn_out,
            views.ffn_up,
            views.proj_out,
            views.logits,
            views.matmul_kernel_scratch,
            persistent.floats(),
        ];
        for (region_index, region) in regions.iter().enumerate() {
            let addr = region.as_ptr() as usize;
            assert_eq!(
                addr % Arena::CACHELINE_BYTES,
                0,
                "region {region_index} must start on a cacheline boundary"
            );
            let spans_whole_cachelines = region.len().is_multiple_of(Arena::ALIGN_FLOATS);
            assert!(
                spans_whole_cachelines,
                "region {region_index} must span whole cachelines so the next one stays aligned"
            );
        }
    }

    #[test]
    #[should_panic(expected = "does not match the layout total")]
    fn split_rejects_a_mismatched_span() {
        let layout = Gpt2Layout::new(&small(), N_VOCAB, KERNEL_SCRATCH);
        let mut arena = Arena::new(layout.total() + Arena::ALIGN_FLOATS);
        let _partitions = layout.split(&mut arena);
    }

    /// Returns GPT-2 small's hyperparameters, the shapes the dataflow table is written in.
    fn small() -> HParams {
        HParams {
            n_ctx: 1024,
            n_embd: 768,
            n_ff: 3072,
            n_head: 12,
            n_layer: 12,
            eps: 1e-5,
        }
    }
}
