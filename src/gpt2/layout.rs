//! Plans the fixed arena layout of the GPT-2 forward pass.

use crate::arena::Arena;
use crate::gpt2::HParams;
use crate::tensor::{MatMulNtKernel, Shape, TensorView};

/// Holds the arena layout: each region's size in floats, pre-rounded, in carve order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gpt2Layout {
    // scratch partition
    residual: usize,
    norm_out: usize,
    qkv: usize,
    // TODO: temporary until step 4.
    scores: usize,
    attn_out: usize,
    // TODO: temporary until step 3.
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
    // TODO: the `K` generic is temporary until step 2.
    /// Creates the layout, sizing every region from `hparams`, `n_vocab` and the scratch `K` asks for.
    pub fn new<K: MatMulNtKernel>(hparams: &HParams, n_vocab: usize) -> Gpt2Layout {
        let n_ctx = hparams.n_ctx;
        let n_embd = hparams.n_embd;
        let kernel_scratch_len = max_matmul_kernel_scratch_len::<K>(hparams, n_vocab);
        let embd_region = Arena::round_up(n_ctx * n_embd);
        let qkv = Arena::round_up(n_ctx * 3 * n_embd);
        let scores = Arena::round_up(n_ctx * n_ctx);
        let ffn_up = Arena::round_up(n_ctx * hparams.n_ff);
        let logits = Arena::round_up(n_vocab);
        let matmul_kernel_scratch = Arena::round_up(kernel_scratch_len);
        let kv_cache = Arena::round_up(hparams.n_layer * 2 * n_ctx * n_embd);
        Gpt2Layout {
            residual: embd_region,
            norm_out: embd_region,
            qkv,
            scores,
            attn_out: embd_region,
            ffn_up,
            proj_out: embd_region,
            logits,
            matmul_kernel_scratch,
            kv_cache,
            n_ctx,
            n_embd,
        }
    }

    /// Carves the arena into the named scratch regions and the KV cache, asserting they exhaust it exactly.
    pub fn carve<'a>(&self, arena: &'a mut Arena) -> (Gpt2ScratchRegions<'a>, Gpt2KvCache<'a>) {
        let span = arena.floats_mut();
        let span_len = span.len();
        let layout_total = self.total();
        assert_eq!(
            span_len, layout_total,
            "layout: arena span does not match the layout total"
        );
        let (residual, rest) = span.split_at_mut(self.residual);
        let (norm_out, rest) = rest.split_at_mut(self.norm_out);
        let (qkv, rest) = rest.split_at_mut(self.qkv);
        let (scores, rest) = rest.split_at_mut(self.scores);
        let (attn_out, rest) = rest.split_at_mut(self.attn_out);
        let (ffn_up, rest) = rest.split_at_mut(self.ffn_up);
        let (proj_out, rest) = rest.split_at_mut(self.proj_out);
        let (logits, rest) = rest.split_at_mut(self.logits);
        let (matmul_kernel_scratch, kv_data) = rest.split_at_mut(self.matmul_kernel_scratch);
        let regions = Gpt2ScratchRegions {
            residual,
            norm_out,
            qkv,
            scores,
            attn_out,
            ffn_up,
            proj_out,
            logits,
            matmul_kernel_scratch,
        };
        let kv_cache = Gpt2KvCache {
            data: kv_data,
            n_ctx: self.n_ctx,
            n_embd: self.n_embd,
        };
        (regions, kv_cache)
    }

    /// Returns the total float count of the arena this layout needs.
    pub fn total(&self) -> usize {
        self.residual
            + self.norm_out
            + self.qkv
            + self.scores
            + self.attn_out
            + self.ffn_up
            + self.proj_out
            + self.logits
            + self.matmul_kernel_scratch
            + self.kv_cache
    }
}

// TODO: temporary until step 2.
/// Returns the most scratch `K` asks for over the forward pass's five weight matmuls.
fn max_matmul_kernel_scratch_len<K: MatMulNtKernel>(hparams: &HParams, n_vocab: usize) -> usize {
    let (n_ctx, n_embd, n_ff) = (hparams.n_ctx, hparams.n_embd, hparams.n_ff);
    let qkv = (n_ctx, n_embd, 3 * n_embd);
    let attn_out = (n_ctx, n_embd, n_embd);
    let ffn_up = (n_ctx, n_embd, n_ff);
    let ffn_down = (n_ctx, n_ff, n_embd);
    let last_position_logits = (1, n_embd, n_vocab);
    [qkv, attn_out, ffn_up, ffn_down, last_position_logits]
        .into_iter()
        .map(|(m, k, n)| K::scratch_len(m, k, n))
        .fold(0, usize::max)
}

/// Holds the scratch partition's named worst-case regions; each pass mounts regions over their active prefixes.
pub struct Gpt2ScratchRegions<'a> {
    /// Residual stream `[n_ctx, n_embd]`; updated in place only.
    pub residual: &'a mut [f32],
    /// `[n_ctx, n_embd]`; remounted for ln1, ln2, ln_f.
    pub norm_out: &'a mut [f32],
    /// `[n_ctx, 3 * n_embd]`; rows are `q | k | v`.
    pub qkv: &'a mut [f32],
    // TODO: temporary until step 4.
    /// `[n_ctx, n_ctx]`; one head at a time (sequential per-head loop).
    pub scores: &'a mut [f32],
    /// `[n_ctx, n_embd]`; heads write strided column blocks.
    pub attn_out: &'a mut [f32],
    // TODO: temporary until step 3.
    /// `[n_ctx, n_ff]`; gelu applied in place.
    pub ffn_up: &'a mut [f32],
    /// `[n_ctx, n_embd]`; remounted for the attention and FFN-down projections.
    pub proj_out: &'a mut [f32],
    /// `[n_vocab]`, last token only; valid until the next forward call overwrites it.
    pub logits: &'a mut [f32],
    /// Matmul-kernel scratch, worst case over the five weight matmuls; empty if the kernel needs none.
    pub matmul_kernel_scratch: &'a mut [f32],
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

    /// Mounts `layer`'s first `n_kv` keys as a `[n_kv, n_embd]` view.
    pub fn keys(&self, layer: usize, n_kv: usize) -> TensorView<'_> {
        let keys_base = self.layer_base(layer);
        self.mount_rows(keys_base, n_kv)
    }

    /// Mounts `layer`'s first `n_kv` values as a `[n_kv, n_embd]` view.
    pub fn values(&self, layer: usize, n_kv: usize) -> TensorView<'_> {
        let layer_base = self.layer_base(layer);
        let values_base = layer_base + self.n_ctx * self.n_embd;
        self.mount_rows(values_base, n_kv)
    }

    fn mount_rows(&self, base: usize, n_rows: usize) -> TensorView<'_> {
        let shape = Shape::new(n_rows, self.n_embd);
        let rows = &self.data[base..base + shape.len()];
        TensorView::contiguous(rows, shape)
    }

    fn layer_base(&self, layer: usize) -> usize {
        layer * 2 * self.n_ctx * self.n_embd
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use crate::tensor::ops::mul::matmul_nt::MatMulNtPackedNeon;

    const N_VOCAB: usize = 50257;

    #[test]
    fn regions_match_the_dataflow_table() {
        let layout = Gpt2Layout::new::<MatMulNtPackedNeon>(&small(), N_VOCAB);
        let mut arena = Arena::new(layout.total());
        let (regions, kv_cache) = layout.carve(&mut arena);
        let regions = [
            ("kv_cache", kv_cache.data.len(), 12 * 2 * 1024 * 768),
            ("residual", regions.residual.len(), 1024 * 768),
            ("norm_out", regions.norm_out.len(), 1024 * 768),
            ("qkv", regions.qkv.len(), 1024 * 2304),
            ("scores", regions.scores.len(), 1024 * 1024),
            ("attn_out", regions.attn_out.len(), 1024 * 768),
            ("ffn_up", regions.ffn_up.len(), 1024 * 3072),
            ("proj_out", regions.proj_out.len(), 1024 * 768),
            // n_vocab is not a multiple of 16: it rounds up
            ("logits", regions.logits.len(), 50272),
            // the packed kernel pads one activation copy, widest at ffn_down's k = n_ff
            (
                "matmul_kernel_scratch",
                regions.matmul_kernel_scratch.len(),
                1024 * 3072,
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
        let layout = Gpt2Layout::new::<MatMulNtPackedNeon>(&odd_hparams, 11);
        let mut arena = Arena::new(layout.total());
        let (regions, kv_cache) = layout.carve(&mut arena);
        let regions: [&[f32]; 10] = [
            regions.residual,
            regions.norm_out,
            regions.qkv,
            regions.scores,
            regions.attn_out,
            regions.ffn_up,
            regions.proj_out,
            regions.logits,
            regions.matmul_kernel_scratch,
            kv_cache.data,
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
