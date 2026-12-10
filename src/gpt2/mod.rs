//! Runs the GPT-2 model: hyperparameters, weights, and the eager forward pass.

mod error;
mod hparams;
mod layout;
mod load;
mod operators;
mod sequence;

#[cfg(test)]
pub(crate) mod test;

pub use error::ModelError;
pub use hparams::HParams;
use layout::{Gpt2KvCache, Gpt2ScratchRegions};
pub use operators::{ComposedSlots, CpuNaive, CpuPacked, Gpt2OperatorSlots, Gpt2Operators};
pub use sequence::Gpt2Sequence;

use crate::arena::poison;
use crate::tensor::attention::Attention;
use crate::tensor::ffn::Ffn;
use crate::tensor::linear::Linear;
use crate::tensor::{Shape, TensorView, TensorViewMut, WeightTensor, add, get_rows, norm};

/// Owns the GPT-2 hyperparameters, raw embeddings and norms, and bound operators, hides the forward dataflow, exposes `forward`.
pub struct Gpt2Model<O: Gpt2Operators = CpuPacked> {
    hparams: HParams,
    /// Token embeddings `[n_vocab, n_embd]`, kept raw for the row lookup.
    token_embd: WeightTensor,
    /// Positional embeddings `[n_ctx, n_embd]`, added to the token embeddings.
    pos_embd: WeightTensor,
    output_norm_w: WeightTensor,
    output_norm_b: WeightTensor,
    /// Bias-free unembedding `[n_vocab, n_embd]`, tied to `token_embd` when the file omits `output.weight`.
    unembed: O::Linear,
    /// Transformer blocks, in evaluation order.
    blocks: Vec<Gpt2TransformerBlock<O>>,
}

/// Holds one transformer block: its norm weights and its operators of `O`, the projections and feed-forward block bound to their weights.
struct Gpt2TransformerBlock<O: Gpt2Operators> {
    attn_norm_w: WeightTensor,
    attn_norm_b: WeightTensor,
    attn_qkv: O::Linear,
    attention: O::Attention,
    attn_out: O::Linear,
    ffn_norm_w: WeightTensor,
    ffn_norm_b: WeightTensor,
    ffn: O::Ffn,
}

impl<O: Gpt2Operators> Gpt2Model<O> {
    /// Creates an empty sequence (arena + KV cache) sized for this model and the scratch its operators ask for.
    pub fn new_sequence(&self) -> Gpt2Sequence {
        let n_vocab = self.n_vocab();
        let n_ctx = self.hparams.n_ctx;
        let operator_scratch_len = self.max_operator_scratch_len(n_ctx);
        Gpt2Sequence::new(self.hparams, n_vocab, operator_scratch_len)
    }

    /// Returns the most scratch any operator asks for: `n_ctx` rows (and positions, for attention) per block operator, one row for the last-position unembed.
    fn max_operator_scratch_len(&self, n_ctx: usize) -> usize {
        let unembed_scratch_len = self.unembed.scratch_len(1);
        let block_scratch_lens = self.blocks.iter().flat_map(|block| {
            [
                block.attn_qkv.scratch_len(n_ctx),
                block.attention.scratch_len(n_ctx, n_ctx),
                block.attn_out.scratch_len(n_ctx),
                block.ffn.scratch_len(n_ctx),
            ]
        });
        block_scratch_lens.fold(unembed_scratch_len, usize::max)
    }

    /// Forwards `tokens` on top of the sequence's cached positions, returning the last position's logits.
    #[hotpath::measure]
    pub fn forward<'s>(
        &self,
        sequence: &'s mut Gpt2Sequence,
        tokens: &[u32],
    ) -> Result<&'s [f32], ModelError> {
        let hparams = self.hparams();
        let n_vocab = self.n_vocab();
        let n_embd = hparams.n_embd;

        for &token in tokens {
            let is_token_out_of_vocab = token as usize >= n_vocab;
            if is_token_out_of_vocab {
                return Err(ModelError::TokenOutOfRange { token, n_vocab });
            }
        }

        let n_new = tokens.len();
        let n_past = sequence.n_past();
        let is_context_overflow = n_past + n_new > hparams.n_ctx;
        if is_context_overflow {
            return Err(ModelError::ContextOverflow {
                n_past,
                n_new,
                n_ctx: hparams.n_ctx,
            });
        }

        let has_no_new_tokens = n_new == 0;
        if has_no_new_tokens {
            return Ok(&[]);
        }

        let n_kv = n_past + n_new;

        sequence.advance(n_new);
        let (mut regions, mut kv_cache) = sequence.carve();

        let mut embeddings = prefix_mut(regions.residual, n_new, n_embd);
        let token_table = self.token_embd.view();
        get_rows(token_table, tokens, embeddings.reborrow());
        let pos_embd = self.pos_embd.data();
        let pos_block = &pos_embd[n_past * n_embd..n_kv * n_embd];
        let pos_shape = Shape::new(n_new, n_embd);
        let positions = TensorView::contiguous(pos_block, pos_shape);
        add(embeddings, positions);

        for (layer_index, block) in self.blocks.iter().enumerate() {
            self.forward_block(
                block,
                layer_index,
                &mut regions,
                &mut kv_cache,
                n_past,
                n_new,
            );
        }

        poison(regions.norm_out);
        let last_row = &regions.residual[(n_new - 1) * n_embd..n_new * n_embd];
        let last_row_shape = Shape::new(1, n_embd);
        let last_residual = TensorView::contiguous(last_row, last_row_shape);
        let normed_last_residual = prefix_mut(regions.norm_out, 1, n_embd);
        let output_norm_w = self.output_norm_w.view();
        let output_norm_b = self.output_norm_b.view();
        norm(
            last_residual,
            output_norm_w,
            output_norm_b,
            hparams.eps,
            normed_last_residual,
        );

        let normed_last_residual = prefix(regions.norm_out, 1, n_embd);
        let logits_out = prefix_mut(regions.logits, 1, n_vocab);
        self.unembed
            .eval(normed_last_residual, logits_out, regions.operator_scratch);

        let logits: &'s [f32] = regions.logits;
        let logits = &logits[..n_vocab];
        debug_assert!(
            logits.iter().all(|logit| logit.is_finite()),
            "non-finite logits: a scratch region was read before being written"
        );
        Ok(logits)
    }

    /// Forwards one transformer block in place on the residual stream, appending its new keys and values to the cache.
    fn forward_block(
        &self,
        block: &Gpt2TransformerBlock<O>,
        layer_index: usize,
        regions: &mut Gpt2ScratchRegions<'_>,
        kv_cache: &mut Gpt2KvCache<'_>,
        n_past: usize,
        n_new: usize,
    ) {
        let hparams = self.hparams();
        let n_embd = hparams.n_embd;
        let n_kv = n_past + n_new;
        let qkv_width = 3 * n_embd;

        poison(regions.norm_out);
        let residual = prefix(regions.residual, n_new, n_embd);
        let normed_residual = prefix_mut(regions.norm_out, n_new, n_embd);
        let attn_norm_w = block.attn_norm_w.view();
        let attn_norm_b = block.attn_norm_b.view();
        norm(
            residual,
            attn_norm_w,
            attn_norm_b,
            hparams.eps,
            normed_residual,
        );

        poison(regions.qkv);
        let normed_residual = prefix(regions.norm_out, n_new, n_embd);
        let qkv_out = prefix_mut(regions.qkv, n_new, qkv_width);
        let scratch = &mut *regions.operator_scratch;
        block.attn_qkv.eval(normed_residual, qkv_out, scratch);

        let qkv = prefix(regions.qkv, n_new, qkv_width);
        for new_index in 0..n_new {
            let qkv_row = qkv.row(new_index);
            let k_row = &qkv_row[n_embd..2 * n_embd];
            let v_row = &qkv_row[2 * n_embd..];
            let pos = n_past + new_index;
            kv_cache.write_row_at(layer_index, pos, k_row, v_row);
        }

        poison(regions.attn_out);
        let queries = qkv.column_block(0, n_embd);
        let keys = kv_cache.keys(layer_index, n_kv);
        let values = kv_cache.values(layer_index, n_kv);
        let attn_out = prefix_mut(regions.attn_out, n_new, n_embd);
        let scratch = &mut *regions.operator_scratch;
        block
            .attention
            .eval(queries, keys, values, attn_out, scratch);

        poison(regions.proj_out);
        let attn_out = prefix(regions.attn_out, n_new, n_embd);
        let attn_proj = prefix_mut(regions.proj_out, n_new, n_embd);
        let scratch = &mut *regions.operator_scratch;
        block.attn_out.eval(attn_out, attn_proj, scratch);

        let residual = prefix_mut(regions.residual, n_new, n_embd);
        let attn_proj = prefix(regions.proj_out, n_new, n_embd);
        add(residual, attn_proj);

        poison(regions.norm_out);
        let residual = prefix(regions.residual, n_new, n_embd);
        let normed_residual = prefix_mut(regions.norm_out, n_new, n_embd);
        let ffn_norm_w = block.ffn_norm_w.view();
        let ffn_norm_b = block.ffn_norm_b.view();
        norm(
            residual,
            ffn_norm_w,
            ffn_norm_b,
            hparams.eps,
            normed_residual,
        );

        poison(regions.proj_out);
        let normed_residual = prefix(regions.norm_out, n_new, n_embd);
        let ffn_out = prefix_mut(regions.proj_out, n_new, n_embd);
        let scratch = &mut *regions.operator_scratch;
        block.ffn.eval(normed_residual, ffn_out, scratch);

        let residual = prefix_mut(regions.residual, n_new, n_embd);
        let ffn_out = prefix(regions.proj_out, n_new, n_embd);
        add(residual, ffn_out);
    }

    pub fn hparams(&self) -> &HParams {
        &self.hparams
    }

    /// Returns the vocabulary size, the token embedding's row count.
    fn n_vocab(&self) -> usize {
        self.token_embd.rows()
    }
}

/// Mounts the `[rows, cols]` active prefix of a scratch region, never the whole worst-case carve.
fn prefix(region: &[f32], rows: usize, cols: usize) -> TensorView<'_> {
    let shape = Shape::new(rows, cols);
    TensorView::contiguous(&region[..rows * cols], shape)
}

/// Mounts the `[rows, cols]` active prefix of a scratch region for writing.
fn prefix_mut(region: &mut [f32], rows: usize, cols: usize) -> TensorViewMut<'_> {
    let shape = Shape::new(rows, cols);
    TensorViewMut::contiguous(&mut region[..rows * cols], shape)
}
