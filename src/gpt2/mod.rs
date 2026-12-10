//! Runs the GPT-2 model: hyperparameters, weights, and the eager forward pass.

mod error;
mod hparams;
mod layout;
mod operators;
mod sequence;
mod weights;

#[cfg(test)]
pub(crate) mod test;

pub use error::ModelError;
pub use hparams::HParams;
use layout::{Gpt2KvCache, Gpt2ScratchRegions};
pub use operators::{ComposedSlots, CpuNaive, CpuPacked, Gpt2OperatorSlots, Gpt2Operators};
pub use sequence::Gpt2Sequence;
use weights::{Gpt2TransformerWeights, Gpt2Weights};

use crate::arena::poison;
use crate::gguf::GgufFile;
use crate::tensor::attention::Attention;
use crate::tensor::ffn::Ffn;
use crate::tensor::layer::{get_rows, norm};
use crate::tensor::linear::Linear;
use crate::tensor::{Shape, TensorView, TensorViewMut, add};

/// Owns the GPT-2 model's hyperparameters and weights, hides the forward dataflow, exposes `forward`.
pub struct Gpt2Model<O: Gpt2Operators = CpuPacked> {
    hparams: HParams,
    weights: Gpt2Weights<O>,
}

impl<O: Gpt2Operators> Gpt2Model<O> {
    /// Loads the model from a GGUF file, binding its weights into the operators of `O`.
    pub fn from_gguf(file: &GgufFile) -> Result<Gpt2Model<O>, ModelError> {
        let hparams = HParams::from_gguf(file)?;
        let weights = Gpt2Weights::from_gguf(file, &hparams)?;
        Ok(Gpt2Model { hparams, weights })
    }

    /// Creates an empty sequence (arena + KV cache) sized for this model and the scratch its operators ask for.
    pub fn new_sequence(&self) -> Gpt2Sequence {
        let n_vocab = self.weights.n_vocab();
        let n_ctx = self.hparams.n_ctx;
        let operator_scratch_len = self.weights.max_operator_scratch_len(n_ctx);
        Gpt2Sequence::new(self.hparams, n_vocab, operator_scratch_len)
    }

    /// Forwards `tokens` on top of the sequence's cached positions, returning the last position's logits.
    #[hotpath::measure]
    pub fn forward<'s>(
        &self,
        sequence: &'s mut Gpt2Sequence,
        tokens: &[u32],
    ) -> Result<&'s [f32], ModelError> {
        let hparams = self.hparams();
        let weights = &self.weights;
        let n_vocab = weights.n_vocab();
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
        let token_table = weights.token_embd.view();
        get_rows(token_table, tokens, embeddings.reborrow());
        let pos_embd = weights.pos_embd.data();
        let pos_block = &pos_embd[n_past * n_embd..n_kv * n_embd];
        let pos_shape = Shape::new(n_new, n_embd);
        let positions = TensorView::contiguous(pos_block, pos_shape);
        add(embeddings, positions);

        for (layer_index, layer) in weights.layers.iter().enumerate() {
            self.forward_block(
                layer,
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
        let output_norm_w = weights.output_norm_w.view();
        let output_norm_b = weights.output_norm_b.view();
        norm(
            last_residual,
            output_norm_w,
            output_norm_b,
            hparams.eps,
            normed_last_residual,
        );

        let normed_last_residual = prefix(regions.norm_out, 1, n_embd);
        let logits_out = prefix_mut(regions.logits, 1, n_vocab);
        weights
            .output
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
        layer: &Gpt2TransformerWeights<O>,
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
        let attn_norm_w = layer.attn_norm_w.view();
        let attn_norm_b = layer.attn_norm_b.view();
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
        layer.attn_qkv.eval(normed_residual, qkv_out, scratch);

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
        layer
            .attention
            .eval(queries, keys, values, attn_out, scratch);

        poison(regions.proj_out);
        let attn_out = prefix(regions.attn_out, n_new, n_embd);
        let attn_proj = prefix_mut(regions.proj_out, n_new, n_embd);
        let scratch = &mut *regions.operator_scratch;
        layer.attn_out.eval(attn_out, attn_proj, scratch);

        let residual = prefix_mut(regions.residual, n_new, n_embd);
        let attn_proj = prefix(regions.proj_out, n_new, n_embd);
        add(residual, attn_proj);

        poison(regions.norm_out);
        let residual = prefix(regions.residual, n_new, n_embd);
        let normed_residual = prefix_mut(regions.norm_out, n_new, n_embd);
        let ffn_norm_w = layer.ffn_norm_w.view();
        let ffn_norm_b = layer.ffn_norm_b.view();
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
        layer.ffn.eval(normed_residual, ffn_out, scratch);

        let residual = prefix_mut(regions.residual, n_new, n_embd);
        let ffn_out = prefix(regions.proj_out, n_new, n_embd);
        add(residual, ffn_out);
    }

    pub fn hparams(&self) -> &HParams {
        &self.hparams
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
