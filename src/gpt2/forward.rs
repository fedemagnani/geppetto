use crate::arena::poison;
use crate::gpt2::attention::multi_head_attention;
use crate::gpt2::{Gpt2Model, Gpt2State, ModelError};
use crate::tensor::layer::{get_rows, norm};
use crate::tensor::{MatMulNtKernel, Shape, TensorView, TensorViewMut, add, gelu};

impl<K: MatMulNtKernel> Gpt2Model<K> {
    /// Forwards `tokens` on top of the state's cached positions, returning the last position's logits.
    #[hotpath::measure]
    pub fn forward<'s>(
        &self,
        state: &'s mut Gpt2State,
        tokens: &[u32],
    ) -> Result<&'s [f32], ModelError> {
        let hparams = self.hparams();
        let weights = self.weights();
        let n_vocab = weights.vocabulary_size();
        let n_embd = hparams.n_embd;

        for &token in tokens {
            let is_token_out_of_vocab = token as usize >= n_vocab;
            if is_token_out_of_vocab {
                return Err(ModelError::TokenOutOfRange { token, n_vocab });
            }
        }

        let n_new = tokens.len();
        let n_past = state.n_past();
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
        let head_dim = hparams.head_dim();
        let qkv_width = 3 * n_embd;

        let (views, mut kv_cache) = state.begin_pass(n_new);

        let mut embeddings = prefix_mut(views.x, n_new, n_embd);
        get_rows(weights.token_embd.view(), tokens, embeddings.reborrow());
        let pos_embd = weights.pos_embd.data();
        let pos_block = &pos_embd[n_past * n_embd..n_kv * n_embd];
        let pos_shape = Shape::new(n_new, n_embd);
        let positions = TensorView::contiguous(pos_block, pos_shape);
        add(embeddings, positions);

        for (layer_index, layer) in weights.layers.iter().enumerate() {
            poison(views.norm_out);
            let residual = prefix(views.x, n_new, n_embd);
            let normed_residual = prefix_mut(views.norm_out, n_new, n_embd);
            norm(
                residual,
                layer.attn_norm_w.view(),
                layer.attn_norm_b.view(),
                hparams.eps,
                normed_residual,
            );

            poison(views.qkv);
            let normed_residual = prefix(views.norm_out, n_new, n_embd);
            let mut qkv = prefix_mut(views.qkv, n_new, qkv_width);
            self.matmul_kernel.matmul_nt(
                normed_residual,
                &layer.attn_qkv_w,
                qkv.reborrow(),
                views.matmul_kernel_scratch,
            );
            add(qkv, layer.attn_qkv_b.view());

            for (new_index, qkv_row) in views.qkv.chunks_exact(qkv_width).take(n_new).enumerate() {
                let k_row = &qkv_row[n_embd..2 * n_embd];
                let v_row = &qkv_row[2 * n_embd..];
                let pos = n_past + new_index;
                kv_cache.write_row_at(layer_index, pos, k_row, v_row);
            }

            let keys = kv_cache.keys(layer_index, n_kv);
            let values = kv_cache.values(layer_index, n_kv);
            multi_head_attention(
                views.qkv,
                keys,
                values,
                views.scores,
                views.attn_out,
                n_new,
                n_past,
                hparams.n_head,
                head_dim,
            );

            poison(views.proj_out);
            let attn_out = prefix(views.attn_out, n_new, n_embd);
            let mut attn_proj = prefix_mut(views.proj_out, n_new, n_embd);
            self.matmul_kernel.matmul_nt(
                attn_out,
                &layer.attn_out_w,
                attn_proj.reborrow(),
                views.matmul_kernel_scratch,
            );
            add(attn_proj, layer.attn_out_b.view());

            let residual = prefix_mut(views.x, n_new, n_embd);
            let attn_proj = prefix(views.proj_out, n_new, n_embd);
            add(residual, attn_proj);

            poison(views.norm_out);
            let residual = prefix(views.x, n_new, n_embd);
            let normed_residual = prefix_mut(views.norm_out, n_new, n_embd);
            norm(
                residual,
                layer.ffn_norm_w.view(),
                layer.ffn_norm_b.view(),
                hparams.eps,
                normed_residual,
            );

            poison(views.ffn_up);
            let normed_residual = prefix(views.norm_out, n_new, n_embd);
            let mut ffn_up = prefix_mut(views.ffn_up, n_new, hparams.n_ff);
            self.matmul_kernel.matmul_nt(
                normed_residual,
                &layer.ffn_up_w,
                ffn_up.reborrow(),
                views.matmul_kernel_scratch,
            );
            add(ffn_up.reborrow(), layer.ffn_up_b.view());
            gelu(ffn_up);

            poison(views.proj_out);
            let ffn_up = prefix(views.ffn_up, n_new, hparams.n_ff);
            let mut ffn_down = prefix_mut(views.proj_out, n_new, n_embd);
            self.matmul_kernel.matmul_nt(
                ffn_up,
                &layer.ffn_down_w,
                ffn_down.reborrow(),
                views.matmul_kernel_scratch,
            );
            add(ffn_down, layer.ffn_down_b.view());

            let residual = prefix_mut(views.x, n_new, n_embd);
            let ffn_down = prefix(views.proj_out, n_new, n_embd);
            add(residual, ffn_down);
        }

        poison(views.norm_out);
        let last_row = &views.x[(n_new - 1) * n_embd..n_new * n_embd];
        let last_row_shape = Shape::new(1, n_embd);
        let last_residual = TensorView::contiguous(last_row, last_row_shape);
        let normed_last_residual = prefix_mut(views.norm_out, 1, n_embd);
        norm(
            last_residual,
            weights.output_norm_w.view(),
            weights.output_norm_b.view(),
            hparams.eps,
            normed_last_residual,
        );

        let normed_last_residual = prefix(views.norm_out, 1, n_embd);
        let logits_out = prefix_mut(views.logits, 1, n_vocab);
        self.matmul_kernel.matmul_nt(
            normed_last_residual,
            &weights.output,
            logits_out,
            views.matmul_kernel_scratch,
        );

        let logits: &'s [f32] = views.logits;
        let logits = &logits[..n_vocab];
        debug_assert!(
            logits.iter().all(|logit| logit.is_finite()),
            "non-finite logits: a scratch region was read before being written"
        );
        Ok(logits)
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
