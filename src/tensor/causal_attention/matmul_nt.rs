//! Provides the unfused attention: per head, a [`MatMulNt`] score product, a causal softmax and a causal `probs @ v`.

use std::marker::PhantomData;

use super::Attention;
use super::matmul_nn_causal::matmul_nn_causal;
use super::softmax::softmax_causal;
use crate::arena::poison;
use crate::tensor::matmul_nt::MatMulNtNaive;
use crate::tensor::{MatMulNt, Shape, TensorView, TensorViewMut};

/// Aliases the unfused naive attention baseline every attention kernel is checked against.
pub type AttentionNaive = AttentionMatMulNt<MatMulNtNaive>;

/// Owns the head count, hides the per-head `[n_new, n_kv]` score buffer carved from scratch, exposes unfused attention over score kernel `M`.
pub struct AttentionMatMulNt<M> {
    n_head: usize,
    _score_kernel: PhantomData<M>,
}

impl<M: MatMulNt> Attention for AttentionMatMulNt<M> {
    fn new(n_head: usize) -> AttentionMatMulNt<M> {
        let has_heads = n_head > 0;
        assert!(has_heads, "attention: head count must be non-zero");
        AttentionMatMulNt {
            n_head,
            _score_kernel: PhantomData,
        }
    }

    /// Returns one head's score buffer, the heads running one at a time: `max_rows * max_positions`.
    fn scratch_len(&self, max_rows: usize, max_positions: usize) -> usize {
        max_rows * max_positions
    }

    #[hotpath::measure]
    fn eval(
        &self,
        queries: TensorView,
        keys: TensorView,
        values: TensorView,
        mut out: TensorViewMut,
        scratch: &mut [f32],
    ) {
        let (n_new, n_kv) = (queries.rows(), keys.rows());
        let n_past = n_kv - n_new;
        let head_dim = queries.cols() / self.n_head;
        // scale = 1 / sqrt(head_dim)
        let head_dim_sqrt = (head_dim as f32).sqrt();
        let scale = 1.0 / head_dim_sqrt;
        let scores_shape = Shape::new(n_new, n_kv);
        let scores_len = scores_shape.len();
        let scores = &mut scratch[..scores_len];

        for head in 0..self.n_head {
            let head_start = head * head_dim;
            let q_h = queries.column_block(head_start, head_dim);
            let k_h = keys.column_block(head_start, head_dim);

            poison(scores);
            let raw_scores = TensorViewMut::contiguous(scores, scores_shape);
            M::matmul_nt(q_h, k_h, raw_scores);
            for score in scores.iter_mut() {
                *score *= scale;
            }
            let scaled_scores = TensorViewMut::contiguous(scores, scores_shape);
            softmax_causal(scaled_scores, n_past);

            let v_h = values.column_block(head_start, head_dim);
            let out_h = out.column_block(head_start, head_dim);
            let probs = TensorView::contiguous(scores, scores_shape);
            matmul_nn_causal(probs, v_h, out_h, n_past);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AttentionMatMulNt;
    use crate::tensor::causal_attention::Attention;
    use crate::tensor::matmul_nt::MatMulNtNaive;
    use crate::tensor::{Shape, TensorView, TensorViewMut};

    #[test]
    fn first_query_attends_only_to_itself() {
        // two positions, one head of dim 2: row 0 (n_past=0) may see only key 0
        let q = [1.0, 0.0, 0.0, 1.0];
        let k = [9.0, 9.0, -9.0, -9.0];
        let v = [1.0, 2.0, 3.0, 4.0];
        let out = attend(&q, &k, &v, 2, 2, 1, 2);
        assert_eq!(
            &out[0..2],
            &[1.0, 2.0],
            "the causal mask must hide later keys from the first query"
        );
    }

    #[test]
    fn decode_step_on_a_grown_cache_uses_the_full_prefix() {
        // n_new=1 on top of n_past=2: equal keys give uniform probs, so the output is the mean value
        let q = [1.0];
        let k = [2.0, 2.0, 2.0];
        let v = [3.0, 6.0, 9.0];
        let out = attend(&q, &k, &v, 1, 3, 1, 1);
        assert!(
            (out[0] - 6.0).abs() < 1e-6,
            "a decode query must attend to every cached position, got {}",
            out[0]
        );
    }

    #[test]
    fn heads_are_independent_column_blocks() {
        // two heads of dim 1, one position: each head's output is its own value
        let out = attend(&[1.0, 1.0], &[2.0, 2.0], &[7.0, 8.0], 1, 1, 2, 1);
        assert_eq!(
            out,
            &[7.0, 8.0],
            "each head must write only its own column block"
        );
    }

    /// Runs attention over NaN-filled scratch, mounting q from a fused `q | k | v` layout whose K/V columns hold junk.
    fn attend(
        q: &[f32],
        keys: &[f32],
        values: &[f32],
        n_new: usize,
        n_kv: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let n_embd = n_head * head_dim;
        let mut qkv = vec![777.0; n_new * 3 * n_embd];
        for (row, q_row) in qkv.chunks_exact_mut(3 * n_embd).zip(q.chunks_exact(n_embd)) {
            row[..n_embd].copy_from_slice(q_row);
        }
        let attention = AttentionMatMulNt::<MatMulNtNaive>::new(n_head);
        let scratch_len = attention.scratch_len(n_new, n_kv);
        let mut scratch = vec![f32::NAN; scratch_len];
        let mut attn_out = vec![0.0; n_new * n_embd];
        let qkv_shape = Shape::new(n_new, 3 * n_embd);
        let kv_shape = Shape::new(n_kv, n_embd);
        let out_shape = Shape::new(n_new, n_embd);
        let qkv_view = TensorView::contiguous(&qkv, qkv_shape);
        let queries = qkv_view.column_block(0, n_embd);
        let keys_view = TensorView::contiguous(keys, kv_shape);
        let values_view = TensorView::contiguous(values, kv_shape);
        let attn_out_view = TensorViewMut::contiguous(&mut attn_out, out_shape);
        attention.eval(queries, keys_view, values_view, attn_out_view, &mut scratch);
        attn_out
    }
}
