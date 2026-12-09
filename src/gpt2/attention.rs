use crate::arena::poison;
use crate::tensor::{
    Shape, TensorView, TensorViewMut, matmul_nn_causal, matmul_nt_naive, softmax_causal,
};

// TODO: temporary until step 4.
/// Computes causal multi-head attention `softmax(q·kᵀ / sqrt(head_dim))·v` per head, the cached prefix being `n_kv - n_new` rows.
#[hotpath::measure]
pub fn multi_head_attention(
    queries: TensorView,
    keys: TensorView,
    values: TensorView,
    scores: &mut [f32],
    mut attn_out: TensorViewMut,
    n_head: usize,
) {
    let (n_new, n_kv) = (queries.rows(), keys.rows());
    let n_past = n_kv - n_new;
    let head_dim = queries.cols() / n_head;
    let head_dim_sqrt = (head_dim as f32).sqrt();
    let scale = 1.0 / head_dim_sqrt;
    let scores_shape = Shape::new(n_new, n_kv);

    for head in 0..n_head {
        let head_start = head * head_dim;
        let q_h = queries.column_block(head_start, head_dim);
        let k_h = keys.column_block(head_start, head_dim);

        poison(scores);
        let scores_prefix = &mut scores[..n_new * n_kv];
        let raw_scores = TensorViewMut::contiguous(scores_prefix, scores_shape);
        matmul_nt_naive(q_h, k_h, raw_scores);
        for score in scores_prefix.iter_mut() {
            *score *= scale;
        }
        let scaled_scores = TensorViewMut::contiguous(scores_prefix, scores_shape);
        softmax_causal(scaled_scores, n_past);

        let v_h = values.column_block(head_start, head_dim);
        let out_h = attn_out.column_block(head_start, head_dim);
        let probs = TensorView::contiguous(&scores[..n_new * n_kv], scores_shape);
        matmul_nn_causal(probs, v_h, out_h, n_past);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Runs attention over fresh scratch, mounting q from a fused `q | k | v` layout whose K/V columns hold junk.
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
        let mut scores = vec![0.0; n_new * n_kv];
        let mut attn_out = vec![0.0; n_new * n_embd];
        let qkv_shape = Shape::new(n_new, 3 * n_embd);
        let kv_shape = Shape::new(n_kv, n_embd);
        let out_shape = Shape::new(n_new, n_embd);
        let qkv_view = TensorView::contiguous(&qkv, qkv_shape);
        let queries = qkv_view.column_block(0, n_embd);
        let keys_view = TensorView::contiguous(keys, kv_shape);
        let values_view = TensorView::contiguous(values, kv_shape);
        let attn_out_view = TensorViewMut::contiguous(&mut attn_out, out_shape);
        multi_head_attention(
            queries,
            keys_view,
            values_view,
            &mut scores,
            attn_out_view,
            n_head,
        );
        attn_out
    }
}
