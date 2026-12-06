use crate::arena::poison;
use crate::tensor::{
    Shape, TensorView, TensorViewMut, matmul_nn_causal, matmul_nt, softmax_causal,
};

/// Computes causal multi-head attention `softmax(q·kᵀ / sqrt(head_dim))·v` per head, over arena regions.
#[hotpath::measure]
#[allow(clippy::too_many_arguments)]
pub fn multi_head_attention(
    qkv: &[f32],
    keys: &[f32],
    values: &[f32],
    scores: &mut [f32],
    attn_out: &mut [f32],
    n_new: usize,
    n_past: usize,
    n_head: usize,
    head_dim: usize,
) {
    let n_embd = n_head * head_dim;
    let qkv_width = 3 * n_embd;
    let n_kv = n_past + n_new;
    let head_dim_sqrt = (head_dim as f32).sqrt();
    let scale = 1.0 / head_dim_sqrt;

    // poisoned once: heads write disjoint column blocks of attn_out
    poison(attn_out);

    for head in 0..n_head {
        let head_offset = head * head_dim;
        let head_shape = |rows: usize| Shape::new(rows, head_dim);

        let q_shape = head_shape(n_new);
        let q_block_len = q_shape.strided_len(qkv_width);
        let q_block = &qkv[head_offset..head_offset + q_block_len];
        let q_h = TensorView::strided(q_block, q_shape, qkv_width);
        let kv_shape = head_shape(n_kv);
        let kv_block_len = kv_shape.strided_len(n_embd);
        let k_block = &keys[head_offset..head_offset + kv_block_len];
        let k_h = TensorView::strided(k_block, kv_shape, n_embd);

        poison(scores);
        let scores_prefix = &mut scores[..n_new * n_kv];
        let scores_shape = Shape::new(n_new, n_kv);
        let raw_scores = TensorViewMut::contiguous(scores_prefix, scores_shape);
        matmul_nt(q_h, k_h, raw_scores);
        for (row_index, row) in scores_prefix.chunks_exact_mut(n_kv).enumerate() {
            // causal mask: query row i sees only the first n_past + i + 1 keys
            let n_visible_keys = (n_past + row_index + 1).min(n_kv);
            for score in &mut row[..n_visible_keys] {
                *score *= scale;
            }
        }
        let scaled_scores = TensorViewMut::contiguous(scores_prefix, scores_shape);
        softmax_causal(scaled_scores, n_past);

        let v_block = &values[head_offset..head_offset + kv_block_len];
        let v_h = TensorView::strided(v_block, kv_shape, n_embd);
        let out_block_len = q_shape.strided_len(n_embd);
        let out_block = &mut attn_out[head_offset..head_offset + out_block_len];
        let out_h = TensorViewMut::strided(out_block, q_shape, n_embd);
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

    /// Runs attention over fresh scratch, padding q into a fused `q | k | v` layout whose K/V columns hold junk.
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
        let n_past = n_kv - n_new;
        multi_head_attention(
            &qkv,
            keys,
            values,
            &mut scores,
            &mut attn_out,
            n_new,
            n_past,
            n_head,
            head_dim,
        );
        attn_out
    }
}
