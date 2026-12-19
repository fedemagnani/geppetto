use super::{Attention, AttentionFused, AttentionMatMulNt, AttentionNaive};
use crate::tensor::matmul_nt::{MatMulNtAutoVecFma, MatMulNtNeonTiled, MatMulNtTiledFma};
use crate::tensor::test::{Rng, assert_close};
use crate::tensor::{Shape, TensorView, TensorViewMut};

#[test]
fn every_attention_agrees_with_the_naive_reference() {
    assert_attention_agrees_with_naive::<AttentionMatMulNt<MatMulNtAutoVecFma>>();
    assert_attention_agrees_with_naive::<AttentionMatMulNt<MatMulNtTiledFma<4, 16>>>();
    assert_attention_agrees_with_naive::<AttentionMatMulNt<MatMulNtNeonTiled<4, 4>>>();
    assert_attention_agrees_with_naive::<AttentionFused<1>>();
    assert_attention_agrees_with_naive::<AttentionFused<2>>();
    assert_attention_agrees_with_naive::<AttentionFused<4>>();
    assert_attention_agrees_with_naive::<AttentionFused<8>>();
}

#[test]
fn fused_tile_never_leaks_future_keys_or_values_into_earlier_queries() {
    // four queries share one QUERY_TILE_ROWS=4 tile; poisoning position 3 with NaN must leave rows 0..3 intact
    let (n_new, n_kv, n_head, head_dim) = (4, 4, 2, 16);
    let n_embd = n_head * head_dim;
    let mut rng = Rng::new(0xCA05A1);
    let q = rng.uniform_vec(n_new * n_embd, 2.0);
    let clean_k = rng.uniform_vec(n_kv * n_embd, 2.0);
    let clean_v = rng.uniform_vec(n_kv * n_embd, 2.0);

    let expected = run_attention::<AttentionNaive>(&q, &clean_k, &clean_v, n_new, n_kv, n_head);

    let mut future_poisoned_k = clean_k;
    let mut future_poisoned_v = clean_v;
    let last_pos_start = 3 * n_embd;
    future_poisoned_k[last_pos_start..].fill(f32::NAN);
    future_poisoned_v[last_pos_start..].fill(f32::NAN);

    let got = run_attention::<AttentionFused<4>>(
        &q,
        &future_poisoned_k,
        &future_poisoned_v,
        n_new,
        n_kv,
        n_head,
    );
    let earlier_rows_len = 3 * n_embd;
    assert_close(
        &got[..earlier_rows_len],
        &expected[..earlier_rows_len],
        1e-4,
        "queries 0..3 in a QUERY_TILE_ROWS=4 tile must never read position 3's key or value",
    );
}

/// Checks `A` against [`AttentionNaive`] across decode, prefill, cached-chunk, and non-multiple-of-tile shapes over strided `q | k | v` queries and NaN-poisoned output/scratch.
fn assert_attention_agrees_with_naive<A: Attention>() {
    let attention_name = std::any::type_name::<A>();
    let mut rng = Rng::new(0xA77E);
    // (n_new, n_kv, n_head, head_dim)
    let shapes = [
        (1, 1, 1, 1),
        (1, 19, 2, 7),
        (1, 70, 4, 64),
        (3, 3, 2, 15),
        (5, 13, 3, 17),
        (9, 41, 4, 64),
        (16, 16, 2, 64),
    ];
    let tolerance = 1e-4;
    for (n_new, n_kv, n_head, head_dim) in shapes {
        let n_embd = n_head * head_dim;
        let q = rng.uniform_vec(n_new * n_embd, 3.0);
        let keys = rng.uniform_vec(n_kv * n_embd, 3.0);
        let values = rng.uniform_vec(n_kv * n_embd, 3.0);
        let got = run_attention::<A>(&q, &keys, &values, n_new, n_kv, n_head);
        let expected = run_attention::<AttentionNaive>(&q, &keys, &values, n_new, n_kv, n_head);
        assert_close(
            &got,
            &expected,
            tolerance,
            format_args!(
                "{attention_name} must match AttentionNaive at n_new={n_new} n_kv={n_kv} n_head={n_head} head_dim={head_dim}"
            ),
        );
    }
}

/// Evaluates `A` with `q` mounted inside a `q | k | v` buffer and both `scratch` and `out` poisoned with NaN.
fn run_attention<A: Attention>(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    n_new: usize,
    n_kv: usize,
    n_head: usize,
) -> Vec<f32> {
    let n_embd = q.len() / n_new;
    let qkv_width = 3 * n_embd;
    let mut qkv = vec![f32::NAN; n_new * qkv_width];
    for (qkv_row, q_row) in qkv.chunks_exact_mut(qkv_width).zip(q.chunks_exact(n_embd)) {
        qkv_row[..n_embd].copy_from_slice(q_row);
    }
    let attention = A::new(n_head);
    let scratch_len = attention.scratch_len(n_new, n_kv);
    let mut scratch = vec![f32::NAN; scratch_len];
    let mut out = vec![f32::NAN; n_new * n_embd];

    let qkv_shape = Shape::new(n_new, qkv_width);
    let kv_shape = Shape::new(n_kv, n_embd);
    let out_shape = Shape::new(n_new, n_embd);
    let qkv_view = TensorView::contiguous(&qkv, qkv_shape);
    let queries = qkv_view.column_block(0, n_embd);
    let keys_view = TensorView::contiguous(keys, kv_shape);
    let values_view = TensorView::contiguous(values, kv_shape);
    let out_view = TensorViewMut::contiguous(&mut out, out_shape);
    attention.eval(queries, keys_view, values_view, out_view, &mut scratch);
    out
}
