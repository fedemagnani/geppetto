//! Provides fused causal attention variants over an L1 score tile: per-variant scores, row-wise softmax, strip-accumulated values.

use super::Attention;
use crate::arena::poison;
use crate::tensor::FLOATS_IN_VECTOR;
use crate::tensor::exp::exp_f32;
use crate::tensor::inner_product::{InnerProductAutoVec, tree_sum_lanes};
use crate::tensor::linear::{
    PackedStripPanels, matmul_inner_product, matmul_inner_product_tiled_2d,
    matmul_outer_product_tiled_2d,
};
use crate::tensor::{Shape, TensorView, TensorViewMut};

/// Counts key rows grouped per inner register tile.
const KEY_GROUP: usize = 4;

/// Counts NEON vectors accumulated per output strip.
const STRIP_VECS: usize = 4;

/// Owns the head count, hides the L1 score tile carved from scratch, exposes fused causal attention.
pub struct AttentionFused<const QUERY_TILE_ROWS: usize = 4> {
    n_head: usize,
}

impl<const QUERY_TILE_ROWS: usize> Attention for AttentionFused<QUERY_TILE_ROWS> {
    fn new(n_head: usize) -> AttentionFused<QUERY_TILE_ROWS> {
        const {
            let is_non_empty_tile = QUERY_TILE_ROWS > 0;
            assert!(is_non_empty_tile);
        }
        let has_heads = n_head > 0;
        assert!(has_heads, "attention: head count must be non-zero");
        AttentionFused { n_head }
    }

    /// Reserves one query tile of `max_positions` scores.
    fn scratch_len(&self, max_rows: usize, max_positions: usize) -> usize {
        let tile_rows = max_rows.min(QUERY_TILE_ROWS);
        tile_rows * max_positions
    }

    #[hotpath::measure]
    fn eval(
        &self,
        queries: TensorView,
        keys: TensorView,
        values: TensorView,
        out: TensorViewMut,
        scratch: &mut [f32],
    ) {
        attention_scores_inner_tiled_2d_values_outer::<QUERY_TILE_ROWS>(
            queries,
            keys,
            values,
            out,
            scratch,
            self.n_head,
        );
    }
}

/// Attends causally with `Q @ K^T` from `ROWS x 4` tiled inner products and `P @ V` from 16-column outer-product strips.
pub fn attention_scores_inner_tiled_2d_values_outer<const ROWS: usize>(
    queries: TensorView,
    keys: TensorView,
    values: TensorView,
    mut out: TensorViewMut,
    scratch: &mut [f32],
    n_head: usize,
) {
    assert_attention_shapes(queries, values, &out, n_head);
    assert_keys_match_values(keys, values);
    let (n_new, n_kv) = (queries.rows(), keys.rows());
    let n_past = n_kv - n_new;
    let head_dim = queries.cols() / n_head;
    // scale = 1 / sqrt(head_dim)
    let head_dim_sqrt = (head_dim as f32).sqrt();
    let scale = 1.0 / head_dim_sqrt;
    let full_tiles_end = n_new / ROWS * ROWS;

    for head in 0..n_head {
        let head_start = head * head_dim;
        let q_h = queries.column_block(head_start, head_dim);
        let k_h = keys.column_block(head_start, head_dim);
        let v_h = values.column_block(head_start, head_dim);
        let mut out_h = out.column_block(head_start, head_dim);
        for q_start in (0..full_tiles_end).step_by(ROWS) {
            attend_tile_scores_inner_tiled_2d::<ROWS>(
                q_h, k_h, v_h, &mut out_h, q_start, n_past, scale, scratch,
            );
        }
        for q_start in full_tiles_end..n_new {
            attend_tile_scores_inner_tiled_2d::<1>(
                q_h, k_h, v_h, &mut out_h, q_start, n_past, scale, scratch,
            );
        }
    }
}

/// Attends one query tile, scoring its visible keys with `ROWS x 4` tiled inner products.
#[allow(clippy::too_many_arguments)]
fn attend_tile_scores_inner_tiled_2d<const ROWS: usize>(
    q_h: TensorView,
    k_h: TensorView,
    v_h: TensorView,
    out_h: &mut TensorViewMut,
    q_start: usize,
    n_past: usize,
    scale: f32,
    scratch: &mut [f32],
) {
    let n_kv = k_h.rows();
    let tile_end = n_past + q_start + ROWS;
    let max_bound = tile_end.min(n_kv);
    let q_tile = q_h.row_block(q_start, ROWS);
    let k_visible = k_h.row_block(0, max_bound);
    let scores_shape = Shape::new(ROWS, max_bound);
    let scores = &mut scratch[..scores_shape.len()];
    poison(scores);
    let scores_out = TensorViewMut::contiguous(scores, scores_shape);
    matmul_inner_product_tiled_2d::<ROWS, KEY_GROUP>(q_tile, k_visible, scores_out);
    softmax_scores_then_accumulate_values::<ROWS>(
        scores, max_bound, v_h, out_h, q_start, n_past, scale,
    );
}

/// Attends causally with `Q @ K^T` from one autovectorized inner product per score and `P @ V` from 16-column outer-product strips.
pub fn attention_scores_inner_autovec_values_outer<const ROWS: usize>(
    queries: TensorView,
    keys: TensorView,
    values: TensorView,
    mut out: TensorViewMut,
    scratch: &mut [f32],
    n_head: usize,
) {
    assert_attention_shapes(queries, values, &out, n_head);
    assert_keys_match_values(keys, values);
    let (n_new, n_kv) = (queries.rows(), keys.rows());
    let n_past = n_kv - n_new;
    let head_dim = queries.cols() / n_head;
    // scale = 1 / sqrt(head_dim)
    let head_dim_sqrt = (head_dim as f32).sqrt();
    let scale = 1.0 / head_dim_sqrt;
    let full_tiles_end = n_new / ROWS * ROWS;

    for head in 0..n_head {
        let head_start = head * head_dim;
        let q_h = queries.column_block(head_start, head_dim);
        let k_h = keys.column_block(head_start, head_dim);
        let v_h = values.column_block(head_start, head_dim);
        let mut out_h = out.column_block(head_start, head_dim);
        for q_start in (0..full_tiles_end).step_by(ROWS) {
            attend_tile_scores_inner_autovec::<ROWS>(
                q_h, k_h, v_h, &mut out_h, q_start, n_past, scale, scratch,
            );
        }
        for q_start in full_tiles_end..n_new {
            attend_tile_scores_inner_autovec::<1>(
                q_h, k_h, v_h, &mut out_h, q_start, n_past, scale, scratch,
            );
        }
    }
}

/// Attends one query tile, scoring its visible keys with one autovectorized inner product each.
#[allow(clippy::too_many_arguments)]
fn attend_tile_scores_inner_autovec<const ROWS: usize>(
    q_h: TensorView,
    k_h: TensorView,
    v_h: TensorView,
    out_h: &mut TensorViewMut,
    q_start: usize,
    n_past: usize,
    scale: f32,
    scratch: &mut [f32],
) {
    let n_kv = k_h.rows();
    let tile_end = n_past + q_start + ROWS;
    let max_bound = tile_end.min(n_kv);
    let q_tile = q_h.row_block(q_start, ROWS);
    let k_visible = k_h.row_block(0, max_bound);
    let scores_shape = Shape::new(ROWS, max_bound);
    let scores = &mut scratch[..scores_shape.len()];
    poison(scores);
    let scores_out = TensorViewMut::contiguous(scores, scores_shape);
    matmul_inner_product::<InnerProductAutoVec>(q_tile, k_visible, scores_out);
    softmax_scores_then_accumulate_values::<ROWS>(
        scores, max_bound, v_h, out_h, q_start, n_past, scale,
    );
}

/// Attends causally with `Q @ K^T` from `ROWS x 4*N_VECS` outer-product blocks over per-head packed keys and `P @ V` from 16-column outer-product strips.
pub fn attention_scores_outer_packed_k_values_outer<const ROWS: usize, const N_VECS: usize>(
    queries: TensorView,
    packed_keys: &[PackedStripPanels<N_VECS>],
    values: TensorView,
    mut out: TensorViewMut,
    scratch: &mut [f32],
    n_head: usize,
) {
    assert_attention_shapes(queries, values, &out, n_head);
    let n_packed_heads = packed_keys.len();
    assert_eq!(
        n_packed_heads, n_head,
        "attention: one packed key panel set per head, got {n_packed_heads} for {n_head} heads"
    );
    let (n_new, n_kv) = (queries.rows(), values.rows());
    let n_past = n_kv - n_new;
    let head_dim = queries.cols() / n_head;
    // scale = 1 / sqrt(head_dim)
    let head_dim_sqrt = (head_dim as f32).sqrt();
    let scale = 1.0 / head_dim_sqrt;
    let full_tiles_end = n_new / ROWS * ROWS;

    for (head, k_panels) in packed_keys.iter().enumerate() {
        let head_start = head * head_dim;
        let q_h = queries.column_block(head_start, head_dim);
        let v_h = values.column_block(head_start, head_dim);
        let mut out_h = out.column_block(head_start, head_dim);
        for q_start in (0..full_tiles_end).step_by(ROWS) {
            attend_tile_scores_outer_packed_k::<ROWS, N_VECS>(
                q_h, k_panels, v_h, &mut out_h, q_start, n_past, scale, scratch,
            );
        }
        for q_start in full_tiles_end..n_new {
            attend_tile_scores_outer_packed_k::<1, N_VECS>(
                q_h, k_panels, v_h, &mut out_h, q_start, n_past, scale, scratch,
            );
        }
    }
}

/// Attends one query tile, scoring every cached key, future ones included, with outer-product blocks over packed keys.
#[allow(clippy::too_many_arguments)]
fn attend_tile_scores_outer_packed_k<const ROWS: usize, const N_VECS: usize>(
    q_h: TensorView,
    k_panels: &PackedStripPanels<N_VECS>,
    v_h: TensorView,
    out_h: &mut TensorViewMut,
    q_start: usize,
    n_past: usize,
    scale: f32,
    scratch: &mut [f32],
) {
    let n_kv = v_h.rows();
    let q_tile = q_h.row_block(q_start, ROWS);
    let scores_shape = Shape::new(ROWS, n_kv);
    let scores = &mut scratch[..scores_shape.len()];
    poison(scores);
    let scores_out = TensorViewMut::contiguous(scores, scores_shape);
    matmul_outer_product_tiled_2d::<ROWS, N_VECS>(q_tile, k_panels, scores_out);
    softmax_scores_then_accumulate_values::<ROWS>(scores, n_kv, v_h, out_h, q_start, n_past, scale);
}

/// Asserts the causal attention shapes across queries, values and output.
fn assert_attention_shapes(
    queries: TensorView,
    values: TensorView,
    out: &TensorViewMut,
    n_head: usize,
) {
    let n_new = queries.rows();
    let n_embd = queries.cols();
    let n_kv = values.rows();
    let is_head_aligned = n_embd.is_multiple_of(n_head);
    assert!(
        is_head_aligned,
        "attention: width {n_embd} must divide evenly into {n_head} heads"
    );
    let has_cached_prefix = n_kv >= n_new;
    assert!(
        has_cached_prefix,
        "attention: cached rows {n_kv} must cover queries rows {n_new}"
    );
    let values_shape = values.shape();
    let out_shape = out.shape();
    let want_kv_shape = Shape::new(n_kv, n_embd);
    let want_out_shape = Shape::new(n_new, n_embd);
    assert_eq!(
        values_shape, want_kv_shape,
        "attention: values must be {want_kv_shape}, got {values_shape}"
    );
    assert_eq!(
        out_shape, want_out_shape,
        "attention: out must be {want_out_shape}, got {out_shape}"
    );
}

/// Asserts row-major keys share the values' `[n_kv, n_embd]` shape.
fn assert_keys_match_values(keys: TensorView, values: TensorView) {
    let keys_shape = keys.shape();
    let values_shape = values.shape();
    assert_eq!(
        keys_shape, values_shape,
        "attention: keys must be {values_shape}, got {keys_shape}"
    );
}

/// Turns one query tile's raw scores into causal softmax probabilities in place, then accumulates `probs @ V` into the tile's output rows.
#[inline(always)]
fn softmax_scores_then_accumulate_values<const ROWS: usize>(
    scores: &mut [f32],
    scores_width: usize,
    v_h: TensorView,
    out_h: &mut TensorViewMut,
    q_start: usize,
    n_past: usize,
    scale: f32,
) {
    let n_kv = v_h.rows();
    let first_bound = n_past + q_start + 1;
    let shared_bound = first_bound.min(n_kv);
    let tile_end = n_past + q_start + ROWS;
    let max_bound = tile_end.min(n_kv);

    for r in 0..ROWS {
        let causal_end = n_past + q_start + r + 1;
        let row_bound = causal_end.min(n_kv);
        let row_offset = r * scores_width;
        let row_scores = &mut scores[row_offset..row_offset + row_bound];
        softmax_row_in_place(row_scores, scale);
    }

    let shared_probs: [&[f32]; ROWS] = std::array::from_fn(|r| {
        let row_offset = r * scores_width;
        &scores[row_offset..row_offset + shared_bound]
    });
    accumulate_value_strips::<ROWS>(&shared_probs, v_h, out_h, q_start, shared_bound);

    for j in shared_bound..max_bound {
        let v_row = v_h.row(j);
        for r in 0..ROWS {
            let causal_end = n_past + q_start + r + 1;
            let row_bound = causal_end.min(n_kv);
            let is_visible = j < row_bound;
            if is_visible {
                let weight = scores[r * scores_width + j];
                let out_row = out_h.row_mut(q_start + r);
                let out_iter = out_row.iter_mut();
                for (slot, &v_val) in out_iter.zip(v_row) {
                    *slot = v_val.mul_add(weight, *slot);
                }
            }
        }
    }
}

/// Normalizes one score row in place into `softmax(scores * scale)` probabilities.
#[inline(always)]
fn softmax_row_in_place(scores: &mut [f32], scale: f32) {
    // softmax(s)_j = exp((s_j - max) * scale) / sum_l exp((s_l - max) * scale)
    let mut max = f32::NEG_INFINITY;
    for &score in scores.iter() {
        max = max.max(score);
    }
    let is_all_neg_infinity = max == f32::NEG_INFINITY;
    if is_all_neg_infinity {
        scores.fill(0.0);
        return;
    }
    for slot in scores.iter_mut() {
        let shifted_scaled = (*slot - max) * scale;
        *slot = exp_f32(shifted_scaled);
    }
    let sum = sum_row(scores);
    let is_zero_mass = sum <= 0.0;
    if is_zero_mass {
        scores.fill(0.0);
        return;
    }
    let inv_sum = 1.0 / sum;
    for slot in scores.iter_mut() {
        *slot *= inv_sum;
    }
}

/// Sums `row` across four parallel NEON lanes with pairwise horizontal reduction.
#[inline(always)]
fn sum_row(row: &[f32]) -> f32 {
    let (chunks, tail) = row.as_chunks::<FLOATS_IN_VECTOR>();
    let mut lane_sum = [0.0f32; FLOATS_IN_VECTOR];
    for chunk in chunks {
        for lane in 0..FLOATS_IN_VECTOR {
            lane_sum[lane] += chunk[lane];
        }
    }
    let mut sum = tree_sum_lanes(&lane_sum);
    for &value in tail {
        sum += value;
    }
    sum
}

/// Accumulates `probs @ V[..n_visible]` into `out_h` one 16-column register strip at a time.
#[inline(always)]
fn accumulate_value_strips<const ROWS: usize>(
    probs: &[&[f32]; ROWS],
    v_h: TensorView,
    out_h: &mut TensorViewMut,
    q_start: usize,
    n_visible: usize,
) {
    for prob_row in probs {
        let prob_len = prob_row.len();
        assert_eq!(prob_len, n_visible);
    }
    let head_dim = v_h.cols();
    let strip_floats = STRIP_VECS * FLOATS_IN_VECTOR;
    let n_strips = head_dim / strip_floats;
    let tail_start = n_strips * strip_floats;

    for strip_index in 0..n_strips {
        let vec_base = strip_index * STRIP_VECS;
        let mut acc = [[[0.0f32; FLOATS_IN_VECTOR]; STRIP_VECS]; ROWS];
        for j in 0..n_visible {
            let v_row = v_h.row(j);
            let (v_vecs, _v_tail) = v_row.as_chunks::<FLOATS_IN_VECTOR>();
            let v_strip = &v_vecs[vec_base..vec_base + STRIP_VECS];
            let acc_rows = acc.iter_mut();
            for (acc_row, &prob_row) in acc_rows.zip(probs) {
                let weight = prob_row[j];
                let row_vecs = acc_row.iter_mut();
                for (acc_vec, v_vec) in row_vecs.zip(v_strip) {
                    for lane in 0..FLOATS_IN_VECTOR {
                        acc_vec[lane] = v_vec[lane].mul_add(weight, acc_vec[lane]);
                    }
                }
            }
        }
        let finished_rows = acc.iter();
        for (r, acc_row) in finished_rows.enumerate() {
            let out_row = out_h.row_mut(q_start + r);
            let (out_vecs, _out_tail) = out_row.as_chunks_mut::<FLOATS_IN_VECTOR>();
            out_vecs[vec_base..vec_base + STRIP_VECS].copy_from_slice(acc_row);
        }
    }

    let is_strip_aligned = tail_start == head_dim;
    if is_strip_aligned {
        return;
    }
    for r in 0..ROWS {
        let out_row = out_h.row_mut(q_start + r);
        out_row[tail_start..].fill(0.0);
    }
    for j in 0..n_visible {
        let v_row = v_h.row(j);
        let v_tail = &v_row[tail_start..];
        let prob_rows = probs.iter();
        for (r, &prob_row) in prob_rows.enumerate() {
            let weight = prob_row[j];
            let out_row = out_h.row_mut(q_start + r);
            let out_tail_iter = out_row[tail_start..].iter_mut();
            for (slot, &v_val) in out_tail_iter.zip(v_tail) {
                *slot = v_val.mul_add(weight, *slot);
            }
        }
    }
}
