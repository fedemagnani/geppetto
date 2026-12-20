//! Provides fused causal attention over an L1 score tile: tiled scores, row-wise softmax, strip-accumulated values.

use super::Attention;
use crate::arena::poison;
use crate::tensor::FLOATS_IN_VECTOR;
use crate::tensor::exp::exp_f32;
use crate::tensor::inner_product::tree_sum_lanes;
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
        mut out: TensorViewMut,
        scratch: &mut [f32],
    ) {
        let n_new = queries.rows();
        let n_embd = queries.cols();
        let n_kv = keys.rows();
        assert_attention_shapes(queries, keys, values, &out, self.n_head);

        let n_past = n_kv - n_new;
        let head_dim = n_embd / self.n_head;
        // scale = 1 / sqrt(head_dim)
        let head_dim_sqrt = (head_dim as f32).sqrt();
        let scale = 1.0 / head_dim_sqrt;

        let full_tiles = n_new / QUERY_TILE_ROWS;
        let remainder_start = full_tiles * QUERY_TILE_ROWS;

        for head in 0..self.n_head {
            let head_start = head * head_dim;
            let q_h = queries.column_block(head_start, head_dim);
            let k_h = keys.column_block(head_start, head_dim);
            let v_h = values.column_block(head_start, head_dim);
            let mut out_h = out.column_block(head_start, head_dim);

            for tile_index in 0..full_tiles {
                let q_start = tile_index * QUERY_TILE_ROWS;
                attend_query_tile::<QUERY_TILE_ROWS>(
                    q_h, k_h, v_h, &mut out_h, q_start, n_past, scale, scratch,
                );
            }
            for q_row in remainder_start..n_new {
                attend_query_tile::<1>(q_h, k_h, v_h, &mut out_h, q_row, n_past, scale, scratch);
            }
        }
    }
}

/// Asserts the causal attention shapes across queries, keys, values and output.
fn assert_attention_shapes(
    queries: TensorView,
    keys: TensorView,
    values: TensorView,
    out: &TensorViewMut,
    n_head: usize,
) {
    let n_new = queries.rows();
    let n_embd = queries.cols();
    let n_kv = keys.rows();
    let is_head_aligned = n_embd.is_multiple_of(n_head);
    assert!(
        is_head_aligned,
        "attention: width {n_embd} must divide evenly into {n_head} heads"
    );
    let has_cached_prefix = n_kv >= n_new;
    assert!(
        has_cached_prefix,
        "attention: keys rows {n_kv} must cover queries rows {n_new}"
    );
    let keys_shape = keys.shape();
    let values_shape = values.shape();
    let out_shape = out.shape();
    let want_kv_shape = Shape::new(n_kv, n_embd);
    let want_out_shape = Shape::new(n_new, n_embd);
    assert_eq!(
        keys_shape, want_kv_shape,
        "attention: keys must be {want_kv_shape}, got {keys_shape}"
    );
    assert_eq!(
        values_shape, want_kv_shape,
        "attention: values must be {want_kv_shape}, got {values_shape}"
    );
    assert_eq!(
        out_shape, want_out_shape,
        "attention: out must be {want_out_shape}, got {out_shape}"
    );
}

/// Evaluates one query tile through tiled scores, causal row softmax, and strip-accumulated values.
#[allow(clippy::too_many_arguments)]
fn attend_query_tile<const ROWS: usize>(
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
    let first_bound = n_past + q_start + 1;
    let shared_bound = first_bound.min(n_kv);
    let tile_end = n_past + q_start + ROWS;
    let max_bound = tile_end.min(n_kv);
    let q_rows: [&[f32]; ROWS] = std::array::from_fn(|r| q_h.row(q_start + r));
    let scores = &mut scratch[..ROWS * max_bound];
    poison(scores);

    compute_tile_scores::<ROWS>(&q_rows, k_h, max_bound, scores);

    for r in 0..ROWS {
        let causal_end = n_past + q_start + r + 1;
        let row_bound = causal_end.min(n_kv);
        let row_offset = r * max_bound;
        let row_scores = &mut scores[row_offset..row_offset + row_bound];
        softmax_row_in_place(row_scores, scale);
    }

    let shared_probs: [&[f32]; ROWS] =
        std::array::from_fn(|r| &scores[r * max_bound..r * max_bound + shared_bound]);
    accumulate_value_strips::<ROWS>(&shared_probs, v_h, out_h, q_start, shared_bound);

    for j in shared_bound..max_bound {
        let v_row = v_h.row(j);
        for r in 0..ROWS {
            let causal_end = n_past + q_start + r + 1;
            let row_bound = causal_end.min(n_kv);
            let is_visible = j < row_bound;
            if is_visible {
                let weight = scores[r * max_bound + j];
                let out_row = out_h.row_mut(q_start + r);
                let out_iter = out_row.iter_mut();
                for (slot, &v_val) in out_iter.zip(v_row) {
                    *slot = v_val.mul_add(weight, *slot);
                }
            }
        }
    }
}

/// Fills `scores` with `Q_tile @ K[..max_bound]^T` in `ROWS x 4` register tiles.
#[inline(always)]
fn compute_tile_scores<const ROWS: usize>(
    q_rows: &[&[f32]; ROWS],
    k_h: TensorView,
    max_bound: usize,
    scores: &mut [f32],
) {
    let key_groups = max_bound / KEY_GROUP;
    let n_tiled = key_groups * KEY_GROUP;
    for group_index in 0..key_groups {
        let t_base = group_index * KEY_GROUP;
        let k_rows: [&[f32]; KEY_GROUP] = std::array::from_fn(|c| k_h.row(t_base + c));
        let block_scores = dot_tile::<ROWS, KEY_GROUP>(q_rows, &k_rows);
        let block_iter = block_scores.iter();
        for (r, row_scores) in block_iter.enumerate() {
            let dst_base = r * max_bound + t_base;
            scores[dst_base..dst_base + KEY_GROUP].copy_from_slice(row_scores);
        }
    }
    for t in n_tiled..max_bound {
        let k_row = [k_h.row(t)];
        let col_scores = dot_tile::<ROWS, 1>(q_rows, &k_row);
        for r in 0..ROWS {
            scores[r * max_bound + t] = col_scores[r][0];
        }
    }
}

/// Computes an `N x K` tile of dot products with one 4-lane accumulator per cell.
#[inline(always)]
fn dot_tile<const N: usize, const K: usize>(
    q_rows: &[&[f32]; N],
    k_rows: &[&[f32]; K],
) -> [[f32; K]; N] {
    let dim = q_rows[0].len();
    for q_row in q_rows {
        let q_len = q_row.len();
        assert_eq!(q_len, dim);
    }
    for k_row in k_rows {
        let k_len = k_row.len();
        assert_eq!(k_len, dim);
    }

    let n_chunks = dim / FLOATS_IN_VECTOR;
    let tail_start = n_chunks * FLOATS_IN_VECTOR;
    let q_chunks: [&[[f32; FLOATS_IN_VECTOR]]; N] = std::array::from_fn(|r| {
        let (chunks, _q_tail) = q_rows[r].as_chunks::<FLOATS_IN_VECTOR>();
        &chunks[..n_chunks]
    });
    let k_chunks: [&[[f32; FLOATS_IN_VECTOR]]; K] = std::array::from_fn(|c| {
        let (chunks, _k_tail) = k_rows[c].as_chunks::<FLOATS_IN_VECTOR>();
        &chunks[..n_chunks]
    });

    let mut acc = [[[0.0f32; FLOATS_IN_VECTOR]; K]; N];
    for chunk_index in 0..n_chunks {
        let q_vecs: [[f32; FLOATS_IN_VECTOR]; N] =
            std::array::from_fn(|r| q_chunks[r][chunk_index]);
        let k_vecs: [[f32; FLOATS_IN_VECTOR]; K] =
            std::array::from_fn(|c| k_chunks[c][chunk_index]);
        for r in 0..N {
            for c in 0..K {
                for lane in 0..FLOATS_IN_VECTOR {
                    acc[r][c][lane] = q_vecs[r][lane].mul_add(k_vecs[c][lane], acc[r][c][lane]);
                }
            }
        }
    }

    let mut sums = [[0.0f32; K]; N];
    for r in 0..N {
        let q_tail = &q_rows[r][tail_start..];
        for c in 0..K {
            let k_tail = &k_rows[c][tail_start..];
            let mut tail_total = 0.0f32;
            let q_tail_iter = q_tail.iter();
            for (&q_val, &k_val) in q_tail_iter.zip(k_tail) {
                tail_total = q_val.mul_add(k_val, tail_total);
            }
            let lane_total = tree_sum_lanes(&acc[r][c]);
            sums[r][c] = lane_total + tail_total;
        }
    }
    sums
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
