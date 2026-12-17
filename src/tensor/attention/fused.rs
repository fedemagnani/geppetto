//! Provides the fused causal attention: per query tile, causal scores, vectorized softmax and value accumulation run over an L1-resident score scratch slice.

use super::Attention;
use crate::arena::poison;
use crate::tensor::FLOATS_IN_VECTOR;
use crate::tensor::dot::{DotAutoVecFma, DotProduct, tree_sum_lanes};
use crate::tensor::{Shape, TensorView, TensorViewMut};

/// Counts independent lanes in a 1-row dot tile: 4 NEON vectors.
const DOT_LANES: usize = FLOATS_IN_VECTOR * 4;

/// Counts key/value rows grouped per inner register tile.
const KEY_GROUP: usize = 4;

/// Counts parallel reduction lanes during softmax max and sum passes.
const SOFTMAX_LANES: usize = FLOATS_IN_VECTOR * 2;

/// Counts NEON vectors accumulated in registers per query row in `probs @ V`: 4 rows x 4 vecs = 16 regs.
const STRIP_VECS: usize = 4;

/// Bounds one `probs @ V` pass to 128 value rows (32 KB at head_dim=64) so `V` stays L1-hot across column strips.
const VALUE_TILE: usize = 128;

/// Offsets per-head decode score rows by one cacheline so power-of-two `n_kv` never aliases one L1 cache set.
const DECODE_STRIDE_PAD: usize = 16;

/// Selects the 16-lane FMA autovec dot for remainder key rows.
type TailDot = DotAutoVecFma<DOT_LANES>;

/// Owns the head count, hides the L1 score tile carved from scratch, exposes safe autovectorized fused attention.
pub struct AttentionFused<const Q_ROWS: usize = 4> {
    n_head: usize,
}

impl<const Q_ROWS: usize> Attention for AttentionFused<Q_ROWS> {
    fn new(n_head: usize) -> AttentionFused<Q_ROWS> {
        const {
            let is_non_empty_tile = Q_ROWS > 0;
            assert!(is_non_empty_tile);
        }
        let has_heads = n_head > 0;
        assert!(has_heads, "attention: head count must be non-zero");
        AttentionFused { n_head }
    }

    /// Reserves `n_head` padded rows for row-sequential decode and `Q_ROWS` rows for tiled prefill.
    fn scratch_len(&self, max_rows: usize, max_positions: usize) -> usize {
        let is_empty = max_rows == 0 || max_positions == 0;
        if is_empty {
            return 0;
        }
        let decode_stride = max_positions + DECODE_STRIDE_PAD;
        let decode_len = self.n_head * decode_stride;
        let is_decode_only = max_rows == 1;
        if is_decode_only {
            decode_len
        } else {
            let prefill_len = Q_ROWS * max_positions;
            decode_len.max(prefill_len)
        }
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
        let (n_new, n_embd) = (queries.rows(), queries.cols());
        let n_kv = keys.rows();
        assert_attention_shapes(queries, keys, values, &out, self.n_head);

        let n_past = n_kv - n_new;
        let head_dim = n_embd / self.n_head;
        // scale = 1 / sqrt(head_dim)
        let head_dim_sqrt = (head_dim as f32).sqrt();
        let scale = 1.0 / head_dim_sqrt;

        let is_single_token_decode = n_new == 1;
        if is_single_token_decode {
            eval_single_query(
                queries,
                keys,
                values,
                &mut out,
                self.n_head,
                head_dim,
                scale,
                scratch,
            );
            return;
        }

        let full_tiles = n_new / Q_ROWS;
        let remainder_start = full_tiles * Q_ROWS;

        for head in 0..self.n_head {
            let head_start = head * head_dim;
            let q_h = queries.column_block(head_start, head_dim);
            let k_h = keys.column_block(head_start, head_dim);
            let v_h = values.column_block(head_start, head_dim);
            let mut out_h = out.column_block(head_start, head_dim);

            for tile_index in 0..full_tiles {
                let q_start = tile_index * Q_ROWS;
                attend_query_tile::<Q_ROWS>(
                    q_h, k_h, v_h, &mut out_h, q_start, n_past, scale, scratch,
                );
            }
            for q_row in remainder_start..n_new {
                attend_query_tile::<1>(q_h, k_h, v_h, &mut out_h, q_row, n_past, scale, scratch);
            }
        }
    }
}

/// Asserts the multi-head causal attention shape contract across queries, keys, values and out.
fn assert_attention_shapes(
    queries: TensorView,
    keys: TensorView,
    values: TensorView,
    out: &TensorViewMut,
    n_head: usize,
) {
    let (n_new, n_embd) = (queries.rows(), queries.cols());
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
    let (keys_shape, values_shape, out_shape) = (keys.shape(), values.shape(), out.shape());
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

/// Evaluates `n_new == 1` decode by sweeping `keys` and `values` row-sequentially across all heads in 4-row groups.
#[allow(clippy::too_many_arguments)]
fn eval_single_query(
    queries: TensorView,
    keys: TensorView,
    values: TensorView,
    out: &mut TensorViewMut,
    n_head: usize,
    head_dim: usize,
    scale: f32,
    scratch: &mut [f32],
) {
    let n_kv = keys.rows();
    let score_stride = n_kv + DECODE_STRIDE_PAD;
    let scores = &mut scratch[..n_head * score_stride];
    poison(scores);

    let q_row = queries.row(0);
    let key_groups = n_kv / KEY_GROUP;
    let n_tiled = key_groups * KEY_GROUP;

    for group_index in 0..key_groups {
        let t_base = group_index * KEY_GROUP;
        let k_rows: [&[f32]; KEY_GROUP] = std::array::from_fn(|s| keys.row(t_base + s));
        for head in 0..n_head {
            let col_start = head * head_dim;
            let col_end = col_start + head_dim;
            let q_h = &q_row[col_start..col_end];
            let k_h: [&[f32]; KEY_GROUP] = std::array::from_fn(|s| &k_rows[s][col_start..col_end]);
            let [group_scores] = dot_tile::<1, KEY_GROUP, DOT_LANES>(&[q_h], &k_h);
            let dst_base = head * score_stride + t_base;
            scores[dst_base..dst_base + KEY_GROUP].copy_from_slice(&group_scores);
        }
    }
    for t in n_tiled..n_kv {
        let k_row = keys.row(t);
        for head in 0..n_head {
            let col_start = head * head_dim;
            let col_end = col_start + head_dim;
            let q_h = &q_row[col_start..col_end];
            let k_h = &k_row[col_start..col_end];
            scores[head * score_stride + t] = TailDot::dot(q_h, k_h);
        }
    }

    for head in 0..n_head {
        let head_start = head * score_stride;
        let head_scores = &mut scores[head_start..head_start + n_kv];
        softmax_scaled_in_place(head_scores, scale);
    }

    let out_row = out.row_mut(0);
    out_row.fill(0.0);
    for group_index in 0..key_groups {
        let t_base = group_index * KEY_GROUP;
        let v_rows: [&[f32]; KEY_GROUP] = std::array::from_fn(|s| values.row(t_base + s));
        for head in 0..n_head {
            let col_start = head * head_dim;
            let col_end = col_start + head_dim;
            let weight_base = head * score_stride + t_base;
            let [w0, w1, w2, w3] = [
                scores[weight_base],
                scores[weight_base + 1],
                scores[weight_base + 2],
                scores[weight_base + 3],
            ];
            let out_h = &mut out_row[col_start..col_end];
            let v0 = &v_rows[0][col_start..col_end];
            let v1 = &v_rows[1][col_start..col_end];
            let v2 = &v_rows[2][col_start..col_end];
            let v3 = &v_rows[3][col_start..col_end];
            for i in 0..head_dim {
                let acc0 = v0[i].mul_add(w0, out_h[i]);
                let acc1 = v1[i].mul_add(w1, acc0);
                let acc2 = v2[i].mul_add(w2, acc1);
                out_h[i] = v3[i].mul_add(w3, acc2);
            }
        }
    }
    for t in n_tiled..n_kv {
        let v_row = values.row(t);
        for head in 0..n_head {
            let col_start = head * head_dim;
            let col_end = col_start + head_dim;
            let weight = scores[head * score_stride + t];
            let out_h = &mut out_row[col_start..col_end];
            let v_h = &v_row[col_start..col_end];
            for (slot, &v_val) in out_h.iter_mut().zip(v_h) {
                *slot = v_val.mul_add(weight, *slot);
            }
        }
    }
}

/// Evaluates `ROWS` causal queries for one head over an L1 score tile `[ROWS, n_kv]` carved from `scratch`.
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
    let q_rows: [&[f32]; ROWS] = std::array::from_fn(|r| q_h.row(q_start + r));
    let shared_bound = (n_past + q_start + 1).min(n_kv);
    let max_bound = (n_past + q_start + ROWS).min(n_kv);
    let tile_scores = &mut scratch[..ROWS * n_kv];
    poison(tile_scores);

    let key_groups = shared_bound / KEY_GROUP;
    let n_tiled = key_groups * KEY_GROUP;
    for group_index in 0..key_groups {
        let t_base = group_index * KEY_GROUP;
        let k_rows: [&[f32]; KEY_GROUP] = std::array::from_fn(|s| k_h.row(t_base + s));
        let block_dots = dot_tile::<ROWS, KEY_GROUP, FLOATS_IN_VECTOR>(&q_rows, &k_rows);
        for (r, row_dots) in block_dots.iter().enumerate() {
            let dst_base = r * n_kv + t_base;
            tile_scores[dst_base..dst_base + KEY_GROUP].copy_from_slice(row_dots);
        }
    }
    for t in n_tiled..shared_bound {
        let k_row = k_h.row(t);
        for (r, &q_row) in q_rows.iter().enumerate() {
            tile_scores[r * n_kv + t] = TailDot::dot(q_row, k_row);
        }
    }
    for t in shared_bound..max_bound {
        let k_row = k_h.row(t);
        for (r, &q_row) in q_rows.iter().enumerate() {
            let row_bound = (n_past + q_start + r + 1).min(n_kv);
            if t < row_bound {
                tile_scores[r * n_kv + t] = TailDot::dot(q_row, k_row);
            }
        }
    }

    for r in 0..ROWS {
        let row_bound = (n_past + q_start + r + 1).min(n_kv);
        let row_scores = &mut tile_scores[r * n_kv..r * n_kv + row_bound];
        softmax_scaled_in_place(row_scores, scale);
    }

    let prob_prefixes: [&[f32]; ROWS] =
        std::array::from_fn(|r| &tile_scores[r * n_kv..r * n_kv + shared_bound]);
    accumulate_shared_values::<ROWS>(&prob_prefixes, v_h, out_h, q_start, shared_bound);

    for t in shared_bound..max_bound {
        let v_row = v_h.row(t);
        for r in 0..ROWS {
            let row_bound = (n_past + q_start + r + 1).min(n_kv);
            if t < row_bound {
                let prob = tile_scores[r * n_kv + t];
                let out_row = out_h.row_mut(q_start + r);
                for (slot, &v_val) in out_row.iter_mut().zip(v_row) {
                    *slot = v_val.mul_add(prob, *slot);
                }
            }
        }
    }
}

/// Computes an `M x N` outer block of dot products, keeping one `LANES`-wide accumulator per `(r, s)` pair.
#[inline(always)]
fn dot_tile<const M: usize, const N: usize, const LANES: usize>(
    a_rows: &[&[f32]; M],
    b_rows: &[&[f32]; N],
) -> [[f32; N]; M] {
    let k = a_rows[0].len();
    for a_row in a_rows {
        assert_eq!(a_row.len(), k);
    }
    for b_row in b_rows {
        assert_eq!(b_row.len(), k);
    }

    let n_chunks = k / LANES;
    let tail_start = n_chunks * LANES;
    let a_chunks: [&[[f32; LANES]]; M] =
        std::array::from_fn(|r| &a_rows[r].as_chunks::<LANES>().0[..n_chunks]);
    let b_chunks: [&[[f32; LANES]]; N] =
        std::array::from_fn(|s| &b_rows[s].as_chunks::<LANES>().0[..n_chunks]);

    let mut acc = [[[0.0f32; LANES]; N]; M];
    for chunk_index in 0..n_chunks {
        let a_vecs: [[f32; LANES]; M] = std::array::from_fn(|r| a_chunks[r][chunk_index]);
        let b_vecs: [[f32; LANES]; N] = std::array::from_fn(|s| b_chunks[s][chunk_index]);
        for r in 0..M {
            for s in 0..N {
                for lane in 0..LANES {
                    acc[r][s][lane] = a_vecs[r][lane].mul_add(b_vecs[s][lane], acc[r][s][lane]);
                }
            }
        }
    }

    let mut sums = [[0.0f32; N]; M];
    for r in 0..M {
        let a_tail = &a_rows[r][tail_start..];
        for s in 0..N {
            let b_tail = &b_rows[s][tail_start..];
            let mut tail_total = 0.0f32;
            for (&x, &y) in a_tail.iter().zip(b_tail) {
                tail_total = x.mul_add(y, tail_total);
            }
            let lane_total = tree_sum_lanes(&acc[r][s]);
            sums[r][s] = lane_total + tail_total;
        }
    }
    sums
}

/// Converts raw `scores` in place into normalized `softmax(scores * scale)` probabilities.
#[inline(always)]
fn softmax_scaled_in_place(scores: &mut [f32], scale: f32) {
    // softmax(s)_j = exp((s_j - max) * scale) / sum_l exp((s_l - max) * scale)
    let max = max_slice(scores);
    let is_all_neg_infinity = max == f32::NEG_INFINITY;
    if is_all_neg_infinity {
        scores.fill(0.0);
        return;
    }
    for slot in scores.iter_mut() {
        let shifted_scaled = (*slot - max) * scale;
        *slot = exp_f32(shifted_scaled);
    }
    let sum = sum_slice(scores);
    let has_positive_mass = sum > 0.0;
    if has_positive_mass {
        let inv_sum = 1.0 / sum;
        for slot in scores.iter_mut() {
            *slot *= inv_sum;
        }
    } else {
        scores.fill(0.0);
    }
}

/// Reduces `values` to its maximum across `SOFTMAX_LANES` parallel lanes.
#[inline(always)]
fn max_slice(values: &[f32]) -> f32 {
    let (chunks, tail) = values.as_chunks::<SOFTMAX_LANES>();
    let mut max = match chunks.split_first() {
        Some((&first, rest)) => {
            let mut lane_max = first;
            for chunk in rest {
                for lane in 0..SOFTMAX_LANES {
                    lane_max[lane] = lane_max[lane].max(chunk[lane]);
                }
            }
            let mut reduced = lane_max[0];
            for &candidate in &lane_max[1..] {
                reduced = reduced.max(candidate);
            }
            reduced
        }
        None => f32::NEG_INFINITY,
    };
    for &value in tail {
        max = max.max(value);
    }
    max
}

/// Sums `values` across `SOFTMAX_LANES` parallel lanes with pairwise tree reduction.
#[inline(always)]
fn sum_slice(values: &[f32]) -> f32 {
    let (chunks, tail) = values.as_chunks::<SOFTMAX_LANES>();
    let mut sum = match chunks.split_first() {
        Some((&first, rest)) => {
            let mut lane_sum = first;
            for chunk in rest {
                for lane in 0..SOFTMAX_LANES {
                    lane_sum[lane] += chunk[lane];
                }
            }
            tree_sum_lanes(&lane_sum)
        }
        None => 0.0,
    };
    for &value in tail {
        sum += value;
    }
    sum
}

/// Computes `exp(x)` on `[-87.33654, 88.0]` via `2^k * poly(x - k ln 2)` (degree-6 Cody-Waite), returning `0.0` below `-87.33654`.
#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    const EXP_MIN: f32 = -87.336_54;
    const EXP_MAX: f32 = 88.0;
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const C6: f32 = 1.0 / 720.0;
    const C5: f32 = 1.0 / 120.0;
    const C4: f32 = 1.0 / 24.0;
    const C3: f32 = 1.0 / 6.0;
    const C2: f32 = 0.5;

    let lower_bounded = x.max(EXP_MIN);
    let clamped = lower_bounded.min(EXP_MAX);
    let k = (clamped * LOG2_E).round();
    let neg_k = -k;
    let r_hi = neg_k.mul_add(LN2_HI, clamped);
    let r = neg_k.mul_add(LN2_LO, r_hi);

    let p5 = C6.mul_add(r, C5);
    let p4 = p5.mul_add(r, C4);
    let p3 = p4.mul_add(r, C3);
    let p2 = p3.mul_add(r, C2);
    let p1 = p2.mul_add(r, 1.0);
    let poly = p1.mul_add(r, 1.0);

    let biased_exp = (k as i32) + 127;
    let exp_bits = (biased_exp as u32) << 23;
    let two_pow_k = f32::from_bits(exp_bits);
    let scaled = poly * two_pow_k;
    let is_above_underflow = x >= EXP_MIN;
    if is_above_underflow { scaled } else { 0.0 }
}

/// Accumulates `out = probs @ V[..shared_bound]` in L1-sized `VALUE_TILE` blocks over `STRIP_VECS`-vector register strips.
#[inline(always)]
fn accumulate_shared_values<const ROWS: usize>(
    probs: &[&[f32]; ROWS],
    v_h: TensorView,
    out_h: &mut TensorViewMut,
    q_start: usize,
    shared_bound: usize,
) {
    for prob_row in probs {
        assert_eq!(prob_row.len(), shared_bound);
    }
    let head_dim = v_h.cols();
    let strip_floats = STRIP_VECS * FLOATS_IN_VECTOR;
    let n_strips = head_dim / strip_floats;
    let tail_start = n_strips * strip_floats;

    for t_base in (0..shared_bound).step_by(VALUE_TILE) {
        let t_end = (t_base + VALUE_TILE).min(shared_bound);
        let is_accumulation_tile = t_base > 0;
        for strip_index in 0..n_strips {
            let vec_base = strip_index * STRIP_VECS;
            let mut acc = [[[0.0f32; FLOATS_IN_VECTOR]; STRIP_VECS]; ROWS];
            if is_accumulation_tile {
                for (r, acc_row) in acc.iter_mut().enumerate() {
                    let out_row = out_h.row(q_start + r);
                    let out_vecs = out_row.as_chunks::<FLOATS_IN_VECTOR>().0;
                    acc_row.copy_from_slice(&out_vecs[vec_base..vec_base + STRIP_VECS]);
                }
            }
            for t in t_base..t_end {
                let v_row = v_h.row(t);
                let v_vecs = v_row.as_chunks::<FLOATS_IN_VECTOR>().0;
                let v_strip = &v_vecs[vec_base..vec_base + STRIP_VECS];
                for (acc_row, &prob_row) in acc.iter_mut().zip(probs) {
                    let weight = prob_row[t];
                    for (acc_vec, v_vec) in acc_row.iter_mut().zip(v_strip) {
                        for lane in 0..FLOATS_IN_VECTOR {
                            acc_vec[lane] = v_vec[lane].mul_add(weight, acc_vec[lane]);
                        }
                    }
                }
            }
            for (r, acc_row) in acc.iter().enumerate() {
                let out_row = out_h.row_mut(q_start + r);
                let out_vecs = out_row.as_chunks_mut::<FLOATS_IN_VECTOR>().0;
                out_vecs[vec_base..vec_base + STRIP_VECS].copy_from_slice(acc_row);
            }
        }
    }

    let has_tail = tail_start < head_dim;
    if has_tail {
        for r in 0..ROWS {
            let out_row = out_h.row_mut(q_start + r);
            out_row[tail_start..].fill(0.0);
        }
        for t in 0..shared_bound {
            let v_row = v_h.row(t);
            let v_tail = &v_row[tail_start..];
            for (r, &prob_row) in probs.iter().enumerate() {
                let weight = prob_row[t];
                let out_row = out_h.row_mut(q_start + r);
                for (slot, &v_val) in out_row[tail_start..].iter_mut().zip(v_tail) {
                    *slot = v_val.mul_add(weight, *slot);
                }
            }
        }
    }
}
