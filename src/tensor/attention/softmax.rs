use crate::tensor::TensorViewMut;

/// Applies softmax in place over each row `i`'s causal prefix of `n_past + i + 1` columns, never touching the rest.
#[hotpath::measure]
pub(super) fn softmax_causal(mut x: TensorViewMut, n_past: usize) {
    let cols = x.cols();
    for i in 0..x.rows() {
        let bound = (n_past + i + 1).min(cols);
        let full_row = x.row_mut(i);
        let row = &mut full_row[..bound];
        // softmax(x)_j = exp(x_j - max) / sum_l exp(x_l - max)
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let is_all_neg_infinity = max == f32::NEG_INFINITY;
        if is_all_neg_infinity {
            row.fill(0.0);
            continue;
        }
        let mut sum = 0.0f32;
        for slot in row.iter_mut() {
            *slot = (*slot - max).exp();
            sum += *slot;
        }
        for slot in row.iter_mut() {
            *slot /= sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::softmax_causal;
    use crate::tensor::{Shape, TensorViewMut};

    #[test]
    fn causal_bound_normalizes_the_prefix_and_leaves_the_tail_untouched() {
        let n_past = 1;
        let sentinel = 123.0;
        let scores = [0.3, -1.2, sentinel, sentinel, 0.7, 0.1, -0.4, sentinel];
        let mut got = scores.to_vec();
        let shape = Shape::new(2, 4);
        let got_view = TensorViewMut::contiguous(&mut got, shape);
        softmax_causal(got_view, n_past);

        for (i, (got_row, score_row)) in got.chunks(4).zip(scores.chunks(4)).enumerate() {
            let bound = n_past + i + 1;
            let expected_prefix = softmax_row(&score_row[..bound]);
            for (j, (g, e)) in got_row[..bound].iter().zip(&expected_prefix).enumerate() {
                assert!(
                    (g - e).abs() < 1e-6,
                    "[{i}, {j}]: {g} vs {e}: the prefix must equal a plain softmax over it"
                );
            }
            let is_tail_untouched = got_row[bound..].iter().all(|&v| v == sentinel);
            assert!(
                is_tail_untouched,
                "row {i}: columns past n_past + i + 1 must never be written"
            );
        }
    }

    #[test]
    fn hand_computed_distribution() {
        let out = softmax_row(&[1.0, 2.0, 3.0]);
        let expected = [0.090_030_57, 0.244_728_47, 0.665_240_96];
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-6,
                "softmax([1, 2, 3]) gave {got}, expected {want}"
            );
        }
    }

    #[test]
    fn large_logits_do_not_overflow() {
        let small = softmax_row(&[1.0, 2.0, 3.0]);
        let past_exp_overflow = softmax_row(&[101.0, 102.0, 103.0]);
        for (small_p, overflow_p) in small.iter().zip(&past_exp_overflow) {
            assert!(
                (small_p - overflow_p).abs() < 1e-6,
                "{small_p} vs {overflow_p}: softmax must subtract the row max before exp"
            );
        }
    }

    /// Computes the full-width softmax of one row through the driver.
    fn softmax_row(row: &[f32]) -> Vec<f32> {
        let mut out = row.to_vec();
        let shape = Shape::new(1, row.len());
        let n_past_covering_the_row = row.len();
        let out_view = TensorViewMut::contiguous(&mut out, shape);
        softmax_causal(out_view, n_past_covering_the_row);
        out
    }
}
