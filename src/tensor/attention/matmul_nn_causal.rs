use crate::tensor::{Shape, TensorView, TensorViewMut};

/// Multiplies `a @ b` causally in `ikj` order: row `i` sums only over `t < min(n_past + i + 1, k)`, never reading past it.
#[hotpath::measure]
pub(super) fn matmul_nn_causal(
    a: TensorView,
    b: TensorView,
    mut out: TensorViewMut,
    n_past: usize,
) {
    let (m, k, n) = (a.rows(), a.cols(), b.cols());
    assert_eq!(
        k,
        b.rows(),
        "matmul_nn: contracted dim mismatch, {} vs {}",
        a.shape(),
        b.shape(),
    );
    let want_out = Shape::new(m, n);
    assert_eq!(
        out.shape(),
        want_out,
        "matmul_nn: out must be [{m}, {n}], got {}",
        out.shape(),
    );

    for i in 0..m {
        let bound = (n_past + i + 1).min(k);
        let a_row = a.row(i);
        let out_row = out.row_mut(i);
        out_row.fill(0.0);
        for (t, &coeff) in a_row[..bound].iter().enumerate() {
            let b_row = b.row(t);
            for (slot, &b_value) in out_row.iter_mut().zip(b_row) {
                *slot += coeff * b_value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::matmul_nn_causal;
    use crate::tensor::test::{Rng, assert_close, reference_matmul_nt};
    use crate::tensor::{Shape, TensorView, TensorViewMut};

    #[test]
    fn causal_bound_never_reads_past_the_prefix_and_overwrites_stale_output() {
        let nan = f32::NAN;
        let probs_with_nan_past_the_causal_bound = [2.0, nan, nan, 1.0, 3.0, nan, 0.5, -1.0, 2.0];
        let v = [1.0, 2.0, 10.0, 20.0, 100.0, 200.0];
        let mut stale_out = vec![nan, 7.0, nan, 7.0, nan, 7.0];
        let n_past = 0;
        let probs_shape = Shape::new(3, 3);
        let v_shape = Shape::new(3, 2);
        let out_shape = Shape::new(3, 2);
        let probs_view = TensorView::contiguous(&probs_with_nan_past_the_causal_bound, probs_shape);
        let v_view = TensorView::contiguous(&v, v_shape);
        let out_view = TensorViewMut::contiguous(&mut stale_out, out_shape);
        matmul_nn_causal(probs_view, v_view, out_view, n_past);
        let expected = [
            2.0, 4.0, // 2 * v0
            31.0, 62.0, // 1 * v0 + 3 * v1
            190.5, 381.0, // 0.5 * v0 - 1 * v1 + 2 * v2
        ];
        assert_eq!(
            stale_out, &expected,
            "row i must read only probs[i, ..n_past + i + 1] and fully overwrite out"
        );
    }

    #[test]
    fn matmul_nn_agrees_with_matmul_nt_on_the_transposed_operand() {
        let (m, k, n) = (3, 4, 2);
        let mut rng = Rng::new(0xD07);
        let probs = rng.uniform_vec(m * k, 1.0);
        let v = rng.uniform_vec(k * n, 2.0);

        let mut v_transposed = vec![0.0f32; n * k];
        for r in 0..k {
            for c in 0..n {
                v_transposed[c * k + r] = v[r * n + c];
            }
        }
        let expected = reference_matmul_nt(&probs, &v_transposed, m, k, n);

        let mut out = vec![0.0f32; m * n];
        let n_past_covering_all_of_k = k;
        let probs_shape = Shape::new(m, k);
        let v_shape = Shape::new(k, n);
        let out_shape = Shape::new(m, n);
        let probs_view = TensorView::contiguous(&probs, probs_shape);
        let v_view = TensorView::contiguous(&v, v_shape);
        let out_view = TensorViewMut::contiguous(&mut out, out_shape);
        matmul_nn_causal(probs_view, v_view, out_view, n_past_covering_all_of_k);
        assert_close(
            &out,
            &expected,
            1e-5,
            "probs @ v must equal matmul_nt(probs, v^T)",
        );
    }
}
