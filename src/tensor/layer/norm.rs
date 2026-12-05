use crate::tensor::{TensorView, TensorViewMut};

/// Row-normalizes `input` into `out`.
///
/// For each row `x`: `(x - mean) / sqrt(var + eps)`, then elementwise
/// `* weight + bias`. `var` is the biased (population) variance. Never in
/// place: callers need `input` (the residual stream) to survive.
#[hotpath::measure]
pub fn norm(
    input: TensorView,
    weight: TensorView,
    bias: TensorView,
    eps: f32,
    mut out: TensorViewMut,
) {
    let cols = input.cols();
    assert_eq!(weight.rows(), 1, "layernorm: weight must be one row");
    assert_eq!(bias.rows(), 1, "layernorm: bias must be one row");
    assert_eq!(weight.cols(), cols, "layernorm: weight width mismatch");
    assert_eq!(bias.cols(), cols, "layernorm: bias width mismatch");
    assert_eq!(out.shape(), input.shape(), "layernorm: out shape mismatch");

    let (w, b) = (weight.row(0), bias.row(0));
    for r in 0..input.rows() {
        let src = input.row(r);
        let dst = out.row_mut(r);
        let mean = src.iter().sum::<f32>() / cols as f32;
        let var = src.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / cols as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        for (((slot, &x), &wi), &bi) in dst.iter_mut().zip(src).zip(w).zip(b) {
            *slot = (x - mean) * inv_std * wi + bi;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::layer::norm;
    use crate::tensor::{Shape, TensorView, TensorViewMut};

    #[test]
    fn hand_computed_normalization() {
        let out = norm_vec(&[1.0, 2.0, 3.0, 4.0], 1, 4, &[1.0; 4], &[0.0; 4]);
        // mean 2.5, population var 1.25, std ~1.118034
        let expected = [-1.341_641, -0.447_214, 0.447_214, 1.341_641];
        for (o, e) in out.iter().zip(expected) {
            assert!(
                (o - e).abs() < 1e-5,
                "{o} vs {e}: norm must use the population variance"
            );
        }
    }

    #[test]
    fn each_row_is_normalized_then_scaled_by_weight_and_shifted_by_bias() {
        let rows_normalizing_to_minus_one_one = [0.0, 4.0, 1.0, 3.0];
        let out = norm_vec(
            &rows_normalizing_to_minus_one_one,
            2,
            2,
            &[2.0, 3.0],
            &[10.0, -10.0],
        );
        let expected = [8.0, -7.0, 8.0, -7.0];
        for (o, e) in out.iter().zip(expected) {
            assert!(
                (o - e).abs() < 1e-5,
                "{o} vs {e}: each row is normalized on its own stats, then * weight + bias"
            );
        }
    }

    /// Normalizes `input [rows, cols]` with `weight`/`bias` single rows.
    fn norm_vec(input: &[f32], rows: usize, cols: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; input.len()];
        let row_shape = Shape::new(1, cols);
        norm(
            TensorView::contiguous(input, Shape::new(rows, cols)),
            TensorView::contiguous(w, row_shape),
            TensorView::contiguous(b, row_shape),
            0.0,
            TensorViewMut::contiguous(&mut out, Shape::new(rows, cols)),
        );
        out
    }
}
