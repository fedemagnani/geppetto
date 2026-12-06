use crate::tensor::{TensorView, TensorViewMut};

/// Applies layer norm to each `input` row into `out`: `(x - mean) / sqrt(var + eps) * weight + bias`, population var.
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

    let (weight_row, bias_row) = (weight.row(0), bias.row(0));
    for r in 0..input.rows() {
        let input_row = input.row(r);
        let out_row = out.row_mut(r);
        let mean = input_row.iter().sum::<f32>() / cols as f32;
        let var = input_row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / cols as f32;
        // inv_std = 1 / sqrt(var + eps)
        let inv_std = 1.0 / (var + eps).sqrt();
        let row_terms = out_row
            .iter_mut()
            .zip(input_row)
            .zip(weight_row)
            .zip(bias_row);
        for (((slot, &x), &scale), &shift) in row_terms {
            *slot = (x - mean) * inv_std * scale + shift;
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
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-5,
                "{got} vs {want}: norm must use the population variance"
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
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-5,
                "{got} vs {want}: each row is normalized on its own stats, then * weight + bias"
            );
        }
    }

    /// Normalizes `input [rows, cols]` with single-row `weight` and `bias`.
    fn norm_vec(input: &[f32], rows: usize, cols: usize, weight: &[f32], bias: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; input.len()];
        let shape = Shape::new(rows, cols);
        let row_shape = Shape::new(1, cols);
        let input_view = TensorView::contiguous(input, shape);
        let weight_view = TensorView::contiguous(weight, row_shape);
        let bias_view = TensorView::contiguous(bias, row_shape);
        let out_view = TensorViewMut::contiguous(&mut out, shape);
        norm(input_view, weight_view, bias_view, 0.0, out_view);
        out
    }
}
