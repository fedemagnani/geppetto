use crate::tensor::{TensorView, TensorViewMut};

/// Adds `rhs` into `out` elementwise, broadcasting a single-row `rhs` across every row.
#[hotpath::measure]
pub fn add(mut out: TensorViewMut, rhs: TensorView) {
    let is_broadcast = rhs.rows() == 1 && out.rows() != 1;
    let is_row_count_match = out.rows() == rhs.rows();
    assert_eq!(
        out.cols(),
        rhs.cols(),
        "add: column mismatch, {} vs {}",
        out.shape(),
        rhs.shape(),
    );
    assert!(
        is_broadcast || is_row_count_match,
        "add: row mismatch, {} vs {}",
        out.shape(),
        rhs.shape(),
    );

    for r in 0..out.rows() {
        let rhs_row = if is_broadcast { rhs.row(0) } else { rhs.row(r) };
        let out_row = out.row_mut(r);
        for (slot, &bias) in out_row.iter_mut().zip(rhs_row) {
            *slot += bias;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::{Shape, TensorView, TensorViewMut, add};

    #[test]
    fn broadcasts_a_single_row_bias() {
        let out = add_vec(
            &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            Shape::new(3, 2),
            &[0.5, -0.5],
            Shape::new(1, 2),
        );
        assert_eq!(
            out,
            &[1.5, 0.5, 2.5, 1.5, 3.5, 2.5],
            "a [1, cols] operand must be added to every row"
        );
    }

    #[test]
    fn elementwise_same_shape() {
        let shape = Shape::new(2, 2);
        let out = add_vec(
            &[1.0, 2.0, 3.0, 4.0],
            shape,
            &[10.0, 20.0, 30.0, 40.0],
            shape,
        );
        assert_eq!(
            out,
            &[11.0, 22.0, 33.0, 44.0],
            "same-shape operands must add elementwise"
        );
    }

    #[test]
    #[should_panic(expected = "column mismatch")]
    fn column_mismatch_panics() {
        let _out = add_vec(
            &[1.0, 2.0, 3.0],
            Shape::new(1, 3),
            &[1.0, 2.0],
            Shape::new(1, 2),
        );
    }

    /// Adds `rhs` into a copy of `out` over fresh views, returning the mutated copy.
    fn add_vec(out: &[f32], out_shape: Shape, rhs: &[f32], rhs_shape: Shape) -> Vec<f32> {
        let mut sum = out.to_vec();
        let out_view = TensorViewMut::contiguous(&mut sum, out_shape);
        let rhs_view = TensorView::contiguous(rhs, rhs_shape);
        add(out_view, rhs_view);
        sum
    }
}
