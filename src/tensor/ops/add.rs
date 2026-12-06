use crate::tensor::{TensorView, TensorViewMut};

/// Adds `rhs` into `out` elementwise; both must share one shape.
#[hotpath::measure]
pub fn add(mut out: TensorViewMut, rhs: TensorView) {
    assert_eq!(
        out.shape(),
        rhs.shape(),
        "add: shape mismatch, {} vs {}",
        out.shape(),
        rhs.shape(),
    );
    for r in 0..out.rows() {
        let rhs_row = rhs.row(r);
        let out_row = out.row_mut(r);
        for (slot, &rhs_value) in out_row.iter_mut().zip(rhs_row) {
            *slot += rhs_value;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::{Shape, TensorView, TensorViewMut, add};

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

    /// Adds `rhs` into a copy of `out` over fresh views, returning the mutated copy.
    fn add_vec(out: &[f32], out_shape: Shape, rhs: &[f32], rhs_shape: Shape) -> Vec<f32> {
        let mut sum = out.to_vec();
        let out_view = TensorViewMut::contiguous(&mut sum, out_shape);
        let rhs_view = TensorView::contiguous(rhs, rhs_shape);
        add(out_view, rhs_view);
        sum
    }
}
