//! Defines the [`Linear`] layer seam and its implementations.

mod inner_product;
mod inner_product_tiled_1d;
mod inner_product_tiled_2d;
mod outer_product_tiled_2d;

#[cfg(test)]
mod tests;

pub use inner_product::{
    LinearInnerProduct, LinearInnerProductAutoVecFma, LinearInnerProductAutoVecUnfused,
    LinearInnerProductNaive,
};
pub use inner_product_tiled_1d::{
    LinearInnerProductTiled1d, LinearInnerProductTiled1dFma, LinearInnerProductTiled1dUnfused,
};
pub use inner_product_tiled_2d::LinearInnerProductTiled2d;
pub use outer_product_tiled_2d::LinearOuterProductTiled2d;

use crate::tensor::{Shape, TensorView, TensorViewMut, WeightTensor};

/// Applies the linear layer `out = input @ W^T + b` for the weight it was built from: owns the at-rest weight format, hides packing and tiling, exposes construction, scratch sizing and eval.
pub trait Linear {
    /// Builds the layer from a raw `[n, k]` weight and an optional `[1, n]` bias broadcast over every output row, once at model load.
    fn bind(weight: WeightTensor, bias: Option<WeightTensor>) -> Self;

    /// Returns the scratch len in floats one call of up to `max_rows` input rows needs, 0 if none.
    fn scratch_len(&self, max_rows: usize) -> usize;

    /// Evaluates the layer on `input [m, k]` into `out [m, n]` with at least [`scratch_len(m)`](Linear::scratch_len) floats of write-before-read scratch, allocating nothing.
    fn eval(&self, input: TensorView, out: TensorViewMut, scratch: &mut [f32]);
}

/// Asserts the linear shape contract: `input` is `[m, k]`, `weight` is `[n, k]`, `out` is `[m, n]`.
pub(super) fn assert_linear_shapes(input: Shape, weight: Shape, out: Shape) {
    let (m, k, n) = (input.rows(), input.cols(), weight.rows());
    let weight_cols = weight.cols();
    assert_eq!(
        k, weight_cols,
        "linear: contracted dim mismatch, {input} vs {weight}"
    );
    let want_out = Shape::new(m, n);
    assert_eq!(out, want_out, "linear: out must be {want_out}, got {out}");
}

/// Asserts the bias contract: when present, one row with a column per weight row `n`.
pub(super) fn assert_bias_is_one_row_of(bias: Option<&WeightTensor>, n: usize) {
    let Some(bias) = bias else {
        return;
    };
    let bias_shape = bias.shape();
    let want_bias_shape = Shape::new(1, n);
    assert_eq!(
        bias_shape, want_bias_shape,
        "linear: bias must be {want_bias_shape}, got {bias_shape}"
    );
}

/// Broadcast-adds a `[1, n]` bias row into every row of `out` when present.
pub(super) fn add_bias(mut out: TensorViewMut, bias: Option<&WeightTensor>) {
    let Some(bias) = bias else {
        return;
    };
    let bias_row = bias.data();
    for r in 0..out.rows() {
        let out_row = out.row_mut(r);
        for (slot, &shift) in out_row.iter_mut().zip(bias_row) {
            *slot += shift;
        }
    }
}
