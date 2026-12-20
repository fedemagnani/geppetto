//! Defines the [`Linear`] layer seam and its implementations.

mod inner_product;
mod inner_product_tiled_1d;
mod inner_product_tiled_2d;
mod outer_product_tiled_2d;

#[cfg(test)]
mod tests;

pub use inner_product::{
    LinearInnerProduct, LinearInnerProductAutoVec, LinearInnerProductNaive, matmul_inner_product,
};
pub use inner_product_tiled_1d::{LinearInnerProductTiled1d, matmul_inner_product_tiled_1d};
pub use inner_product_tiled_2d::{LinearInnerProductTiled2d, matmul_inner_product_tiled_2d};
pub use outer_product_tiled_2d::{
    LinearOuterProductTiled2d, PackedStripPanels, matmul_outer_product_tiled_2d,
};

use crate::tensor::{Shape, TensorView, TensorViewMut, WeightTensor};

/// Applies the linear layer `out = input @ W^T + b`.
///
/// - `input` with dim `[n, m]`
/// - `W` with dim `[k, m]`
/// - `b` with dim `[1, k]`
/// - `out` with dim `[n, k]`
pub trait Linear {
    /// Builds the layer once, at model load.
    ///
    /// - `weight` (= `W`) with dim `[k, m]`
    /// - `bias` (= `b`) with dim `[1, k]`
    fn bind(weight: WeightTensor, bias: Option<WeightTensor>) -> Self;

    /// Returns the scratch floats one `eval` needs, 0 if none.
    ///
    /// - `max_rows` (= largest `n`)
    fn scratch_len(&self, max_rows: usize) -> usize;

    /// Computes `out = input @ W^T + b`, allocating nothing.
    ///
    /// - `input` with dim `[n, m]`
    /// - `out` with dim `[n, k]`
    /// - `scratch` with len `>= scratch_len(n)`
    fn eval(&self, input: TensorView, out: TensorViewMut, scratch: &mut [f32]);
}

/// Asserts the linear shape contract: `input` is `[n, m]`, `weight` is `[k, m]`, `out` is `[n, k]`.
pub(super) fn assert_linear_shapes(input: Shape, weight: Shape, out: Shape) {
    let (n, m, k) = (input.rows(), input.cols(), weight.rows());
    let weight_cols = weight.cols();
    assert_eq!(
        m, weight_cols,
        "linear: contracted dim mismatch, {input} vs {weight}"
    );
    let want_out = Shape::new(n, k);
    assert_eq!(out, want_out, "linear: out must be {want_out}, got {out}");
}

/// Asserts the bias contract: when present, one row with a column per weight row `k`.
pub(super) fn assert_bias_is_one_row_of(bias: Option<&WeightTensor>, k: usize) {
    let Some(bias) = bias else {
        return;
    };
    let bias_shape = bias.shape();
    let want_bias_shape = Shape::new(1, k);
    assert_eq!(
        bias_shape, want_bias_shape,
        "linear: bias must be {want_bias_shape}, got {bias_shape}"
    );
}

/// Broadcast-adds a `[1, k]` bias row into every row of `out` when present.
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
