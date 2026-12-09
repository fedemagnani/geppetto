//! Defines the [`Linear`] layer seam and its implementations.

mod matmul_nt;
mod packed;

#[cfg(test)]
mod tests;

pub use matmul_nt::LinearMatMulNt;
pub use packed::LinearPackedNeon;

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

/// Asserts the bias contract: when present, one row with a column per weight row `n`.
fn assert_bias_is_one_row_of(bias: Option<&WeightTensor>, n: usize) {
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
