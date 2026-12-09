//! Defines the [`Ffn`] feed-forward seam and its implementations.

mod composed;
mod gelu;

pub use composed::FfnComposed;

use crate::tensor::{TensorView, TensorViewMut, WeightTensor};

/// Applies the GELU feed-forward block `out = down(gelu(up(input)))` for the weights it was built from: owns the weight formats and the hidden activations, hides fusion, exposes construction, scratch sizing and eval.
pub trait Ffn {
    /// Builds the block from the `[n_ff, n_embd]` up and `[n_embd, n_ff]` down weights with their single-row biases, once at model load.
    fn bind(
        up_weight: WeightTensor,
        up_bias: WeightTensor,
        down_weight: WeightTensor,
        down_bias: WeightTensor,
    ) -> Self;

    /// Returns the scratch len in floats one call of up to `max_rows` input rows needs, 0 if none.
    fn scratch_len(&self, max_rows: usize) -> usize;

    /// Evaluates the block on `input [m, n_embd]` into `out [m, n_embd]` with at least [`scratch_len(m)`](Ffn::scratch_len) floats of write-before-read scratch, allocating nothing.
    fn eval(&self, input: TensorView, out: TensorViewMut, scratch: &mut [f32]);
}
