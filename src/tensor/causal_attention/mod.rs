//! Defines the [`Attention`] seam for causal multi-head attention and its implementations.

mod fused;
mod matmul_nn_causal;
mod naive;
mod softmax;

#[cfg(test)]
mod tests;

pub use fused::{
    AttentionFused, attention_scores_inner_autovec_values_outer,
    attention_scores_inner_tiled_2d_values_outer, attention_scores_outer_packed_k_values_outer,
};
pub use naive::AttentionNaive;

use crate::tensor::{TensorView, TensorViewMut};

/// Attends causally `out = softmax_causal(q @ k^T / sqrt(head_dim)) @ v` per head over the cached prefix: owns the head split, hides masking and score layout, exposes construction, scratch sizing and eval.
pub trait Attention {
    /// Builds the operator for `n_head` heads splitting the model width evenly, once at model load.
    fn new(n_head: usize) -> Self;

    /// Returns the scratch len in floats one call of up to `max_rows` queries over up to `max_positions` keys needs, 0 if none.
    fn scratch_len(&self, max_rows: usize, max_positions: usize) -> usize;

    /// Evaluates attention of `queries [n_new, n_embd]` over `keys` and `values [n_kv, n_embd]`, the last `n_new` keys being the queries' own positions, into `out [n_new, n_embd]` with at least [`scratch_len(n_new, n_kv)`](Attention::scratch_len) floats of write-before-read scratch, allocating nothing.
    fn eval(
        &self,
        queries: TensorView,
        keys: TensorView,
        values: TensorView,
        out: TensorViewMut,
        scratch: &mut [f32],
    );
}
