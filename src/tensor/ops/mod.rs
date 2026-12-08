//! Provides dot-product, matmul, and elementwise-add ops over views, plus the `mul_add` lane arithmetic kernels share.

mod add;
pub mod dot;
mod matmul_nn_causal;
pub mod matmul_nt;
pub mod mul_add;

pub use add::add;
pub use matmul_nn_causal::matmul_nn_causal;

/// Counts the f32 lanes in one 128-bit NEON vector.
const FLOATS_IN_VECTOR: usize = 4;
