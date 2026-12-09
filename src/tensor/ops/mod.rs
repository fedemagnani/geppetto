//! Provides dot-product, matmul, and elementwise-add ops over views, plus the `mul_add` lane arithmetic kernels share.

mod add;
pub mod dot;
pub mod mul;
pub mod mul_add;

pub use add::add;
pub use mul::matmul_nn_causal;

/// Counts the f32 lanes in one 128-bit NEON vector.
pub(crate) const FLOATS_IN_VECTOR: usize = 4;
