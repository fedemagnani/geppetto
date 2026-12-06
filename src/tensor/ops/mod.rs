//! Provides matmul and elementwise-add ops over views, plus the `mul_add` lane arithmetic kernels share.

mod add;
pub mod mul;
pub mod mul_add;

pub use add::add;
pub use mul::matmul_nn_causal;
