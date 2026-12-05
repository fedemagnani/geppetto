//! Matmul and elementwise-add drivers, one per file: free functions over
//! views ([`mul::matmul_nt`], [`matmul_nn_causal`], [`add`]).
//! The lane-arithmetic strategies the kernels share live in `mul_add`.
//! Nonlinear functions live in `activation`, parametrized layers in `layer`.

mod add;
pub mod mul;
pub mod mul_add;

pub use add::add;
pub use mul::matmul_nn_causal;
