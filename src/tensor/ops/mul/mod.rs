//! Provides matrix multiplication: the causal `a @ b` and the [`MatMulNt`](matmul_nt::MatMulNt) `a @ b^T` family.

pub mod matmul_nn_causal;
pub mod matmul_nt;

#[cfg(test)]
mod tests;

pub use matmul_nn_causal::matmul_nn_causal;
