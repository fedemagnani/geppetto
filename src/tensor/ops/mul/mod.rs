//! Provides matrix multiplication: the causal `a @ b` and the [`MatMulNtKernel`](matmul_nt::MatMulNtKernel) `a @ b^T` family.

pub mod matmul_nn_causal;
pub mod matmul_nt;

#[cfg(test)]
mod tests;

pub use matmul_nn_causal::matmul_nn_causal;
