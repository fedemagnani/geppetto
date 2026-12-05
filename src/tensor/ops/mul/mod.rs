//! Matrix multiplication: the causal `a @ b` driver, and the `a @ b^T` weight path -- [`MatmulNtKernel`] seam plus
//! its research kernels -- in `matmul_nt`.

// the module shares its function's name, so it must be as visible as the re-export
pub mod matmul_nn_causal;
pub mod matmul_nt;

#[cfg(test)]
mod tests;

pub use matmul_nn_causal::matmul_nn_causal;
