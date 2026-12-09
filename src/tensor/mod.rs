//! Provides CPU tensors and the ops the GPT-2 forward pass is built from.

mod activation;
mod dtype;
mod error;
pub mod layer;
pub mod ops;
mod shape;
mod view;
mod weight;

#[cfg(any(test, feature = "test-utils"))]
pub mod test;

pub use activation::{gelu, softmax_causal};
pub use dtype::DType;
pub use error::TensorError;
pub use ops::mul::matmul_nt::{MatMulNt, MatMulNtKernel, matmul_nt_naive};
pub use ops::{add, matmul_nn_causal};
pub use shape::Shape;
pub use view::{TensorView, TensorViewMut};
pub use weight::WeightTensor;
