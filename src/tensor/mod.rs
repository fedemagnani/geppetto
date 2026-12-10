//! Provides CPU tensors and the ops the GPT-2 forward pass is built from.

pub mod attention;
mod dtype;
mod error;
pub mod ffn;
pub mod layer;
pub mod linear;
pub mod ops;
mod shape;
mod view;
mod weight;

#[cfg(any(test, feature = "test-utils"))]
pub mod test;

pub use dtype::DType;
pub use error::TensorError;
pub use ops::add;
pub use ops::mul::matmul_nt::MatMulNt;
pub use shape::Shape;
pub use view::{TensorView, TensorViewMut};
pub use weight::WeightTensor;
