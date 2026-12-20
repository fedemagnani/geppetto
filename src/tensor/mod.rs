//! Provides CPU tensor views, the swappable operators the GPT-2 forward pass is built from, and the kernels they share.

mod add;
pub mod causal_attention;
mod dtype;
mod error;
mod exp;
pub mod ffn;
mod get_rows;
pub mod inner_product;
pub mod linear;
pub mod matmul_nt;
mod norm;
mod shape;
mod view;
mod weight;

#[cfg(any(test, feature = "test-utils"))]
pub mod test;

pub use add::add;
pub use dtype::DType;
pub use error::TensorError;
pub use get_rows::get_rows;
pub use matmul_nt::MatMulNt;
pub use norm::norm;
pub use shape::Shape;
pub use view::{TensorView, TensorViewMut};
pub use weight::WeightTensor;

/// Counts the f32 lanes in one 128-bit NEON vector.
pub(crate) const FLOATS_IN_VECTOR: usize = 4;
