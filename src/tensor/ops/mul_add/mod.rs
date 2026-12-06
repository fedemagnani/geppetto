//! Defines the [`MulAdd`] lane arithmetic the chunked dots and tiled kernels are generic over.

mod scalar;

pub use scalar::{Fma, Unfused};

/// Folds a product into a lane's running total, `x * y + acc`, in [`f32::mul_add`] argument order.
pub trait MulAdd {
    fn mul_add(x: f32, y: f32, acc: f32) -> f32;
}
