//! Provides the [`DotProduct`] seam for two contiguous rows and its kernel implementations.

mod autovec;
mod naive;

pub(crate) use autovec::DEFAULT_LANES;
pub use autovec::{DotAutoVecFma, DotAutoVecUnfused, DotProductAutoVec};
pub use naive::DotProductNaive;

/// Computes the dot product of two equal-length contiguous rows.
pub trait DotProduct {
    fn dot(a: &[f32], b: &[f32]) -> f32;
}
