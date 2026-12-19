//! Provides the [`DotProduct`] seam for two contiguous rows, its kernel implementations, and the [`MulAdd`] lane arithmetic they and the tiled matmul_nt kernels are generic over.

mod autovec;
mod mul_add;
mod naive;

pub(crate) use autovec::{DEFAULT_LANES, tree_sum_lanes};
pub use autovec::{DotAutoVecFma, DotAutoVecUnfused, DotProductAutoVec};
pub use mul_add::{Fma, MulAdd, Unfused};
pub use naive::DotProductNaive;

/// Computes the dot product of two equal-length contiguous rows.
pub trait DotProduct {
    fn dot(a: &[f32], b: &[f32]) -> f32;
}
