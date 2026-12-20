//! Provides the [`InnerProduct`] seam for two contiguous rows, its kernel implementations, and the [`MulAdd`] lane arithmetic.

mod autovec;
mod mul_add;
mod naive;

pub(crate) use autovec::{DEFAULT_LANES, tree_sum_lanes};
pub use autovec::{InnerProductAutoVec, InnerProductAutoVecFma, InnerProductAutoVecUnfused};
pub use mul_add::{Fma, MulAdd, Unfused};
pub use naive::InnerProductNaive;

/// Evaluates the inner product of two equal-length contiguous rows.
pub trait InnerProduct {
    fn eval(a: &[f32], b: &[f32]) -> f32;
}
