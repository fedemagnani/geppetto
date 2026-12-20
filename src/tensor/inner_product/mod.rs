//! Provides the [`InnerProduct`] seam for two contiguous rows and its kernel implementations.

mod autovec;
mod naive;

pub use autovec::InnerProductAutoVec;
pub(crate) use autovec::{DEFAULT_LANES, tree_sum_lanes};
pub use naive::InnerProductNaive;

/// Evaluates the inner product of two equal-length contiguous rows.
pub trait InnerProduct {
    fn eval(a: &[f32], b: &[f32]) -> f32;
}
