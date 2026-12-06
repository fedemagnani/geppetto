//! Provides the scalar [`MulAdd`](super::MulAdd) strategies: fused and unfused.

mod fma;
mod unfused;

pub use fma::Fma;
pub use unfused::Unfused;
