//! Provides parametrized layers over views: `norm`, `get_rows` and the [`Linear`] layers.

mod get_rows;
mod linear;
mod norm;

pub use get_rows::get_rows;
pub use linear::{Linear, LinearMatMulNt, LinearPackedNeon, linear};
pub use norm::norm;
