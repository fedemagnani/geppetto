//! Provides parametrized layers over views: `norm` and `get_rows`.

mod get_rows;
mod norm;

pub use get_rows::get_rows;
pub use norm::norm;
