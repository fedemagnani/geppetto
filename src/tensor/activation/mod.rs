//! Provides in-place activation functions over views: `gelu` and `softmax_causal`.

mod gelu;
mod softmax;

pub use gelu::gelu;
pub use softmax::softmax_causal;
