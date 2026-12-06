//! Sample tokens from logits, one [`Sampler`] strategy per struct.

mod candidates;
mod error;
mod greedy;
mod rng;
mod stochastic;
mod top_p;

#[cfg(test)]
mod tests;

pub use candidates::{Candidate, Candidates};
pub use error::SamplingError;
pub use greedy::Greedy;
pub use rng::Rng;
pub use stochastic::{Stochastic, StochasticConfig};
pub use top_p::TopP;

use crate::tokenizer::TokenId;

/// Sample one token from a row of logits, one entry per vocab id.
pub trait Sampler {
    fn sample(&mut self, logits: &[f32]) -> Result<TokenId, SamplingError>;
}
