//! Sample tokens from logits, one [`Sampler`] strategy per struct.

mod candidates;
mod error;
mod greedy;
mod rng;
mod stochastic;

#[cfg(test)]
mod tests;

pub use candidates::{Candidate, Candidates};
pub use error::SamplingError;
pub use greedy::Greedy;
pub use rng::Rng;
pub use stochastic::Stochastic;

use crate::tokenizer::TokenId;

/// Sample one token from a row of logits, one entry per vocab id.
pub trait Sampler {
    fn sample(&mut self, logits: &[f32]) -> Result<TokenId, SamplingError>;
}

/// Rejects an empty row and any NaN logit, which would poison every comparison downstream.
fn validate_logits(logits: &[f32]) -> Result<(), SamplingError> {
    let is_empty_row = logits.is_empty();
    if is_empty_row {
        return Err(SamplingError::EmptyLogits);
    }
    let nan_index = logits.iter().position(|logit| logit.is_nan());
    if let Some(index) = nan_index {
        return Err(SamplingError::NaNLogit { index });
    }
    Ok(())
}
