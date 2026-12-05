use crate::sampling::candidates::validate_logits;
use crate::sampling::{Sampler, SamplingError};
use crate::tokenizer::TokenId;

/// Takes the highest logit, the first one winning a tie.
#[derive(Debug, Default, Clone, Copy)]
pub struct Greedy;

impl Sampler for Greedy {
    #[hotpath::measure]
    fn sample(&mut self, logits: &[f32]) -> Result<TokenId, SamplingError> {
        validate_logits(logits)?;
        let mut best_index = 0;
        for (index, &logit) in logits.iter().enumerate() {
            let is_higher = logit > logits[best_index];
            if is_higher {
                best_index = index;
            }
        }
        Ok(best_index as TokenId)
    }
}
