use std::num::NonZeroUsize;

use crate::sampling::{Candidates, Rng, Sampler, SamplingError, TopP};
use crate::tokenizer::TokenId;

/// Draw a stochastic token after temperature, top-k and top-p, reusing its buffers across calls.
#[derive(Debug)]
pub struct Stochastic {
    temperature: f32,
    top_k: Option<NonZeroUsize>,
    top_p: Option<TopP>,
    rng: Rng,
    candidates: Candidates,
    probs: Vec<f32>,
}

impl Stochastic {
    pub fn new(config: StochasticConfig) -> Result<Stochastic, SamplingError> {
        config.validate()?;

        let top_k = NonZeroUsize::new(config.top_k);
        let is_top_p_enabled = config.top_p < 1.0;
        let top_p = is_top_p_enabled.then(|| TopP::new(config.top_p, config.min_keep));
        let rng = Rng::new(config.seed);
        let candidates = Candidates::new();
        let probs = Vec::new();
        Ok(Stochastic {
            temperature: config.temperature,
            top_k,
            top_p,
            rng,
            candidates,
            probs,
        })
    }
}

impl Sampler for Stochastic {
    #[hotpath::measure]
    fn sample(&mut self, logits: &[f32]) -> Result<TokenId, SamplingError> {
        let candidates = &mut self.candidates;
        candidates.reset_from_logits(logits)?;
        candidates.divide_logits(self.temperature);
        if let Some(top_k) = self.top_k {
            candidates.keep_top_k(top_k);
        }
        if let Some(top_p) = &self.top_p {
            top_p.apply(candidates, &mut self.probs);
        }
        candidates.softmax(&mut self.probs);

        let r = self.rng.next_f64();
        let Some(drawn) = candidates.draw(&self.probs, r) else {
            return Err(SamplingError::EmptyLogits);
        };
        Ok(drawn)
    }
}

/// Configure the knobs of a [`Stochastic`] sampler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StochasticConfig {
    /// Logit scaling; must be positive.
    pub temperature: f32,
    /// Keep the `k` highest-logit candidates; `0` disables.
    pub top_k: usize,
    /// Keep the shortest prefix whose probabilities reach `p`; `>= 1` disables.
    pub top_p: f32,
    /// Floor on the candidate count [`TopP`] may leave.
    pub min_keep: NonZeroUsize,
    /// Seed for the draw, never taken from the environment.
    pub seed: u64,
}

impl StochasticConfig {
    fn validate(&self) -> Result<(), SamplingError> {
        let is_invalid_temperature = self.temperature.is_nan() || self.temperature <= 0.0;
        if is_invalid_temperature {
            return Err(SamplingError::InvalidTemperature(self.temperature));
        }
        let is_top_p_outside_unit_range = !(0.0..=1.0).contains(&self.top_p);
        if is_top_p_outside_unit_range {
            return Err(SamplingError::InvalidTopP(self.top_p));
        }
        Ok(())
    }
}
