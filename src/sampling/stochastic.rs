use std::num::NonZeroUsize;

use crate::sampling::{Candidates, Rng, Sampler, SamplingError};
use crate::tokenizer::TokenId;

/// Draw a stochastic token after temperature, top-k and top-p, reusing its buffers across calls.
#[derive(Debug)]
pub struct Stochastic {
    temperature: f32,
    top_k: Option<NonZeroUsize>,
    top_p: Option<f32>,
    rng: Rng,
    candidates: Candidates,
    probs: Vec<f32>,
}

impl Stochastic {
    /// Build an untruncated sampler, rejecting a temperature that is not positive.
    pub fn new(temperature: f32, seed: u64) -> Result<Stochastic, SamplingError> {
        let is_invalid_temperature = temperature.is_nan() || temperature <= 0.0;
        if is_invalid_temperature {
            return Err(SamplingError::InvalidTemperature(temperature));
        }
        let rng = Rng::new(seed);
        let candidates = Candidates::new();
        let probs = Vec::new();
        Ok(Stochastic {
            temperature,
            top_k: None,
            top_p: None,
            rng,
            candidates,
            probs,
        })
    }

    /// Keep only the `top_k` highest-logit candidates before drawing.
    pub fn with_top_k(mut self, top_k: NonZeroUsize) -> Stochastic {
        self.top_k = Some(top_k);
        self
    }

    /// Keep only the `top_p` nucleus, applied after top-k, rejecting a `top_p` outside `[0, 1]`.
    pub fn with_top_p(mut self, top_p: f32) -> Result<Stochastic, SamplingError> {
        let is_top_p_outside_unit_range = !(0.0..=1.0).contains(&top_p);
        if is_top_p_outside_unit_range {
            return Err(SamplingError::InvalidTopP(top_p));
        }
        self.top_p = Some(top_p);
        Ok(self)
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
        if let Some(top_p) = self.top_p {
            candidates.keep_top_p(top_p, &mut self.probs);
        }
        candidates.softmax(&mut self.probs);

        let r = self.rng.next_f64();
        let drawn = candidates.draw(&self.probs, r);
        Ok(drawn)
    }
}
