//! Generates token ids: prefills a prompt, then decodes one token at a time.

mod error;
mod stream;

#[cfg(test)]
mod tests;

use std::iter::FusedIterator;

pub use error::GenerateError;
pub use stream::Utf8Stream;

use crate::gpt2::{Gpt2Model, Gpt2Operators, Gpt2Sequence};
use crate::sampling::Sampler;
use crate::tokenizer::TokenId;

/// Generates one sequence: owns its sequence and sampler, hides prefill vs decode, exposes the next token.
pub struct Generator<'a, S: Sampler, O: Gpt2Operators> {
    model: &'a Gpt2Model<O>,
    sampler: S,
    sequence: Gpt2Sequence,
    config: GenerationConfig,
    /// Tokens to feed on the next step: the whole prompt first, then the last sampled token.
    input: Vec<TokenId>,
    n_generated: usize,
}

impl<'a, S: Sampler, O: Gpt2Operators> Generator<'a, S, O> {
    /// Creates a generator over `prompt`, rejecting prompts that are empty or longer than `n_ctx`.
    pub fn new(
        model: &'a Gpt2Model<O>,
        sampler: S,
        config: GenerationConfig,
        prompt: &[TokenId],
    ) -> Result<Generator<'a, S, O>, GenerateError> {
        let is_prompt_empty = prompt.is_empty();
        if is_prompt_empty {
            return Err(GenerateError::EmptyPrompt);
        }
        let n_ctx = model.hparams().n_ctx;
        let n_prompt = prompt.len();
        let is_prompt_too_long = n_prompt > n_ctx;
        if is_prompt_too_long {
            return Err(GenerateError::PromptTooLong { n_prompt, n_ctx });
        }

        let sequence = model.new_sequence();
        let input = prompt.to_vec();
        Ok(Generator {
            sequence,
            model,
            sampler,
            config,
            input,
            n_generated: 0,
        })
    }

    /// Derives why generation stopped from the counters, or `None` while it can continue.
    pub fn stop_reason(&self) -> Option<StopReason> {
        let has_generated = self.n_generated > 0;
        let last_input = self.input.last().copied();
        let is_eos_sampled = has_generated && last_input == self.config.eos;
        if is_eos_sampled {
            return Some(StopReason::Eos);
        }
        let is_max_tokens_reached = self.n_generated >= self.config.max_new_tokens;
        if is_max_tokens_reached {
            return Some(StopReason::MaxTokens);
        }
        let n_ctx = self.model.hparams().n_ctx;
        let n_kv_after_forward = self.sequence.n_past() + self.input.len();
        let is_context_full = n_kv_after_forward > n_ctx;
        if is_context_full {
            return Some(StopReason::ContextFull);
        }
        None
    }

    /// Forwards the pending input and samples from its last position, committing the token as the next input.
    fn sample_next_token(&mut self) -> Result<TokenId, GenerateError> {
        let logits = self.model.forward(&mut self.sequence, &self.input)?;
        let token = self.sampler.sample(logits)?;
        self.n_generated += 1;
        self.input.clear();
        self.input.push(token);
        Ok(token)
    }

    /// Returns the number of generated tokens, a consumed end-of-sequence token included.
    pub const fn n_generated(&self) -> usize {
        self.n_generated
    }

    pub const fn sequence(&self) -> &Gpt2Sequence {
        &self.sequence
    }
}

/// Yields sampled tokens until [`Generator::stop_reason`] is set; stop at the first `Err`, as the sequence is left mid-step.
impl<S: Sampler, O: Gpt2Operators> Iterator for Generator<'_, S, O> {
    type Item = Result<TokenId, GenerateError>;

    fn next(&mut self) -> Option<Self::Item> {
        let is_stopped = self.stop_reason().is_some();
        if is_stopped {
            return None;
        }
        let token = match self.sample_next_token() {
            Ok(token) => token,
            Err(error) => return Some(Err(error)),
        };
        let is_eos = self.config.eos == Some(token);
        if is_eos {
            return None;
        }
        Some(Ok(token))
    }
}

impl<S: Sampler, O: Gpt2Operators> FusedIterator for Generator<'_, S, O> {}

/// Configures when generation stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationConfig {
    max_new_tokens: usize,
    /// Token that ends generation; `None` runs to `max_new_tokens`.
    eos: Option<TokenId>,
}

impl GenerationConfig {
    /// Stops after `max_new_tokens`, with no end-of-sequence token.
    pub const fn new(max_new_tokens: usize) -> GenerationConfig {
        GenerationConfig {
            max_new_tokens,
            eos: None,
        }
    }

    /// Also stops, consuming it, when `eos` is sampled.
    pub const fn with_eos(mut self, eos: TokenId) -> GenerationConfig {
        self.eos = Some(eos);
        self
    }
}

/// Names the reason generation had to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// `max_new_tokens` were produced.
    MaxTokens,
    /// The end-of-sequence token was sampled; it is consumed, not emitted.
    Eos,
    /// The context window is full, so no further token could be forwarded.
    ContextFull,
}
