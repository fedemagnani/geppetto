//! Generates token ids: prefills a prompt, then decodes one token at a time.

mod error;
mod stream;

#[cfg(test)]
mod tests;

pub use error::GenerateError;
pub use stream::Utf8Stream;

use crate::gpt2::{Gpt2Model, Gpt2State};
use crate::sampling::Sampler;
use crate::tensor::MatMulNtKernel;
use crate::tensor::ops::mul::matmul_nt::MatMulNtPackedNeon;
use crate::tokenizer::TokenId;

/// Generates one sequence: owns its state and sampler, hides prefill vs decode, exposes the next token.
pub struct Generator<'a, S: Sampler, K: MatMulNtKernel = MatMulNtPackedNeon> {
    model: &'a Gpt2Model<K>,
    sampler: S,
    state: Gpt2State,
    config: GenerationConfig,
    /// Tokens to feed on the next step: the whole prompt first, then the last sampled token.
    input: Vec<TokenId>,
    n_generated: usize,
    stop_reason: Option<StopReason>,
}

impl<'a, S: Sampler, K: MatMulNtKernel> Generator<'a, S, K> {
    /// Creates a generator over `prompt`, rejecting prompts that are empty or longer than `n_ctx`.
    pub fn new(
        model: &'a Gpt2Model<K>,
        sampler: S,
        config: GenerationConfig,
        prompt: &[TokenId],
    ) -> Result<Generator<'a, S, K>, GenerateError> {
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

        let state = model.new_state();
        let input = prompt.to_vec();
        Ok(Generator {
            state,
            model,
            sampler,
            config,
            input,
            n_generated: 0,
            stop_reason: None,
        })
    }

    /// Generates to completion, collecting every emitted token.
    pub fn generate_all(&mut self) -> Result<Vec<TokenId>, GenerateError> {
        let mut tokens = Vec::new();
        while let Some(token) = self.next_token()? {
            tokens.push(token);
        }
        Ok(tokens)
    }

    /// Samples the next token, or returns `None` once generation has stopped (see [`Self::stop_reason`]).
    pub fn next_token(&mut self) -> Result<Option<TokenId>, GenerateError> {
        let is_stopped = self.stop_reason.is_some();
        if is_stopped {
            return Ok(None);
        }
        let is_max_tokens_reached = self.n_generated >= self.config.max_new_tokens;
        if is_max_tokens_reached {
            self.stop_reason = Some(StopReason::MaxTokens);
            return Ok(None);
        }
        let n_ctx = self.model.hparams().n_ctx;
        let n_kv_after_forward = self.state.n_past() + self.input.len();
        let is_context_full = n_kv_after_forward > n_ctx;
        if is_context_full {
            self.stop_reason = Some(StopReason::ContextFull);
            return Ok(None);
        }

        let logits = self.model.forward(&mut self.state, &self.input)?;
        let token = self.sampler.sample(logits)?;

        self.n_generated += 1;
        self.input.clear();
        self.input.push(token);

        let is_eos = self.config.eos == Some(token);
        if is_eos {
            self.stop_reason = Some(StopReason::Eos);
            return Ok(None);
        }
        Ok(Some(token))
    }

    /// Returns why generation stopped, or `None` while it can continue.
    pub const fn stop_reason(&self) -> Option<StopReason> {
        self.stop_reason
    }

    /// Returns the number of generated tokens, a consumed end-of-sequence token included.
    pub const fn n_generated(&self) -> usize {
        self.n_generated
    }

    pub const fn state(&self) -> &Gpt2State {
        &self.state
    }
}

/// Configures when generation stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    /// Token that ends generation; `None` runs to `max_new_tokens`.
    pub eos: Option<TokenId>,
}

impl Default for GenerationConfig {
    fn default() -> GenerationConfig {
        GenerationConfig {
            max_new_tokens: 64,
            eos: None,
        }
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
