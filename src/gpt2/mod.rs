//! Runs the GPT-2 model: hyperparameters, weights, and the eager forward pass.

mod attention;
mod error;
mod forward;
mod hparams;
mod layout;
mod state;
mod weights;

#[cfg(test)]
pub(crate) mod test;

pub use error::ModelError;
pub use hparams::HParams;
pub use state::Gpt2State;
pub use weights::{Gpt2TransformerWeights, Gpt2Weights};

use crate::gguf::GgufFile;
use crate::tensor::MatMulNtKernel;
use crate::tensor::ops::mul::matmul_nt::MatMulNtPackedNeon;

/// Owns the GPT-2 model's hyperparameters and weights, hides the kernel's packed format, exposes `forward`.
pub struct Gpt2Model<K: MatMulNtKernel = MatMulNtPackedNeon> {
    hparams: HParams,
    weights: Gpt2Weights<K>,
    matmul_kernel: K,
}

impl Gpt2Model {
    /// Loads the model from a GGUF file with the default [`MatMulNtPackedNeon`] kernel.
    pub fn from_gguf(file: &GgufFile) -> Result<Gpt2Model, ModelError> {
        Gpt2Model::from_gguf_with_kernel(file, MatMulNtPackedNeon)
    }
}

impl<K: MatMulNtKernel> Gpt2Model<K> {
    /// Loads the model from a GGUF file, packing its linear weights through `kernel`.
    pub fn from_gguf_with_kernel(file: &GgufFile, kernel: K) -> Result<Gpt2Model<K>, ModelError> {
        let hparams = HParams::from_gguf(file)?;
        let weights = Gpt2Weights::from_gguf(file, &hparams, &kernel)?;
        Ok(Gpt2Model {
            hparams,
            weights,
            matmul_kernel: kernel,
        })
    }

    /// Creates a fresh inference state (arena + KV cache) sized for this model.
    pub fn new_state(&self) -> Gpt2State {
        let n_vocab = self.weights.vocabulary_size();
        Gpt2State::new(self.hparams, n_vocab, self.weights.kernel_scratch_len)
    }

    pub fn hparams(&self) -> &HParams {
        &self.hparams
    }

    pub fn weights(&self) -> &Gpt2Weights<K> {
        &self.weights
    }
}
