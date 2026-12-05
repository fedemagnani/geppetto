//! The GPT-2 model: hyperparameters, weights, and the eager forward pass.
//!
//! Reference: `src/models/gpt2.cpp` in llama.cpp. This is a behavioral port --
//! a direct forward pass over view ops and a pre-allocated arena -- not a
//! reimplementation of ggml's compute graph.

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
use crate::tensor::MatmulNtKernel;
use crate::tensor::ops::mul::matmul_nt::MatMulNtPackedNeon;

/// The model, generic over the matmul kernel its five weight matmuls run
/// through (the Q@K^T score matmul in attention stays on the raw
/// [`matmul_nt`](crate::tensor::matmul_nt)). Weights are packed into the kernel's
/// format once at load; swapping kernels is a type parameter, not a rewire.
pub struct Gpt2Model<K: MatmulNtKernel = MatMulNtPackedNeon> {
    /// Hyperparameters
    hparams: HParams,
    /// Model weights, linear ones in the kernel's packed format
    weights: Gpt2Weights<K>,
    /// The matmul implementation; owns its own knobs (tiles, threads, ...)
    matmul_kernel: K,
}

impl Gpt2Model {
    /// Loads with the default [`PackedNeonMatMulNt`] kernel.
    pub fn from_gguf(file: &GgufFile) -> Result<Gpt2Model, ModelError> {
        Gpt2Model::with_kernel(file, MatMulNtPackedNeon)
    }
}

impl<K: MatmulNtKernel> Gpt2Model<K> {
    /// Loads the model and packs its linear weights through `kernel`.
    pub fn with_kernel(file: &GgufFile, kernel: K) -> Result<Gpt2Model<K>, ModelError> {
        let hparams = HParams::from_gguf(file)?;
        let weights = Gpt2Weights::from_gguf(file, &hparams, &kernel)?;
        Ok(Gpt2Model {
            hparams,
            weights,
            matmul_kernel: kernel,
        })
    }

    pub fn hparams(&self) -> &HParams {
        &self.hparams
    }

    pub fn weights(&self) -> &Gpt2Weights<K> {
        &self.weights
    }

    /// A fresh inference state (arena + KV cache) sized for this model.
    pub fn new_state(&self) -> Gpt2State {
        let n_vocab = self.weights.vocabulary_size();
        Gpt2State::new(self.hparams, n_vocab, self.weights.kernel_scratch_len)
    }
}
