use crate::gguf::GgufFile;
use crate::gpt2::ModelError;

/// Holds the GPT-2 hyperparameters read from the `gpt2.*` metadata keys.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HParams {
    /// Context length: the most positions one sequence can hold.
    pub n_ctx: usize,
    /// Embedding dimension (model width), split evenly across the `n_head` heads.
    pub n_embd: usize,
    /// Hidden width of the feed-forward block.
    pub n_ff: usize,
    /// Number of attention heads.
    pub n_head: usize,
    /// Number of transformer blocks.
    pub n_layer: usize,
    /// Layer-norm epsilon, added to the variance before the inverse square root.
    pub eps: f32,
}

impl HParams {
    pub const ARCH: &'static str = "gpt2";

    pub const ARCH_KEY: &'static str = "general.architecture";
    pub const CONTEXT_LENGTH_KEY: &'static str = "gpt2.context_length";
    pub const EMBEDDING_LENGTH_KEY: &'static str = "gpt2.embedding_length";
    pub const FEED_FORWARD_LENGTH_KEY: &'static str = "gpt2.feed_forward_length";
    pub const HEAD_COUNT_KEY: &'static str = "gpt2.attention.head_count";
    pub const BLOCK_COUNT_KEY: &'static str = "gpt2.block_count";
    pub const LAYER_NORM_EPS_KEY: &'static str = "gpt2.attention.layer_norm_epsilon";

    /// Reads the hyperparameters from a GGUF file's metadata, rejecting other architectures.
    pub fn from_gguf(file: &GgufFile) -> Result<HParams, ModelError> {
        let metadata = file.metadata();
        let arch = metadata.get_str(Self::ARCH_KEY)?;
        let is_unsupported_arch = arch != Self::ARCH;
        if is_unsupported_arch {
            return Err(ModelError::UnsupportedArch(arch.into()));
        }

        let n_ctx = metadata.get_u32(Self::CONTEXT_LENGTH_KEY)? as usize;
        let n_embd = metadata.get_u32(Self::EMBEDDING_LENGTH_KEY)? as usize;
        let n_ff = metadata.get_u32(Self::FEED_FORWARD_LENGTH_KEY)? as usize;
        let n_head = metadata.get_u32(Self::HEAD_COUNT_KEY)? as usize;
        let n_layer = metadata.get_u32(Self::BLOCK_COUNT_KEY)? as usize;
        let eps = metadata.get_f32(Self::LAYER_NORM_EPS_KEY)?;
        let hparams = HParams {
            n_ctx,
            n_embd,
            n_ff,
            n_head,
            n_layer,
            eps,
        };
        hparams.validate()?;
        Ok(hparams)
    }

    /// Validates that every dimension is non-zero and `n_embd` splits evenly across heads.
    fn validate(&self) -> Result<(), ModelError> {
        let is_head_count_zero = self.n_head == 0;
        if is_head_count_zero {
            return Err(ModelError::InvalidHParams("head count is zero".into()));
        }
        let is_any_dimension_zero =
            self.n_embd == 0 || self.n_layer == 0 || self.n_ff == 0 || self.n_ctx == 0;
        if is_any_dimension_zero {
            return Err(ModelError::InvalidHParams("a dimension is zero".into()));
        }
        let is_n_embd_indivisible_by_n_head = !self.n_embd.is_multiple_of(self.n_head);
        if is_n_embd_indivisible_by_n_head {
            let reason = format!(
                "n_embd {} is not divisible by n_head {}",
                self.n_embd, self.n_head
            );
            return Err(ModelError::InvalidHParams(reason));
        }
        Ok(())
    }

    /// Returns the head dimension `n_embd / n_head`, exact since `from_gguf` validates divisibility.
    pub const fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }
}
