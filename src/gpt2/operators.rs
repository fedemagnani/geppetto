//! Names the operator sets a GPT-2 model can be built from.

use crate::tensor::attention::{Attention, AttentionComposed};
use crate::tensor::ffn::{Ffn, FfnComposed};
use crate::tensor::linear::{Linear, LinearPackedNeon};
use crate::tensor::ops::mul::matmul_nt::MatMulNtNaive;

/// Names the operator set one GPT-2 model is built from, one associated type per swappable seam.
pub trait Gpt2Operators {
    /// Computes the qkv and attention-output projections and the unembedding.
    type Linear: Linear;
    /// Computes the feed-forward block.
    type Ffn: Ffn;
    /// Computes causal multi-head attention over the KV cache.
    type Attention: Attention;
}

/// Selects the production CPU operators: panel-packed NEON linears, unfused feed-forward block, unfused attention with naive score dots.
pub struct CpuPacked;

impl Gpt2Operators for CpuPacked {
    type Linear = LinearPackedNeon;
    type Ffn = FfnComposed<LinearPackedNeon>;
    type Attention = AttentionComposed<MatMulNtNaive>;
}
