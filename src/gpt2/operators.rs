//! Names the operator sets a GPT-2 model can be built from.

use std::marker::PhantomData;

use crate::tensor::causal_attention::{Attention, AttentionFused, AttentionMatMulNt};
use crate::tensor::ffn::{Ffn, FfnComposed};
use crate::tensor::linear::{Linear, LinearMatMulNt, LinearPackedNeon};
use crate::tensor::matmul_nt::MatMulNtNaive;

/// Names the operator set one GPT-2 model is built from, one associated type per swappable seam.
pub trait Gpt2Operators {
    /// Computes the qkv and attention-output projections and the unembedding.
    type Linear: Linear;
    /// Computes the feed-forward block.
    type Ffn: Ffn;
    /// Computes causal multi-head attention over the KV cache.
    type Attention: Attention;
}

/// Fills the three [`Gpt2Operators`] slots with `L`, `F` and `A`, so every preset is one type alias; never instantiated.
pub struct Gpt2OperatorSlots<L, F, A> {
    _slots: PhantomData<(L, F, A)>,
}

impl<L: Linear, F: Ffn, A: Attention> Gpt2Operators for Gpt2OperatorSlots<L, F, A> {
    type Linear = L;
    type Ffn = F;
    type Attention = A;
}

/// Selects the production CPU operators: panel-packed NEON linears, unfused feed-forward block, fused online-softmax attention.
pub type CpuPacked =
    Gpt2OperatorSlots<LinearPackedNeon, FfnComposed<LinearPackedNeon>, AttentionFused>;

/// Selects the naive reference operators every other preset is checked against.
pub type CpuNaive = Gpt2OperatorSlots<
    LinearMatMulNt<MatMulNtNaive>,
    FfnComposed<LinearMatMulNt<MatMulNtNaive>>,
    AttentionMatMulNt<MatMulNtNaive>,
>;
