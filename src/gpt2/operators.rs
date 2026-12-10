//! Names the operator sets a GPT-2 model can be built from.

use std::marker::PhantomData;

use crate::tensor::attention::{Attention, AttentionComposed};
use crate::tensor::ffn::{Ffn, FfnComposed};
use crate::tensor::linear::{Linear, LinearMatMulNt, LinearPackedNeon};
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

/// Fills the three [`Gpt2Operators`] slots with `L`, `F` and `A`, so every preset is one type alias; never instantiated.
pub struct Gpt2OperatorSlots<L, F, A> {
    _slots: PhantomData<(L, F, A)>,
}

impl<L: Linear, F: Ffn, A: Attention> Gpt2Operators for Gpt2OperatorSlots<L, F, A> {
    type Linear = L;
    type Ffn = F;
    type Attention = A;
}

/// Fills the slots with linear `L`, a feed-forward block composed of `L`, and attention composed over score kernel `M`.
pub type ComposedSlots<L, M> = Gpt2OperatorSlots<L, FfnComposed<L>, AttentionComposed<M>>;

/// Selects the production CPU operators: panel-packed NEON linears, unfused feed-forward block, unfused attention with naive score dots.
pub type CpuPacked = ComposedSlots<LinearPackedNeon, MatMulNtNaive>;

/// Selects the naive reference operators every other preset is checked against.
pub type CpuNaive = ComposedSlots<LinearMatMulNt<MatMulNtNaive>, MatMulNtNaive>;
