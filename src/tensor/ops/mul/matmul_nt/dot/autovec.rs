//! Provides the autovectorized chunked dot products, generic over [`MulAdd`] lane arithmetic.

use std::marker::PhantomData;

use super::super::FLOATS_IN_VECTOR;
use super::{DotProduct, MatMulNtDot};
use crate::tensor::ops::mul_add::{Fma, MulAdd, Unfused};

/// Keeps 4 independent accumulator vectors in flight to hide FMA latency.
const ACC_VECTORS: usize = 4;

/// Fills every accumulator vector: `FLOATS_IN_VECTOR * ACC_VECTORS` default lanes.
const DEFAULT_LANES: usize = FLOATS_IN_VECTOR * ACC_VECTORS;

/// Computes the dot product over `LANES` independent partial sums via `A`, so LLVM can autovectorize it.
#[derive(Debug, Default, Clone, Copy)]
pub struct DotProductAutoVec<A, const LANES: usize = DEFAULT_LANES> {
    _strategy: PhantomData<A>,
}

/// Aliases the autovec dot with unfused lanes.
pub type DotAutoVecUnfused<const LANES: usize = DEFAULT_LANES> = DotProductAutoVec<Unfused, LANES>;

/// Aliases the autovec dot with fused lanes.
pub type DotAutoVecFma<const LANES: usize = DEFAULT_LANES> = DotProductAutoVec<Fma, LANES>;

/// Aliases the autovec dot kernel with unfused lanes.
pub type MatMulNtAutoVecUnfused<const LANES: usize = DEFAULT_LANES> =
    MatMulNtDot<DotAutoVecUnfused<LANES>>;

/// Aliases the autovec dot kernel with fused lanes.
pub type MatMulNtAutoVecFma<const LANES: usize = DEFAULT_LANES> = MatMulNtDot<DotAutoVecFma<LANES>>;

impl<A: MulAdd, const LANES: usize> DotProduct for DotProductAutoVec<A, LANES> {
    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let (a_chunks, a_tail) = a.as_chunks::<LANES>();
        let (b_chunks, b_tail) = b.as_chunks::<LANES>();

        let mut acc = [0.0f32; LANES];

        for (a_chunk, b_chunk) in a_chunks.iter().zip(b_chunks) {
            for lane in 0..LANES {
                acc[lane] = A::mul_add(a_chunk[lane], b_chunk[lane], acc[lane]);
            }
        }

        let mut sum = 0.0f32;
        for (x, y) in a_tail.iter().zip(b_tail) {
            sum = A::mul_add(*x, *y, sum);
        }
        for lane in acc {
            sum += lane;
        }
        sum
    }
}
