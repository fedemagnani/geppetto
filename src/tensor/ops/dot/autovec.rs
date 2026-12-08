//! Provides the autovectorized chunked dot products, generic over [`MulAdd`] lane arithmetic.

use std::marker::PhantomData;

use super::DotProduct;
use crate::tensor::ops::FLOATS_IN_VECTOR;
use crate::tensor::ops::mul_add::{Fma, MulAdd, Unfused};

/// Keeps 4 independent accumulator vectors in flight to hide FMA latency.
const ACC_VECTORS: usize = 4;

/// Fills every accumulator vector: `FLOATS_IN_VECTOR * ACC_VECTORS` default lanes.
pub(crate) const DEFAULT_LANES: usize = FLOATS_IN_VECTOR * ACC_VECTORS;

/// Computes the dot product over `TOT_LANES` independent partial sums via `A`, so LLVM can autovectorize it.
#[derive(Debug, Default, Clone, Copy)]
pub struct DotProductAutoVec<A, const TOT_LANES: usize = DEFAULT_LANES> {
    _strategy: PhantomData<A>,
}

/// Aliases the autovec dot with unfused lanes.
pub type DotAutoVecUnfused<const TOT_LANES: usize = DEFAULT_LANES> =
    DotProductAutoVec<Unfused, TOT_LANES>;

/// Aliases the autovec dot with fused lanes.
pub type DotAutoVecFma<const TOT_LANES: usize = DEFAULT_LANES> = DotProductAutoVec<Fma, TOT_LANES>;

impl<A: MulAdd, const TOT_LANES: usize> DotProduct for DotProductAutoVec<A, TOT_LANES> {
    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let (a_chunks, a_tail) = a.as_chunks::<TOT_LANES>();
        let (b_chunks, b_tail) = b.as_chunks::<TOT_LANES>();

        let mut acc = [0.0f32; TOT_LANES];

        for (a_chunk, b_chunk) in a_chunks.iter().zip(b_chunks) {
            for lane in 0..TOT_LANES {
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
