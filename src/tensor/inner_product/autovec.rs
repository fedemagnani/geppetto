//! Provides the autovectorized chunked FMA inner product.

use super::InnerProduct;
use crate::tensor::FLOATS_IN_VECTOR;

/// Keeps 4 independent accumulator vectors in flight to hide FMA latency.
const ACC_VECTORS: usize = 4;

/// Fills every accumulator vector: `FLOATS_IN_VECTOR * ACC_VECTORS` default lanes.
pub(crate) const DEFAULT_LANES: usize = FLOATS_IN_VECTOR * ACC_VECTORS;

/// Evaluates the inner product over `TOT_LANES` independent FMA partial sums, so LLVM can autovectorize it.
#[derive(Debug, Default, Clone, Copy)]
pub struct InnerProductAutoVec<const TOT_LANES: usize = DEFAULT_LANES>;

impl<const TOT_LANES: usize> InnerProduct for InnerProductAutoVec<TOT_LANES> {
    #[inline(always)]
    fn eval(a: &[f32], b: &[f32]) -> f32 {
        let (a_chunks, a_tail) = a.as_chunks::<TOT_LANES>();
        let (b_chunks, b_tail) = b.as_chunks::<TOT_LANES>();

        let mut acc = [0.0f32; TOT_LANES];

        for (a_chunk, b_chunk) in a_chunks.iter().zip(b_chunks) {
            for lane in 0..TOT_LANES {
                acc[lane] = a_chunk[lane].mul_add(b_chunk[lane], acc[lane]);
            }
        }

        let mut tail_sum = 0.0f32;
        for (x, y) in a_tail.iter().zip(b_tail) {
            tail_sum = x.mul_add(*y, tail_sum);
        }
        let lane_sum = tree_sum_lanes(&acc);
        lane_sum + tail_sum
    }
}

/// Tree-reduces a lane array so LLVM emits vector `fadd.4s` + `faddp` instead of a serial scalar `fadd` chain.
#[inline(always)]
pub(crate) fn tree_sum_lanes<const LANES: usize>(lanes: &[f32; LANES]) -> f32 {
    let (quads, remainder) = lanes.as_chunks::<FLOATS_IN_VECTOR>();
    let mut total = match quads.split_first() {
        Some((&first, rest)) => {
            let mut vec_sum = first;
            for quad in rest {
                for i in 0..FLOATS_IN_VECTOR {
                    vec_sum[i] += quad[i];
                }
            }
            let even_pair = vec_sum[0] + vec_sum[2];
            let odd_pair = vec_sum[1] + vec_sum[3];
            even_pair + odd_pair
        }
        None => 0.0,
    };
    for &x in remainder {
        total += x;
    }
    total
}
