use crate::tensor::{TensorView, TensorViewMut};

use super::{DotProduct, MatMulNtDot, matmul_nt_dot};

/// Computes matmul_nt `out[i, j] = dot(a row i, b row j)` on raw views, in the GGUF `[n, k]` weight convention.
pub fn matmul_nt_naive(a: TensorView, b: TensorView, out: TensorViewMut) {
    matmul_nt_dot::<DotProductNaive>(a, b, out);
}

/// Aliases the naive baseline kernel every research kernel benchmarks against.
pub type MatMulNtNaive = MatMulNtDot<DotProductNaive>;

/// Computes the naive serial dot product: one accumulator, the semantic baseline.
#[derive(Debug, Default, Clone, Copy)]
pub struct DotProductNaive;

impl DotProduct for DotProductNaive {
    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
}
