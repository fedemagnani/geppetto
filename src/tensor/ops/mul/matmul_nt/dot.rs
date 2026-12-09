//! Provides the dot-based `matmul_nt` kernel family: one output element per [`DotProduct`] of two contiguous rows.

use std::marker::PhantomData;

use super::assert_matmul_nt_shapes;
use crate::tensor::ops::dot::{
    DEFAULT_LANES, DotAutoVecFma, DotAutoVecUnfused, DotProduct, DotProductNaive,
};
use crate::tensor::{MatMulNt, MatMulNtKernel, TensorView, TensorViewMut, WeightTensor};

/// Lifts a [`DotProduct`] `D` into a matmul_nt kernel: `out[i, j] = D::dot(a row i, b row j)`, raw weights, zero scratch.
#[derive(Debug, Default, Clone, Copy)]
pub struct MatMulNtDot<D> {
    _dot: PhantomData<D>,
}

/// Aliases the naive baseline kernel every research kernel benchmarks against.
pub type MatMulNtNaive = MatMulNtDot<DotProductNaive>;

/// Aliases the autovec dot kernel with unfused lanes.
pub type MatMulNtAutoVecUnfused<const TOT_LANES: usize = DEFAULT_LANES> =
    MatMulNtDot<DotAutoVecUnfused<TOT_LANES>>;

/// Aliases the autovec dot kernel with fused lanes.
pub type MatMulNtAutoVecFma<const TOT_LANES: usize = DEFAULT_LANES> =
    MatMulNtDot<DotAutoVecFma<TOT_LANES>>;

impl<D: DotProduct> MatMulNt for MatMulNtDot<D> {
    fn matmul_nt(a: TensorView, b: TensorView, out: TensorViewMut) {
        matmul_nt_dot::<D>(a, b, out);
    }
}

// TODO: temporary until step 2.
impl<D: DotProduct> MatMulNtKernel for MatMulNtDot<D> {
    type Weights = WeightTensor;

    fn pack(b: WeightTensor) -> WeightTensor {
        b
    }

    fn scratch_len(_m: usize, _k: usize, _n: usize) -> usize {
        0
    }

    fn matmul_nt(a: TensorView, b: &WeightTensor, out: TensorViewMut, _scratch: &mut [f32]) {
        let b_view = b.view();
        matmul_nt_dot::<D>(a, b_view, out);
    }
}

// TODO: temporary until step 4.
/// Computes matmul_nt `out[i, j] = dot(a row i, b row j)` on raw views, in the GGUF `[n, k]` weight convention.
pub fn matmul_nt_naive(a: TensorView, b: TensorView, out: TensorViewMut) {
    matmul_nt_dot::<DotProductNaive>(a, b, out);
}

/// Computes matmul_nt with one `D::dot` per output element.
#[hotpath::measure]
fn matmul_nt_dot<D: DotProduct>(a: TensorView, b: TensorView, mut out: TensorViewMut) {
    let (a_shape, b_shape, out_shape) = (a.shape(), b.shape(), out.shape());
    assert_matmul_nt_shapes(a_shape, b_shape, out_shape);
    let m = a.rows();

    for i in 0..m {
        let a_row = a.row(i);
        let out_row = out.row_mut(i);
        for (j, slot) in out_row.iter_mut().enumerate() {
            let b_row = b.row(j);
            *slot = D::dot(a_row, b_row);
        }
    }
}
