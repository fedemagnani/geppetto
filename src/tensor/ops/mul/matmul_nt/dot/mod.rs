//! Provides the dot-product kernel family: one output element per dot of two contiguous rows.

mod autovec;
mod naive;

pub use autovec::{
    DotAutoVecFma, DotAutoVecUnfused, DotProductAutoVec, MatMulNtAutoVecFma, MatMulNtAutoVecUnfused,
};
pub use naive::{DotProductNaive, MatMulNtNaive, matmul_nt};

use std::marker::PhantomData;

use super::assert_matmul_nt_shapes;
use crate::tensor::{MatMulNtKernel, TensorView, TensorViewMut, WeightTensor};

/// Computes the dot product of two equal-length contiguous rows.
pub trait DotProduct {
    fn dot(a: &[f32], b: &[f32]) -> f32;
}

/// Lifts a [`DotProduct`] `D` into a matmul_nt kernel: `out[i, j] = D::dot(a row i, b row j)`, raw weights, zero scratch.
#[derive(Debug, Default, Clone, Copy)]
pub struct MatMulNtDot<D> {
    _dot: PhantomData<D>,
}

impl<D: DotProduct> MatMulNtKernel for MatMulNtDot<D> {
    type Weights = WeightTensor;

    fn pack(&self, b: WeightTensor) -> WeightTensor {
        b
    }

    fn scratch_len(&self, _m: usize, _k: usize, _n: usize) -> usize {
        0
    }

    fn matmul_nt(&self, a: TensorView, b: &WeightTensor, out: TensorViewMut, _scratch: &mut [f32]) {
        let b_view = b.view();
        matmul_nt_dot::<D>(a, b_view, out);
    }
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
