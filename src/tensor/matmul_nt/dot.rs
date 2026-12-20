//! Provides the inner-product `matmul_nt` kernel family: one output element per [`InnerProduct`] of two contiguous rows.
// TODO: temporary until matmul_nt is removed in step 2.

use std::marker::PhantomData;

use super::assert_matmul_nt_shapes;
use crate::tensor::inner_product::{
    DEFAULT_LANES, InnerAutoVecFma, InnerAutoVecUnfused, InnerNaive, InnerProduct,
};
use crate::tensor::{MatMulNt, TensorView, TensorViewMut};

/// Lifts an [`InnerProduct`] `I` into a matmul_nt kernel: `out[i, j] = I::eval(a row i, b row j)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct MatMulNtDot<I> {
    _inner: PhantomData<I>,
}

/// Aliases the naive baseline kernel every research kernel benchmarks against.
pub type MatMulNtNaive = MatMulNtDot<InnerNaive>;

/// Aliases the autovec inner-product kernel with unfused lanes.
pub type MatMulNtAutoVecUnfused<const TOT_LANES: usize = DEFAULT_LANES> =
    MatMulNtDot<InnerAutoVecUnfused<TOT_LANES>>;

/// Aliases the autovec inner-product kernel with fused lanes.
pub type MatMulNtAutoVecFma<const TOT_LANES: usize = DEFAULT_LANES> =
    MatMulNtDot<InnerAutoVecFma<TOT_LANES>>;

impl<I: InnerProduct> MatMulNt for MatMulNtDot<I> {
    fn matmul_nt(a: TensorView, b: TensorView, out: TensorViewMut) {
        matmul_nt_dot::<I>(a, b, out);
    }
}

/// Computes matmul_nt with one `I::eval` per output element.
#[hotpath::measure]
fn matmul_nt_dot<I: InnerProduct>(a: TensorView, b: TensorView, mut out: TensorViewMut) {
    let (a_shape, b_shape, out_shape) = (a.shape(), b.shape(), out.shape());
    assert_matmul_nt_shapes(a_shape, b_shape, out_shape);
    let m = a.rows();

    for i in 0..m {
        let a_row = a.row(i);
        let out_row = out.row_mut(i);
        for (j, slot) in out_row.iter_mut().enumerate() {
            let b_row = b.row(j);
            *slot = I::eval(a_row, b_row);
        }
    }
}
