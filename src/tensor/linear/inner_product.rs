//! Evaluates a linear layer via pointwise inner products: one [`InnerProduct`] per output cell.

use std::marker::PhantomData;

use super::{Linear, add_bias, assert_bias_is_one_row_of, assert_linear_shapes};
use crate::tensor::inner_product::{
    DEFAULT_LANES, InnerProduct, InnerProductAutoVecFma, InnerProductAutoVecUnfused,
    InnerProductNaive,
};
use crate::tensor::{TensorView, TensorViewMut, WeightTensor};

/// Evaluates a linear layer via pointwise inner products: owns the raw weight-and-bias tensors, hides inner-product kernel `I`, exposes a zero-scratch linear.
pub struct LinearInnerProduct<I = InnerProductNaive> {
    weight: WeightTensor,
    bias: Option<WeightTensor>,
    _inner: PhantomData<I>,
}

/// Aliases the naive reference linear every other linear kernel is checked against.
pub type LinearInnerProductNaive = LinearInnerProduct<InnerProductNaive>;

/// Aliases [`LinearInnerProduct`] with unfused autovectorized inner products.
pub type LinearInnerProductAutoVecUnfused<const TOT_LANES: usize = DEFAULT_LANES> =
    LinearInnerProduct<InnerProductAutoVecUnfused<TOT_LANES>>;

/// Aliases [`LinearInnerProduct`] with fused FMA autovectorized inner products.
pub type LinearInnerProductAutoVecFma<const TOT_LANES: usize = DEFAULT_LANES> =
    LinearInnerProduct<InnerProductAutoVecFma<TOT_LANES>>;

impl<I: InnerProduct> Linear for LinearInnerProduct<I> {
    fn bind(weight: WeightTensor, bias: Option<WeightTensor>) -> LinearInnerProduct<I> {
        let n = weight.rows();
        let given_bias = bias.as_ref();
        assert_bias_is_one_row_of(given_bias, n);
        LinearInnerProduct {
            weight,
            bias,
            _inner: PhantomData,
        }
    }

    fn scratch_len(&self, _max_rows: usize) -> usize {
        0
    }

    #[hotpath::measure]
    fn eval(&self, input: TensorView, mut out: TensorViewMut, _scratch: &mut [f32]) {
        let weight = self.weight.view();
        let (input_shape, weight_shape, out_shape) = (input.shape(), weight.shape(), out.shape());
        assert_linear_shapes(input_shape, weight_shape, out_shape);

        let m = input.rows();
        for i in 0..m {
            let input_row = input.row(i);
            let out_row = out.row_mut(i);
            for (j, slot) in out_row.iter_mut().enumerate() {
                let weight_row = weight.row(j);
                *slot = I::eval(input_row, weight_row);
            }
        }
        let given_bias = self.bias.as_ref();
        add_bias(out, given_bias);
    }
}
