//! Provides the raw-weight linear layer, generic over the [`MatMulNt`] kernel computing its product.

use std::marker::PhantomData;

use super::{Linear, assert_bias_is_one_row_of};
use crate::tensor::{MatMulNt, TensorView, TensorViewMut, WeightTensor};

/// Owns a raw `[n, k]` weight and its bias, hides the matmul_nt kernel `M`, exposes a zero-scratch linear.
pub struct LinearMatMulNt<M> {
    weight: WeightTensor,
    bias: Option<WeightTensor>,
    _kernel: PhantomData<M>,
}

impl<M: MatMulNt> Linear for LinearMatMulNt<M> {
    fn bind(weight: WeightTensor, bias: Option<WeightTensor>) -> LinearMatMulNt<M> {
        let n = weight.rows();
        let given_bias = bias.as_ref();
        assert_bias_is_one_row_of(given_bias, n);
        LinearMatMulNt {
            weight,
            bias,
            _kernel: PhantomData,
        }
    }

    fn scratch_len(&self, _max_rows: usize) -> usize {
        0
    }

    #[hotpath::measure]
    fn eval(&self, input: TensorView, mut out: TensorViewMut, _scratch: &mut [f32]) {
        let weight = self.weight.view();
        let product_out = out.reborrow();
        M::matmul_nt(input, weight, product_out);
        let Some(bias) = &self.bias else {
            return;
        };
        let bias_row = bias.data();
        for r in 0..out.rows() {
            let out_row = out.row_mut(r);
            for (slot, &shift) in out_row.iter_mut().zip(bias_row) {
                *slot += shift;
            }
        }
    }
}
