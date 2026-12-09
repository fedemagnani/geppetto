//! Provides the panel-packed NEON linear layer, packing its weight once at construction.

use super::{Linear, assert_bias_is_one_row_of};
use crate::tensor::ops::mul::matmul_nt::{PackedPanels, matmul_nt_packed};
use crate::tensor::{TensorView, TensorViewMut, WeightTensor};

/// Owns a panel-packed `[n, k]` weight and its bias, hides the panel format, exposes a NEON-tiled linear.
pub struct LinearPackedNeon<const ROWS: usize = 8, const VECS: usize = 2> {
    panels: PackedPanels<ROWS, VECS>,
    bias: Option<WeightTensor>,
}

impl<const ROWS: usize, const VECS: usize> Linear for LinearPackedNeon<ROWS, VECS> {
    fn bind(weight: WeightTensor, bias: Option<WeightTensor>) -> LinearPackedNeon<ROWS, VECS> {
        let n = weight.rows();
        let given_bias = bias.as_ref();
        assert_bias_is_one_row_of(given_bias, n);
        let panels = PackedPanels::pack(weight);
        LinearPackedNeon { panels, bias }
    }

    fn scratch_len(&self, max_rows: usize) -> usize {
        self.panels.scratch_len(max_rows)
    }

    #[hotpath::measure]
    fn eval(&self, input: TensorView, mut out: TensorViewMut, scratch: &mut [f32]) {
        let product_out = out.reborrow();
        matmul_nt_packed::<ROWS, VECS>(input, &self.panels, product_out, scratch);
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
