//! Evaluates a linear layer via 1D-tiled inner products: one loaded input chunk reused across `K_TILE` weight rows.

use super::{Linear, add_bias, assert_bias_is_one_row_of, assert_linear_shapes};
use crate::tensor::inner_product::{InnerProduct, InnerProductAutoVec, tree_sum_lanes};
use crate::tensor::{TensorView, TensorViewMut, WeightTensor};

/// Evaluates a linear layer via 1D-tiled inner products (`1 x K_TILE`): owns the raw weight-and-bias tensors, hides row-group register tiling, exposes a zero-scratch linear.
pub struct LinearInnerProductTiled1d<const K_TILE: usize = 2, const TOT_LANES: usize = 16> {
    weight: WeightTensor,
    bias: Option<WeightTensor>,
}

impl<const K_TILE: usize, const TOT_LANES: usize> Linear
    for LinearInnerProductTiled1d<K_TILE, TOT_LANES>
{
    fn bind(
        weight: WeightTensor,
        bias: Option<WeightTensor>,
    ) -> LinearInnerProductTiled1d<K_TILE, TOT_LANES> {
        const {
            let is_non_empty_tile = K_TILE > 0 && TOT_LANES > 0;
            assert!(is_non_empty_tile);
        }
        let k = weight.rows();
        let given_bias = bias.as_ref();
        assert_bias_is_one_row_of(given_bias, k);
        LinearInnerProductTiled1d { weight, bias }
    }

    fn scratch_len(&self, _max_rows: usize) -> usize {
        0
    }

    #[hotpath::measure]
    fn eval(&self, input: TensorView, mut out: TensorViewMut, _scratch: &mut [f32]) {
        let weight = self.weight.view();
        let product_out = out.reborrow();
        matmul_inner_product_tiled_1d::<K_TILE, TOT_LANES>(input, weight, product_out);
        let given_bias = self.bias.as_ref();
        add_bias(out, given_bias);
    }
}

/// Computes `out = input @ weight^T` in `1 x K_TILE` tiles, each input chunk of `TOT_LANES` loaded once and reused across `K_TILE` weight rows.
pub fn matmul_inner_product_tiled_1d<const K_TILE: usize, const TOT_LANES: usize>(
    input: TensorView,
    weight: TensorView,
    mut out: TensorViewMut,
) {
    let (input_shape, weight_shape, out_shape) = (input.shape(), weight.shape(), out.shape());
    assert_linear_shapes(input_shape, weight_shape, out_shape);
    let (n, k) = (input.rows(), weight.rows());

    // k_tiled = floor(k / K_TILE) * K_TILE
    let k_tiled = k / K_TILE * K_TILE;
    for i in 0..n {
        let input_row = input.row(i);
        let out_row = out.row_mut(i);
        for j in (0..k_tiled).step_by(K_TILE) {
            let weight_rows: [&[f32]; K_TILE] = std::array::from_fn(|r| weight.row(j + r));
            let sums = tile_1d::<K_TILE, TOT_LANES>(input_row, &weight_rows);
            out_row[j..j + K_TILE].copy_from_slice(&sums);
        }
        let tail = out_row[k_tiled..].iter_mut();
        for (j, slot) in tail.enumerate() {
            let weight_row = weight.row(k_tiled + j);
            *slot = InnerProductAutoVec::<TOT_LANES>::eval(input_row, weight_row);
        }
    }
}

/// Computes one `1 x K_TILE` inner-product tile sharing every input chunk load across `K_TILE` weight rows.
#[inline(always)]
fn tile_1d<const K_TILE: usize, const TOT_LANES: usize>(
    input_row: &[f32],
    weight_rows: &[&[f32]; K_TILE],
) -> [f32; K_TILE] {
    let m = input_row.len();
    for weight_row in weight_rows {
        let weight_len = weight_row.len();
        assert_eq!(weight_len, m);
    }

    let (input_chunks, input_tail) = input_row.as_chunks::<TOT_LANES>();
    let m_tiled = input_chunks.len() * TOT_LANES;

    let mut acc = [[0.0f32; TOT_LANES]; K_TILE];
    for (chunk_index, input_chunk) in input_chunks.iter().enumerate() {
        let base = chunk_index * TOT_LANES;
        for (row, acc_row) in acc.iter_mut().enumerate() {
            let weight_chunk = &weight_rows[row][base..base + TOT_LANES];
            for lane in 0..TOT_LANES {
                acc_row[lane] = input_chunk[lane].mul_add(weight_chunk[lane], acc_row[lane]);
            }
        }
    }

    let mut sums = [0.0f32; K_TILE];
    for (row, sum) in sums.iter_mut().enumerate() {
        let weight_tail = &weight_rows[row][m_tiled..];
        let mut tail_sum = 0.0f32;
        for (&x, &y) in input_tail.iter().zip(weight_tail) {
            tail_sum = x.mul_add(y, tail_sum);
        }
        let lane_sum = tree_sum_lanes(&acc[row]);
        *sum = lane_sum + tail_sum;
    }
    sums
}
