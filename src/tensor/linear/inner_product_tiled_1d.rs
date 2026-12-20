//! Evaluates a linear layer via 1D-tiled inner products: one loaded input chunk reused across `N_TILE` weight rows.

use std::marker::PhantomData;

use super::{Linear, add_bias, assert_bias_is_one_row_of, assert_linear_shapes};
use crate::tensor::inner_product::{Fma, InnerProduct, InnerProductAutoVec, MulAdd, Unfused};
use crate::tensor::{TensorView, TensorViewMut, WeightTensor};

/// Evaluates a linear layer via 1D-tiled inner products (`1 x N_TILE`): owns the raw weight-and-bias tensors, hides row-group register tiling, exposes a zero-scratch linear.
pub struct LinearInnerProductTiled1d<A = Fma, const N_TILE: usize = 2, const TOT_LANES: usize = 16>
{
    weight: WeightTensor,
    bias: Option<WeightTensor>,
    _arithmetic: PhantomData<A>,
}

/// Aliases [`LinearInnerProductTiled1d`] with unfused lane arithmetic.
pub type LinearInnerProductTiled1dUnfused<const N_TILE: usize = 2, const TOT_LANES: usize = 16> =
    LinearInnerProductTiled1d<Unfused, N_TILE, TOT_LANES>;

/// Aliases [`LinearInnerProductTiled1d`] with fused FMA lane arithmetic.
pub type LinearInnerProductTiled1dFma<const N_TILE: usize = 2, const TOT_LANES: usize = 16> =
    LinearInnerProductTiled1d<Fma, N_TILE, TOT_LANES>;

impl<A: MulAdd, const N_TILE: usize, const TOT_LANES: usize> Linear
    for LinearInnerProductTiled1d<A, N_TILE, TOT_LANES>
{
    fn bind(
        weight: WeightTensor,
        bias: Option<WeightTensor>,
    ) -> LinearInnerProductTiled1d<A, N_TILE, TOT_LANES> {
        const {
            let is_non_empty_tile = N_TILE > 0 && TOT_LANES > 0;
            assert!(is_non_empty_tile);
        }
        let n = weight.rows();
        let given_bias = bias.as_ref();
        assert_bias_is_one_row_of(given_bias, n);
        LinearInnerProductTiled1d {
            weight,
            bias,
            _arithmetic: PhantomData,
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
        let (m, n) = (input.rows(), weight.rows());

        // n_tiled = floor(n / N_TILE) * N_TILE
        let n_tiled = n / N_TILE * N_TILE;
        for i in 0..m {
            let input_row = input.row(i);
            let out_row = out.row_mut(i);
            for j in (0..n_tiled).step_by(N_TILE) {
                let weight_rows: [&[f32]; N_TILE] = std::array::from_fn(|r| weight.row(j + r));
                let sums = tile_1d::<A, N_TILE, TOT_LANES>(input_row, &weight_rows);
                out_row[j..j + N_TILE].copy_from_slice(&sums);
            }
            let tail = out_row[n_tiled..].iter_mut();
            for (j, slot) in tail.enumerate() {
                let weight_row = weight.row(n_tiled + j);
                *slot = InnerProductAutoVec::<A, TOT_LANES>::eval(input_row, weight_row);
            }
        }
        let given_bias = self.bias.as_ref();
        add_bias(out, given_bias);
    }
}

/// Computes one `1 x N_TILE` inner-product tile sharing every input chunk load across `N_TILE` weight rows.
#[inline(always)]
fn tile_1d<A: MulAdd, const N_TILE: usize, const TOT_LANES: usize>(
    input_row: &[f32],
    weight_rows: &[&[f32]; N_TILE],
) -> [f32; N_TILE] {
    let k = input_row.len();
    for weight_row in weight_rows {
        let weight_len = weight_row.len();
        assert_eq!(weight_len, k);
    }

    let (input_chunks, input_tail) = input_row.as_chunks::<TOT_LANES>();
    let k_tiled = input_chunks.len() * TOT_LANES;

    let mut acc = [[0.0f32; TOT_LANES]; N_TILE];
    for (chunk_index, input_chunk) in input_chunks.iter().enumerate() {
        let base = chunk_index * TOT_LANES;
        for (row, acc_row) in acc.iter_mut().enumerate() {
            let weight_chunk = &weight_rows[row][base..base + TOT_LANES];
            for lane in 0..TOT_LANES {
                acc_row[lane] = A::mul_add(input_chunk[lane], weight_chunk[lane], acc_row[lane]);
            }
        }
    }

    let mut sums = [0.0f32; N_TILE];
    for (row, sum) in sums.iter_mut().enumerate() {
        let weight_tail = &weight_rows[row][k_tiled..];
        let mut tail_sum = 0.0f32;
        for (&x, &y) in input_tail.iter().zip(weight_tail) {
            tail_sum = A::mul_add(x, y, tail_sum);
        }
        for lane in acc[row] {
            tail_sum += lane;
        }
        *sum = tail_sum;
    }
    sums
}
