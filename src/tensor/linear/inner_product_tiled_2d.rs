//! Evaluates a linear layer via 2D-tiled inner products: `N_TILE` input rows x `K_TILE` weight rows in registers at once.

use super::{Linear, add_bias, assert_bias_is_one_row_of, assert_linear_shapes};
use crate::tensor::FLOATS_IN_VECTOR;
use crate::tensor::inner_product::{
    DEFAULT_LANES, InnerProduct, InnerProductAutoVec, tree_sum_lanes,
};
use crate::tensor::{TensorView, TensorViewMut, WeightTensor};

/// Evaluates a linear layer via 2D-tiled inner products (`N_TILE x K_TILE`): owns the raw weight-and-bias tensors, hides 2D register tiling, exposes a zero-scratch linear.
pub struct LinearInnerProductTiled2d<const N_TILE: usize = 4, const K_TILE: usize = 4> {
    weight: WeightTensor,
    bias: Option<WeightTensor>,
}

impl<const N_TILE: usize, const K_TILE: usize> Linear
    for LinearInnerProductTiled2d<N_TILE, K_TILE>
{
    fn bind(
        weight: WeightTensor,
        bias: Option<WeightTensor>,
    ) -> LinearInnerProductTiled2d<N_TILE, K_TILE> {
        const {
            let is_non_empty_tile = N_TILE > 0 && K_TILE > 0;
            assert!(is_non_empty_tile);
        }
        let k = weight.rows();
        let given_bias = bias.as_ref();
        assert_bias_is_one_row_of(given_bias, k);
        LinearInnerProductTiled2d { weight, bias }
    }

    fn scratch_len(&self, _max_rows: usize) -> usize {
        0
    }

    #[hotpath::measure]
    fn eval(&self, input: TensorView, mut out: TensorViewMut, _scratch: &mut [f32]) {
        let weight = self.weight.view();
        let product_out = out.reborrow();
        matmul_inner_product_tiled_2d::<N_TILE, K_TILE>(input, weight, product_out);
        let given_bias = self.bias.as_ref();
        add_bias(out, given_bias);
    }
}

/// Computes `out = input @ weight^T` in `N_TILE x K_TILE` tiles, each loaded register reused across a whole tile row or column.
pub fn matmul_inner_product_tiled_2d<const N_TILE: usize, const K_TILE: usize>(
    input: TensorView,
    weight: TensorView,
    mut out: TensorViewMut,
) {
    let (input_shape, weight_shape, out_shape) = (input.shape(), weight.shape(), out.shape());
    assert_linear_shapes(input_shape, weight_shape, out_shape);
    let (n, k) = (input.rows(), weight.rows());

    // n_tiled = floor(n / N_TILE) * N_TILE; k_tiled = floor(k / K_TILE) * K_TILE
    let n_tiled = n / N_TILE * N_TILE;
    let k_tiled = k / K_TILE * K_TILE;

    for j in (0..k_tiled).step_by(K_TILE) {
        let weight_rows: [&[f32]; K_TILE] = std::array::from_fn(|c| weight.row(j + c));
        for i in (0..n_tiled).step_by(N_TILE) {
            let input_rows: [&[f32]; N_TILE] = std::array::from_fn(|r| input.row(i + r));
            let sums = inner_tile_2d::<N_TILE, K_TILE>(&input_rows, &weight_rows);
            for (r, row_sums) in sums.iter().enumerate() {
                let out_row = out.row_mut(i + r);
                out_row[j..j + K_TILE].copy_from_slice(row_sums);
            }
        }
        for i in n_tiled..n {
            let input_row = [input.row(i)];
            let sums = inner_tile_2d::<1, K_TILE>(&input_row, &weight_rows);
            let out_row = out.row_mut(i);
            out_row[j..j + K_TILE].copy_from_slice(&sums[0]);
        }
    }

    let has_col_tail = k_tiled < k;
    if has_col_tail {
        for i in 0..n {
            let input_row = input.row(i);
            let out_row = out.row_mut(i);
            let tail = out_row[k_tiled..].iter_mut();
            for (offset, slot) in tail.enumerate() {
                let weight_row = weight.row(k_tiled + offset);
                *slot = InnerProductAutoVec::<DEFAULT_LANES>::eval(input_row, weight_row);
            }
        }
    }
}

/// Computes an `N x K` block of inner products with one 4-lane vector accumulator per cell.
#[inline(always)]
fn inner_tile_2d<const N: usize, const K: usize>(
    input_rows: &[&[f32]; N],
    weight_rows: &[&[f32]; K],
) -> [[f32; K]; N] {
    let m = input_rows[0].len();
    for input_row in input_rows {
        let input_len = input_row.len();
        assert_eq!(input_len, m);
    }
    for weight_row in weight_rows {
        let weight_len = weight_row.len();
        assert_eq!(weight_len, m);
    }

    let n_chunks = m / FLOATS_IN_VECTOR;
    let tail_start = n_chunks * FLOATS_IN_VECTOR;
    let input_chunks: [&[[f32; FLOATS_IN_VECTOR]]; N] = std::array::from_fn(|r| {
        let (chunks, _input_tail) = input_rows[r].as_chunks::<FLOATS_IN_VECTOR>();
        &chunks[..n_chunks]
    });
    let weight_chunks: [&[[f32; FLOATS_IN_VECTOR]]; K] = std::array::from_fn(|c| {
        let (chunks, _weight_tail) = weight_rows[c].as_chunks::<FLOATS_IN_VECTOR>();
        &chunks[..n_chunks]
    });

    let mut acc = [[[0.0f32; FLOATS_IN_VECTOR]; K]; N];
    for chunk_index in 0..n_chunks {
        let a_vecs: [[f32; FLOATS_IN_VECTOR]; N] =
            std::array::from_fn(|r| input_chunks[r][chunk_index]);
        let w_vecs: [[f32; FLOATS_IN_VECTOR]; K] =
            std::array::from_fn(|c| weight_chunks[c][chunk_index]);
        for r in 0..N {
            for c in 0..K {
                for lane in 0..FLOATS_IN_VECTOR {
                    acc[r][c][lane] = a_vecs[r][lane].mul_add(w_vecs[c][lane], acc[r][c][lane]);
                }
            }
        }
    }

    let mut sums = [[0.0f32; K]; N];
    for r in 0..N {
        let input_tail = &input_rows[r][tail_start..];
        for c in 0..K {
            let weight_tail = &weight_rows[c][tail_start..];
            let mut tail_sum = 0.0f32;
            for (&x, &y) in input_tail.iter().zip(weight_tail) {
                tail_sum = x.mul_add(y, tail_sum);
            }
            let lane_sum = tree_sum_lanes(&acc[r][c]);
            sums[r][c] = lane_sum + tail_sum;
        }
    }
    sums
}
