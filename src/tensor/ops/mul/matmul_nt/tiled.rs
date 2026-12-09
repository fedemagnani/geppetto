//! Provides the register-tiled GEMV kernel: one loaded `a` chunk reused across `ROWS` weight rows.

use std::marker::PhantomData;

use super::assert_matmul_nt_shapes;
use crate::tensor::ops::dot::{DotProduct, DotProductAutoVec};
use crate::tensor::ops::mul_add::{Fma, MulAdd, Unfused};
use crate::tensor::{MatMulNt, MatMulNtKernel, TensorView, TensorViewMut, WeightTensor};

/// Computes matmul_nt register-tiled: `ROWS` weight rows per loaded `a` chunk, `TOT_LANES` accumulators per row, raw weights, zero scratch.
#[derive(Debug, Default, Clone, Copy)]
pub struct MatMulNtTiled<A, const ROWS: usize = 2, const TOT_LANES: usize = 16> {
    _strategy: PhantomData<A>,
}

/// Aliases the tiled kernel with unfused lanes.
pub type MatMulNtTiledUnfused<const ROWS: usize = 2, const TOT_LANES: usize = 16> =
    MatMulNtTiled<Unfused, ROWS, TOT_LANES>;

/// Aliases the tiled kernel with fused lanes.
pub type MatMulNtTiledFma<const ROWS: usize = 2, const TOT_LANES: usize = 16> =
    MatMulNtTiled<Fma, ROWS, TOT_LANES>;

impl<A: MulAdd, const ROWS: usize, const TOT_LANES: usize> MatMulNt
    for MatMulNtTiled<A, ROWS, TOT_LANES>
{
    fn matmul_nt(a: TensorView, b: TensorView, out: TensorViewMut) {
        matmul_nt_tiled::<A, ROWS, TOT_LANES>(a, b, out);
    }
}

// TODO: temporary until step 2.
impl<A: MulAdd, const ROWS: usize, const TOT_LANES: usize> MatMulNtKernel
    for MatMulNtTiled<A, ROWS, TOT_LANES>
{
    type Weights = WeightTensor;

    fn pack(b: WeightTensor) -> WeightTensor {
        b
    }

    fn scratch_len(_m: usize, _k: usize, _n: usize) -> usize {
        0
    }

    fn matmul_nt(a: TensorView, b: &WeightTensor, out: TensorViewMut, _scratch: &mut [f32]) {
        let b_view = b.view();
        matmul_nt_tiled::<A, ROWS, TOT_LANES>(a, b_view, out);
    }
}

/// Computes matmul_nt `ROWS` outputs per tile, falling back to the autovec dot for the `n % ROWS` tail.
#[hotpath::measure]
fn matmul_nt_tiled<A: MulAdd, const ROWS: usize, const TOT_LANES: usize>(
    a: TensorView,
    b: TensorView,
    mut out: TensorViewMut,
) {
    let (a_shape, b_shape, out_shape) = (a.shape(), b.shape(), out.shape());
    assert_matmul_nt_shapes(a_shape, b_shape, out_shape);
    let (m, n) = (a.rows(), b.rows());

    // n_tiled = floor(n / ROWS) * ROWS
    let n_tiled = n / ROWS * ROWS;
    for i in 0..m {
        let a_row = a.row(i);
        let out_row = out.row_mut(i);
        for j in (0..n_tiled).step_by(ROWS) {
            let b_rows: [&[f32]; ROWS] = std::array::from_fn(|r| b.row(j + r));
            let sums = tile::<A, ROWS, TOT_LANES>(a_row, &b_rows);
            out_row[j..j + ROWS].copy_from_slice(&sums);
        }
        let tail = out_row[n_tiled..].iter_mut();
        for (j, slot) in tail.enumerate() {
            let b_row = b.row(n_tiled + j);
            *slot = DotProductAutoVec::<A>::dot(a_row, b_row);
        }
    }
}

/// Computes one tile: `ROWS` dots sharing every `a` chunk load, scalar over the `k % TOT_LANES` tail.
#[inline(always)]
fn tile<A: MulAdd, const ROWS: usize, const TOT_LANES: usize>(
    a_row: &[f32],
    b_rows: &[&[f32]; ROWS],
) -> [f32; ROWS] {
    let k = a_row.len();
    for b_row in b_rows {
        assert_eq!(b_row.len(), k);
    }
    // k_tiled = floor(k / TOT_LANES) * TOT_LANES
    let k_tiled = k / TOT_LANES * TOT_LANES;

    let mut acc = [[0.0f32; TOT_LANES]; ROWS];
    let (a_chunks, a_tail) = a_row.as_chunks::<TOT_LANES>();
    for (chunk_index, a_chunk) in a_chunks.iter().enumerate() {
        let base = chunk_index * TOT_LANES;
        for (row, acc_row) in acc.iter_mut().enumerate() {
            let b_chunk = &b_rows[row][base..base + TOT_LANES];
            for lane in 0..TOT_LANES {
                acc_row[lane] = A::mul_add(a_chunk[lane], b_chunk[lane], acc_row[lane]);
            }
        }
    }

    let mut sums = [0.0f32; ROWS];
    for (row, sum) in sums.iter_mut().enumerate() {
        let b_tail = &b_rows[row][k_tiled..];
        let mut tail_sum = 0.0f32;
        for (x, y) in a_tail.iter().zip(b_tail) {
            tail_sum = A::mul_add(*x, *y, tail_sum);
        }
        for lane in acc[row] {
            tail_sum += lane;
        }
        *sum = tail_sum;
    }
    sums
}
