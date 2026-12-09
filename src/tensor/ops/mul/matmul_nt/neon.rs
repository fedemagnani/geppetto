//! Provides the NEON-intrinsics register-tiled GEMV kernel.

use std::arch::aarch64::{float32x4_t, vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

use super::assert_matmul_nt_shapes;
use crate::tensor::ops::FLOATS_IN_VECTOR;
use crate::tensor::ops::dot::{DotProduct, DotProductAutoVec};
use crate::tensor::ops::mul_add::Fma;
use crate::tensor::{MatMulNt, MatMulNtKernel, TensorView, TensorViewMut, WeightTensor};

/// Computes matmul_nt NEON-tiled: `ROWS` weight rows x `VECS` fused accumulator vectors per tile, `(ROWS + 1) * VECS <= 32`.
#[derive(Debug, Default, Clone, Copy)]
pub struct MatMulNtNeonTiled<const ROWS: usize = 4, const VECS: usize = 4>;

impl<const ROWS: usize, const VECS: usize> MatMulNt for MatMulNtNeonTiled<ROWS, VECS> {
    fn matmul_nt(a: TensorView, b: TensorView, out: TensorViewMut) {
        matmul_nt_neon::<ROWS, VECS>(a, b, out);
    }
}

// TODO: temporary until step 2.
impl<const ROWS: usize, const VECS: usize> MatMulNtKernel for MatMulNtNeonTiled<ROWS, VECS> {
    type Weights = WeightTensor;

    fn pack(b: WeightTensor) -> WeightTensor {
        b
    }

    fn scratch_len(_m: usize, _k: usize, _n: usize) -> usize {
        0
    }

    fn matmul_nt(a: TensorView, b: &WeightTensor, out: TensorViewMut, _scratch: &mut [f32]) {
        let b_view = b.view();
        matmul_nt_neon::<ROWS, VECS>(a, b_view, out);
    }
}

/// Computes matmul_nt `ROWS` outputs per NEON tile, falling back to the autovec FMA dot for the `n % ROWS` tail.
#[hotpath::measure]
fn matmul_nt_neon<const ROWS: usize, const VECS: usize>(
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
            let sums = tile::<ROWS, VECS>(a_row, &b_rows);
            out_row[j..j + ROWS].copy_from_slice(&sums);
        }
        let tail = out_row[n_tiled..].iter_mut();
        for (j, slot) in tail.enumerate() {
            let b_row = b.row(n_tiled + j);
            *slot = DotProductAutoVec::<Fma>::dot(a_row, b_row);
        }
    }
}

/// Computes one NEON tile: `VECS` `a` vectors loaded once, folded into all `ROWS` accumulator blocks, scalar over the tail.
#[inline(always)]
fn tile<const ROWS: usize, const VECS: usize>(
    a_row: &[f32],
    b_rows: &[&[f32]; ROWS],
) -> [f32; ROWS] {
    const {
        let is_non_empty_tile = ROWS > 0 && VECS > 0;
        assert!(is_non_empty_tile);
    }
    let k = a_row.len();
    for b_row in b_rows {
        assert_eq!(b_row.len(), k);
    }
    let lanes = FLOATS_IN_VECTOR * VECS;
    // k_tiled = floor(k / lanes) * lanes
    let k_tiled = k / lanes * lanes;

    // SAFETY: loads stay below `base + lanes <= k_tiled <= k`, and every `b` row was asserted to have length `k`.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); VECS]; ROWS];
        let a_ptr = a_row.as_ptr();
        let mut base = 0;
        while base < k_tiled {
            let mut a_vecs = [vdupq_n_f32(0.0); VECS];
            for (v, a_vec) in a_vecs.iter_mut().enumerate() {
                *a_vec = vld1q_f32(a_ptr.add(base + FLOATS_IN_VECTOR * v));
            }
            for (row, acc_row) in acc.iter_mut().enumerate() {
                let b_ptr = b_rows[row].as_ptr();
                for (v, acc_vec) in acc_row.iter_mut().enumerate() {
                    let b_vec = vld1q_f32(b_ptr.add(base + FLOATS_IN_VECTOR * v));
                    *acc_vec = vfmaq_f32(*acc_vec, a_vecs[v], b_vec);
                }
            }
            base += lanes;
        }

        let a_tail = &a_row[k_tiled..];
        let mut sums = [0.0f32; ROWS];
        for (row, sum) in sums.iter_mut().enumerate() {
            let mut tail_sum = sum_lanes(acc[row]);
            let b_tail = &b_rows[row][k_tiled..];
            for (x, y) in a_tail.iter().zip(b_tail) {
                tail_sum = x.mul_add(*y, tail_sum);
            }
            *sum = tail_sum;
        }
        sums
    }
}

/// Sums every lane of `VECS` accumulator vectors into one f32.
#[inline(always)]
pub(super) fn sum_lanes<const VECS: usize>(vectors: [float32x4_t; VECS]) -> f32 {
    // SAFETY: NEON is baseline on aarch64 and these intrinsics touch no memory.
    unsafe {
        let mut vec_sum = vectors[0];
        for vector in &vectors[1..] {
            vec_sum = vaddq_f32(vec_sum, *vector);
        }
        vaddvq_f32(vec_sum)
    }
}
