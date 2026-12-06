//! Defines the [`MatMulNtKernel`] seam for the `a @ b^T` weight matmul and its kernel families.

mod dot;
mod neon;
mod packed;
mod tiled;

#[cfg(test)]
mod tests;

pub use dot::{
    DotAutoVecFma, DotAutoVecUnfused, DotProduct, DotProductAutoVec, DotProductNaive,
    MatMulNtAutoVecFma, MatMulNtAutoVecUnfused, MatMulNtDot, MatMulNtNaive, matmul_nt,
};
pub use neon::MatMulNtNeonTiled;
pub use packed::{MatMulNtPackedNeon, PackedPanels};
pub use tiled::{MatMulNtTiled, MatMulNtTiledFma, MatMulNtTiledUnfused};

use crate::tensor::{Shape, TensorView, TensorViewMut, WeightTensor};

/// Counts the f32 lanes in one 128-bit NEON vector.
const FLOATS_IN_VECTOR: usize = 4;

/// Computes `out[i, j] = dot(a row i, b row j)` over a kernel-packed `[n, k]` weight: owns the pack format, hides blocking and SIMD, exposes pack, scratch sizing and matmul.
pub trait MatMulNtKernel {
    /// Holds the kernel's at-rest packed weights, produced once per weight by [`pack`](MatMulNtKernel::pack).
    type Weights;

    /// Packs a raw `[n, k]` weight into the kernel's format, once at model load.
    fn pack(&self, b: WeightTensor) -> Self::Weights;

    /// Returns the scratch len in floats one `[m, k] @ [n, k]^T` call needs, 0 if none.
    fn scratch_len(&self, m: usize, k: usize, n: usize) -> usize;

    /// Computes the matmul_nt `out = a @ b^T` with at least [`scratch_len`](MatMulNtKernel::scratch_len) floats of write-before-read scratch, allocating nothing.
    fn matmul_nt(&self, a: TensorView, b: &Self::Weights, out: TensorViewMut, scratch: &mut [f32]);
}

/// Asserts the [`MatMulNtKernel`] shape contract: `a` is `[m, k]`, `b` is `[n, k]`, `out` is `[m, n]`.
fn assert_matmul_nt_shapes(a: Shape, b: Shape, out: Shape) {
    let (m, k, n) = (a.rows(), a.cols(), b.rows());
    assert_eq!(
        k,
        b.cols(),
        "matmul_nt: contracted dim mismatch, {a} vs {b}"
    );
    let want_out = Shape::new(m, n);
    assert_eq!(
        out, want_out,
        "matmul_nt: out must be {want_out}, got {out}"
    );
}
