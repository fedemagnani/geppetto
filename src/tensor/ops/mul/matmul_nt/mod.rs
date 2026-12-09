//! Defines the [`MatMulNt`] seam for the `a @ b^T` matmul over raw views and its kernel families.

mod dot;
mod neon;
mod packed;
mod tiled;

#[cfg(test)]
mod tests;

pub use dot::{
    MatMulNtAutoVecFma, MatMulNtAutoVecUnfused, MatMulNtDot, MatMulNtNaive, matmul_nt_naive,
};
pub use neon::MatMulNtNeonTiled;
pub use packed::{MatMulNtPackedNeon, PackedPanels, matmul_nt_packed};
pub use tiled::{MatMulNtTiled, MatMulNtTiledFma, MatMulNtTiledUnfused};

use crate::tensor::{Shape, TensorView, TensorViewMut, WeightTensor};

/// Computes the matmul_nt `out[i, j] = dot(a row i, b row j)` over a raw `[m, k]` activation and a raw `[n, k]` weight view.
pub trait MatMulNt {
    fn matmul_nt(a: TensorView, b: TensorView, out: TensorViewMut);
}

// TODO: temporary until step 2.
/// Computes `out[i, j] = dot(a row i, b row j)` over a kernel-packed `[n, k]` weight: owns the pack format, hides blocking and SIMD, exposes pack, scratch sizing and matmul.
pub trait MatMulNtKernel {
    /// Holds the kernel's at-rest packed weights, produced once per weight by [`pack`](MatMulNtKernel::pack).
    type Weights;

    /// Packs a raw `[n, k]` weight into the kernel's format, once at model load.
    fn pack(b: WeightTensor) -> Self::Weights;

    /// Returns the scratch len in floats one `[m, k] @ [n, k]^T` call needs, 0 if none.
    fn scratch_len(m: usize, k: usize, n: usize) -> usize;

    /// Computes the matmul_nt `out = a @ b^T` with at least [`scratch_len`](MatMulNtKernel::scratch_len) floats of write-before-read scratch, allocating nothing.
    fn matmul_nt(a: TensorView, b: &Self::Weights, out: TensorViewMut, scratch: &mut [f32]);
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
