//! The `a @ b^T` weight matmul: the [`MatmulNtKernel`] seam here, the
//! dot-product kernel family -- [`matmul_nt`] driver, [`NaiveMatMulNt`]
//! baseline, chunked research kernels -- in `dot`, and the register-tiled
//! GEMV family in `tiled`.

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

/// f32 lanes in one 128-bit NEON vector.
const FLOATS_IN_VECTOR: usize = 4;

/// A matmul_nt implementation in the weight convention of [`matmul_nt`]: `a` is
/// `[m, k]` activations, `b` is a `[n, k]` weight (`n` output features, each
/// a row of `k` input weights), and `out[i, j] = dot(a row i, b row j)`
/// fully overwrites `out` as `[m, n]`.
///
/// One stable interface the model calls, everything a kernel wants to
/// research hidden behind it -- the shape CPU BLAS-likes converge on (ggml's
/// repacked "extra buffer types", oneDNN's reorder + scratchpad queries,
/// BLIS's swappable microkernel under a fixed loop nest): a pack hook run
/// once at load, a scratch-size query answered before the arena is carved,
/// and a compute call that allocates nothing. Microkernel choice, blocking,
/// threading and GEMV/GEMM dispatch are all internals of an implementation
/// -- the trait never changes for them.
///
/// A kernel is constructed with everything it needs to know (tile sizes,
/// thread count, ...); the trait deliberately carries no such knobs. A
/// threaded kernel owns its pool internally and answers [`scratch_len`] for
/// all of its threads at once, which is why the sizing methods take `&self`.
///
/// [`scratch_len`]: MatmulNtKernel::scratch_len
pub trait MatmulNtKernel {
    /// The kernel's own at-rest format for a weight matrix: packed panels
    /// for a blocked GEMM, interleaved columns for a SIMD GEMV, quantized
    /// blocks later. Produced once per weight by [`pack`] at model load, so
    /// no per-call reformatting is ever paid. Implementations that own
    /// storage should back it with an [`Arena`](crate::arena::Arena) to
    /// inherit the one-allocation, 64-byte-aligned regime.
    ///
    /// [`pack`]: MatmulNtKernel::pack
    type Weights;

    /// Converts a raw `[n, k]` weight into this kernel's format. Runs once
    /// per weight tensor at model load, never on the hot path. The identity
    /// pack (keep the [`WeightTensor`]) is a refcount move, zero bytes.
    fn pack(&self, b: WeightTensor) -> Self::Weights;

    /// Floats of scratch one `[m, k] @ [n, k]^T` call needs. Answered before
    /// generation starts: the model takes the worst case over its call
    /// shapes and carves one arena region that big, which [`matmul_nt`] then
    /// receives. Kernels needing no scratch return 0.
    ///
    /// [`matmul_nt`]: MatmulNtKernel::matmul_nt
    fn scratch_len(&self, m: usize, k: usize, n: usize) -> usize;

    /// Computes `out = a @ b^T` with `b` already in the kernel's format.
    /// `scratch` is at least [`scratch_len`] floats, unspecified on entry
    /// (NaN-poisoned in debug builds) and garbage after return: write before
    /// reading, never allocate.
    ///
    /// [`scratch_len`]: MatmulNtKernel::scratch_len
    fn matmul_nt(&self, a: TensorView, b: &Self::Weights, out: TensorViewMut, scratch: &mut [f32]);
}

/// Asserts the [`MatmulNtKernel`] shape contract: `a` is `[m, k]`, `b` is `[n, k]`, `out` is `[m, n]`.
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
