use crate::tensor::{MatMulNtKernel, TensorView, TensorViewMut};

/// Applies a linear layer `out = input @ weight^T + bias` through kernel `K`, broadcasting the single-row `bias`.
#[hotpath::measure]
pub fn linear<K: MatMulNtKernel>(
    input: TensorView,
    weight: &K::Weights,
    bias: TensorView,
    mut out: TensorViewMut,
    scratch: &mut [f32],
) {
    assert_eq!(bias.rows(), 1, "linear: bias must be one row");
    assert_eq!(bias.cols(), out.cols(), "linear: bias width mismatch");
    K::matmul_nt(input, weight, out.reborrow(), scratch);
    let bias_row = bias.row(0);
    for r in 0..out.rows() {
        for (slot, &shift) in out.row_mut(r).iter_mut().zip(bias_row) {
            *slot += shift;
        }
    }
}
