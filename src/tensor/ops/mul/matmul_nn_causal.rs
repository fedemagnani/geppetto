use crate::tensor::{Shape, TensorView, TensorViewMut};

/// Multiplies `a @ b` causally in `ikj` order: row `i` sums only over `t < min(n_past + i + 1, k)`, never reading past it.
#[hotpath::measure]
pub fn matmul_nn_causal(a: TensorView, b: TensorView, mut out: TensorViewMut, n_past: usize) {
    let (m, k, n) = (a.rows(), a.cols(), b.cols());
    assert_eq!(
        k,
        b.rows(),
        "matmul_nn: contracted dim mismatch, {} vs {}",
        a.shape(),
        b.shape(),
    );
    let want_out = Shape::new(m, n);
    assert_eq!(
        out.shape(),
        want_out,
        "matmul_nn: out must be [{m}, {n}], got {}",
        out.shape(),
    );

    for i in 0..m {
        let bound = (n_past + i + 1).min(k);
        let a_row = a.row(i);
        let out_row = out.row_mut(i);
        out_row.fill(0.0);
        for (t, &coeff) in a_row[..bound].iter().enumerate() {
            let b_row = b.row(t);
            for (slot, &b_value) in out_row.iter_mut().zip(b_row) {
                *slot += coeff * b_value;
            }
        }
    }
}
