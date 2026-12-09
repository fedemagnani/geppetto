use super::{Linear, LinearMatMulNt, LinearPackedNeon};
use crate::tensor::ops::mul::matmul_nt::{
    MatMulNtAutoVecFma, MatMulNtAutoVecUnfused, MatMulNtNaive, MatMulNtNeonTiled, MatMulNtTiledFma,
    MatMulNtTiledUnfused,
};
use crate::tensor::test::{Rng, assert_close, reference_matmul_nt, weight_tensor};
use crate::tensor::{Shape, TensorView, TensorViewMut};

#[test]
fn every_linear_agrees_with_the_naive_reference() {
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtNaive>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtAutoVecUnfused>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtAutoVecFma>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtTiledUnfused<4, 4>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtTiledFma<4, 4>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtTiledFma<2, 16>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtTiledFma<4, 8>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtTiledFma<8, 8>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtNeonTiled<2, 4>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtNeonTiled<4, 2>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtNeonTiled<4, 4>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtNeonTiled<8, 2>>>();
    assert_linear_agrees_with_naive::<LinearMatMulNt<MatMulNtNeonTiled<1, 1>>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<2, 4>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<4, 2>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<4, 4>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<8, 2>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<1, 1>>();
}

/// Runs linear `L` with a bias over shapes straddling the TOT_LANES=16 boundary and a decode GEMV shape, with NaN-poisoned scratch.
fn assert_linear_agrees_with_naive<L: Linear>() {
    let linear_name = std::any::type_name::<L>();
    let mut rng = Rng::new(0x5EED);
    let tail_exact_and_mixed_k_shapes = [
        (1, 1, 1),
        (2, 7, 3),
        (3, 15, 4),
        (3, 16, 2),
        (1, 17, 5),
        (4, 33, 3),
        (1, 1280, 8),
    ];
    let reassociation_rounding_tolerance = 1e-3;
    for (m, k, n) in tail_exact_and_mixed_k_shapes {
        let input = rng.uniform_vec(m * k, 3.0);
        let weight = rng.uniform_vec(n * k, 3.0);
        let bias = rng.uniform_vec(n, 3.0);
        let raw_weight = weight_tensor(&weight, n, k);
        let raw_bias = weight_tensor(&bias, 1, n);
        let given_bias = Some(raw_bias);
        let linear = L::bind(raw_weight, given_bias);
        let scratch_len = linear.scratch_len(m);
        let mut scratch = vec![f32::NAN; scratch_len];

        let mut out = vec![f32::NAN; m * n];
        let input_shape = Shape::new(m, k);
        let out_shape = Shape::new(m, n);
        let input_view = TensorView::contiguous(&input, input_shape);
        let out_view = TensorViewMut::contiguous(&mut out, out_shape);
        linear.eval(input_view, out_view, &mut scratch);

        let mut expected = reference_matmul_nt(&input, &weight, m, k, n);
        for expected_row in expected.chunks_exact_mut(n) {
            for (slot, &shift) in expected_row.iter_mut().zip(&bias) {
                *slot += shift;
            }
        }
        assert_close(
            &out,
            &expected,
            reassociation_rounding_tolerance,
            format_args!(
                "{linear_name} must equal the naive product plus the bias on every row at m={m} k={k} n={n}"
            ),
        );
    }
}
