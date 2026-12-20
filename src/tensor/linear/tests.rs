use super::{
    Linear, LinearInnerAutoVecFma, LinearInnerAutoVecUnfused, LinearInnerTiled1dFma,
    LinearInnerTiled1dUnfused, LinearInnerTiled2d, LinearNaive, LinearOuterTiled2d,
    LinearPackedNeon,
};
use crate::tensor::test::{Rng, assert_close, reference_matmul_nt, weight_tensor};
use crate::tensor::{Shape, TensorView, TensorViewMut};

#[test]
fn every_linear_agrees_with_the_naive_reference() {
    assert_linear_agrees_with_naive::<LinearNaive>();
    assert_linear_agrees_with_naive::<LinearInnerAutoVecUnfused>();
    assert_linear_agrees_with_naive::<LinearInnerAutoVecFma>();
    assert_linear_agrees_with_naive::<LinearInnerTiled1dUnfused<4, 4>>();
    assert_linear_agrees_with_naive::<LinearInnerTiled1dFma<4, 4>>();
    assert_linear_agrees_with_naive::<LinearInnerTiled1dFma<2, 16>>();
    assert_linear_agrees_with_naive::<LinearInnerTiled1dFma<4, 8>>();
    assert_linear_agrees_with_naive::<LinearInnerTiled1dFma<8, 8>>();
    assert_linear_agrees_with_naive::<LinearInnerTiled1dFma<1, 1>>();
    assert_linear_agrees_with_naive::<LinearInnerTiled2d<1, 1>>();
    assert_linear_agrees_with_naive::<LinearInnerTiled2d<2, 4>>();
    assert_linear_agrees_with_naive::<LinearInnerTiled2d<4, 4>>();
    assert_linear_agrees_with_naive::<LinearOuterTiled2d<1, 1>>();
    assert_linear_agrees_with_naive::<LinearOuterTiled2d<4, 2>>();
    assert_linear_agrees_with_naive::<LinearOuterTiled2d<4, 4>>();
    assert_linear_agrees_with_naive::<LinearOuterTiled2d<6, 4>>();
    // TODO: temporary until LinearOuterTiled2d replaces LinearPackedNeon in step 4.
    assert_linear_agrees_with_naive::<LinearPackedNeon<2, 4>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<4, 2>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<4, 4>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<8, 2>>();
    assert_linear_agrees_with_naive::<LinearPackedNeon<1, 1>>();
}

/// Checks `L` with a bias on contiguous inputs and without a bias on NaN-bordered strided inputs, over shapes straddling tile boundaries.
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
        (5, 19, 18),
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
        let biased_linear = L::bind(raw_weight.clone(), given_bias);
        let scratch_len = biased_linear.scratch_len(m);
        let mut scratch = vec![f32::NAN; scratch_len];

        let mut out = vec![f32::NAN; m * n];
        let input_shape = Shape::new(m, k);
        let out_shape = Shape::new(m, n);
        let input_view = TensorView::contiguous(&input, input_shape);
        let out_view = TensorViewMut::contiguous(&mut out, out_shape);
        biased_linear.eval(input_view, out_view, &mut scratch);

        let unshifted_expected = reference_matmul_nt(&input, &weight, m, k, n);
        let mut expected = unshifted_expected.clone();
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

        let padded_width = k + 2;
        let mut nan_bordered = vec![f32::NAN; m * padded_width];
        for (dst_row, src_row) in nan_bordered
            .chunks_exact_mut(padded_width)
            .zip(input.chunks_exact(k))
        {
            dst_row[1..1 + k].copy_from_slice(src_row);
        }
        let padded_shape = Shape::new(m, padded_width);
        let padded_view = TensorView::contiguous(&nan_bordered, padded_shape);
        let strided_input = padded_view.column_block(1, k);
        let unbiased_linear = L::bind(raw_weight, None);
        let unbiased_scratch_len = unbiased_linear.scratch_len(m);
        let mut unbiased_scratch = vec![f32::NAN; unbiased_scratch_len];
        let mut strided_out = vec![f32::NAN; m * n];
        let strided_out_view = TensorViewMut::contiguous(&mut strided_out, out_shape);
        unbiased_linear.eval(strided_input, strided_out_view, &mut unbiased_scratch);
        assert_close(
            &strided_out,
            &unshifted_expected,
            reassociation_rounding_tolerance,
            format_args!(
                "{linear_name} must read only the strided column block at m={m} k={k} n={n}"
            ),
        );
    }
}
