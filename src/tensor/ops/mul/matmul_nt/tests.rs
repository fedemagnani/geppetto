use super::{
    MatMulNtAutoVecFma, MatMulNtAutoVecUnfused, MatMulNtNaive, MatMulNtNeonTiled,
    MatMulNtPackedNeon, MatMulNtTiledFma, MatMulNtTiledUnfused,
};
use crate::tensor::test::{Rng, assert_close, matmul_vec, naive_matmul, weight_tensor};
use crate::tensor::{MatMulNtKernel, Shape, TensorView, TensorViewMut, matmul_nt};

#[test]
fn every_kernel_agrees_with_the_naive_reference() {
    let autovec_unfused: MatMulNtAutoVecUnfused = MatMulNtAutoVecUnfused::default();
    let autovec_fma: MatMulNtAutoVecFma = MatMulNtAutoVecFma::default();
    assert_kernel_agrees_with_naive(&MatMulNtNaive::default());
    assert_kernel_agrees_with_naive(&autovec_unfused);
    assert_kernel_agrees_with_naive(&autovec_fma);
    assert_kernel_agrees_with_naive(&MatMulNtTiledUnfused::<4, 4>::default());
    assert_kernel_agrees_with_naive(&MatMulNtTiledFma::<4, 4>::default());
    assert_kernel_agrees_with_naive(&MatMulNtTiledFma::<2, 16>::default());
    assert_kernel_agrees_with_naive(&MatMulNtTiledFma::<4, 8>::default());
    assert_kernel_agrees_with_naive(&MatMulNtTiledFma::<8, 8>::default());
    assert_kernel_agrees_with_naive(&MatMulNtNeonTiled::<2, 4>);
    assert_kernel_agrees_with_naive(&MatMulNtNeonTiled::<4, 2>);
    assert_kernel_agrees_with_naive(&MatMulNtNeonTiled::<4, 4>);
    assert_kernel_agrees_with_naive(&MatMulNtNeonTiled::<8, 2>);
    assert_kernel_agrees_with_naive(&MatMulNtNeonTiled::<1, 1>);
    assert_kernel_agrees_with_naive(&MatMulNtPackedNeon::<2, 4>);
    assert_kernel_agrees_with_naive(&MatMulNtPackedNeon::<4, 2>);
    assert_kernel_agrees_with_naive(&MatMulNtPackedNeon::<4, 4>);
    assert_kernel_agrees_with_naive(&MatMulNtPackedNeon::<8, 2>);
    assert_kernel_agrees_with_naive(&MatMulNtPackedNeon::<1, 1>);
}

#[test]
fn strided_operand_matches_a_copied_column_block() {
    let mut rng = Rng::new(0xFACE);
    let fused = rng.uniform_vec(2 * 6, 2.0);
    let weight = rng.uniform_vec(3 * 2, 2.0);

    let copied_block: Vec<f32> = fused.chunks(6).flat_map(|row| row[2..4].to_vec()).collect();
    let expected = matmul_vec(&copied_block, &weight, 2, 2, 3);

    let block_shape = Shape::new(2, 2);
    let weight_shape = Shape::new(3, 2);
    let out_shape = Shape::new(2, 3);
    let strided_block = TensorView::strided(&fused[2..10], block_shape, 6);
    let weight_view = TensorView::contiguous(&weight, weight_shape);
    let mut out = vec![0.0f32; 2 * 3];
    let out_view = TensorViewMut::contiguous(&mut out, out_shape);
    matmul_nt(strided_block, weight_view, out_view);
    assert_close(
        &out,
        &expected,
        1e-6,
        "a strided operand must read exactly its column block",
    );
}

#[test]
fn hand_computed_pins_the_convention() {
    let input_2_tokens_x_3_features = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let weight_2_outputs_x_3_features = [1.0, 0.0, -1.0, 1.0, 1.0, 1.0];
    let out = matmul_vec(
        &input_2_tokens_x_3_features,
        &weight_2_outputs_x_3_features,
        2,
        3,
        2,
    );
    assert_eq!(
        out,
        &[-2.0, 6.0, -2.0, 15.0],
        "out[t, o] must be dot(input[t], weight[o])"
    );
}

#[test]
#[should_panic(expected = "contracted dim mismatch")]
fn mismatched_inner_dim_panics() {
    let input = [1.0, 2.0, 3.0];
    let weight = [1.0, 2.0];
    let mut out = vec![0.0f32; 1];
    let input_shape = Shape::new(1, 3);
    let weight_shape = Shape::new(1, 2);
    let out_shape = Shape::new(1, 1);
    let input_view = TensorView::contiguous(&input, input_shape);
    let weight_view = TensorView::contiguous(&weight, weight_shape);
    let out_view = TensorViewMut::contiguous(&mut out, out_shape);
    matmul_nt(input_view, weight_view, out_view);
}

/// Runs `kernel` over shapes straddling the LANES=16 boundary and a decode GEMV shape, with NaN-poisoned scratch.
fn assert_kernel_agrees_with_naive<K: MatMulNtKernel>(kernel: &K) {
    let kernel_name = std::any::type_name::<K>();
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
        let raw_weight = weight_tensor(&weight, n, k);
        let packed = kernel.pack(raw_weight);
        let scratch_len = kernel.scratch_len(m, k, n);
        let mut scratch = vec![f32::NAN; scratch_len];

        let mut out = vec![f32::NAN; m * n];
        let input_shape = Shape::new(m, k);
        let out_shape = Shape::new(m, n);
        let input_view = TensorView::contiguous(&input, input_shape);
        let out_view = TensorViewMut::contiguous(&mut out, out_shape);
        kernel.matmul_nt(input_view, &packed, out_view, &mut scratch);
        let expected = naive_matmul(&input, &weight, m, k, n);
        assert_close(
            &out,
            &expected,
            reassociation_rounding_tolerance,
            format_args!("{kernel_name} must agree with the naive reference at m={m} k={k} n={n}"),
        );
    }
}
