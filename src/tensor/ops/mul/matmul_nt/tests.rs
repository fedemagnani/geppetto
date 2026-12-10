use super::MatMulNtNaive;
use crate::tensor::test::{Rng, assert_close, reference_matmul_nt};
use crate::tensor::{MatMulNt, Shape, TensorView, TensorViewMut};

#[test]
fn strided_operand_matches_a_copied_column_block() {
    let mut rng = Rng::new(0xFACE);
    let fused = rng.uniform_vec(2 * 6, 2.0);
    let weight = rng.uniform_vec(3 * 2, 2.0);

    let copied_block: Vec<f32> = fused.chunks(6).flat_map(|row| row[2..4].to_vec()).collect();
    let expected = reference_matmul_nt(&copied_block, &weight, 2, 2, 3);

    let block_shape = Shape::new(2, 2);
    let weight_shape = Shape::new(3, 2);
    let out_shape = Shape::new(2, 3);
    let strided_block = TensorView::strided(&fused[2..10], block_shape, 6);
    let weight_view = TensorView::contiguous(&weight, weight_shape);
    let mut out = vec![0.0f32; 2 * 3];
    let out_view = TensorViewMut::contiguous(&mut out, out_shape);
    MatMulNtNaive::matmul_nt(strided_block, weight_view, out_view);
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
    let out = reference_matmul_nt(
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
