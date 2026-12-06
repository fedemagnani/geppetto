use crate::tensor::TensorViewMut;

/// Approximates sqrt(2/pi) to f32 precision, matching ggml's constant.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;
/// Weights the cubic term of the tanh GELU approximation, as in ggml.
const GELU_COEF_A: f32 = 0.044_715;

/// Applies GELU in place with the tanh approximation ggml uses for GPT-2's FFN.
#[hotpath::measure]
pub fn gelu(mut x: TensorViewMut) {
    for r in 0..x.rows() {
        for slot in x.row_mut(r) {
            *slot = gelu_scalar(*slot);
        }
    }
}

/// Computes gelu(x) = 0.5 x (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x^2))).
fn gelu_scalar(x: f32) -> f32 {
    let tanh_argument = SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x);
    0.5 * x * (1.0 + tanh_argument.tanh())
}

#[cfg(test)]
mod tests {
    use super::gelu;
    use crate::tensor::{Shape, TensorViewMut};

    #[test]
    fn gelu_matches_hand_computed_tanh_approximation() {
        let inputs = [0.0, 1.0, -1.0, 2.0, 6.0, -6.0];
        let hand_computed = [0.0, 0.8412, -0.1588, 1.9546, 6.0, 0.0];
        let mut out = inputs.to_vec();
        let shape = Shape::new(2, 3);
        let out_view = TensorViewMut::contiguous(&mut out, shape);
        gelu(out_view);
        for ((x, got), expected) in inputs.iter().zip(&out).zip(hand_computed) {
            assert!(
                (got - expected).abs() < 1e-3,
                "gelu({x}) = {got}, expected {expected} from 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))"
            );
        }
    }
}
