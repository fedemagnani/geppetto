use crate::tensor::TensorViewMut;

/// sqrt(2/pi), matching ggml's constant to f32 precision.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;
/// The cubic coefficient in the tanh GELU approximation, as in ggml.
const GELU_COEF_A: f32 = 0.044_715;

fn gelu_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// Elementwise GELU in place, using the tanh approximation ggml applies to
/// GPT-2's FFN.
#[hotpath::measure]
pub fn gelu(mut x: TensorViewMut) {
    for r in 0..x.rows() {
        for slot in x.row_mut(r) {
            *slot = gelu_scalar(*slot);
        }
    }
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
        gelu(TensorViewMut::contiguous(&mut out, Shape::new(2, 3)));
        for ((x, got), expected) in inputs.iter().zip(&out).zip(hand_computed) {
            assert!(
                (got - expected).abs() < 1e-3,
                "gelu({x}) = {got}, expected {expected} from 0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))"
            );
        }
    }
}
