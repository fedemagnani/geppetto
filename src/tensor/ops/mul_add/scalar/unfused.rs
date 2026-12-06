use crate::tensor::ops::mul_add::MulAdd;

/// Computes `x * y + acc` unfused: two roundings, a `fmul.4s` + `fadd.4s` pair per vector.
#[derive(Debug, Default, Clone, Copy)]
pub struct Unfused;

impl MulAdd for Unfused {
    #[inline(always)]
    fn mul_add(x: f32, y: f32, acc: f32) -> f32 {
        x * y + acc
    }
}
