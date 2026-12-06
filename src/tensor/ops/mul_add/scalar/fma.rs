use crate::tensor::ops::mul_add::MulAdd;

/// Computes `x * y + acc` as one fused FMA with a single rounding, via [`f32::mul_add`].
#[derive(Debug, Default, Clone, Copy)]
pub struct Fma;

impl MulAdd for Fma {
    #[inline(always)]
    fn mul_add(x: f32, y: f32, acc: f32) -> f32 {
        x.mul_add(y, acc)
    }
}
