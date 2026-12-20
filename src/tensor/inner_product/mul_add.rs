//! Defines the [`MulAdd`] lane arithmetic the chunked inner products and tiled kernels are generic over.

/// Folds a product into a lane's running total, `x * y + acc`, in [`f32::mul_add`] argument order.
pub trait MulAdd {
    fn mul_add(x: f32, y: f32, acc: f32) -> f32;
}

/// Computes `x * y + acc` as one fused FMA with a single rounding, via [`f32::mul_add`].
#[derive(Debug, Default, Clone, Copy)]
pub struct Fma;

impl MulAdd for Fma {
    #[inline(always)]
    fn mul_add(x: f32, y: f32, acc: f32) -> f32 {
        x.mul_add(y, acc)
    }
}

/// Computes `x * y + acc` unfused: two roundings, a `fmul.4s` + `fadd.4s` pair per vector.
#[derive(Debug, Default, Clone, Copy)]
pub struct Unfused;

impl MulAdd for Unfused {
    #[inline(always)]
    fn mul_add(x: f32, y: f32, acc: f32) -> f32 {
        x * y + acc
    }
}
