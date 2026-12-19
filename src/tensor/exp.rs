//! Approximates f32 `exp` faster than std, for kernels that tolerate the error.

/// Computes `exp(x)` on `[-87.33654, 88.0]` via `2^k * poly(x - k ln 2)` (degree-6 Cody-Waite), returning `0.0` below `-87.33654`.
#[inline(always)]
pub(crate) fn exp_f32(x: f32) -> f32 {
    const EXP_MIN: f32 = -87.336_54;
    const EXP_MAX: f32 = 88.0;
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const C6: f32 = 1.0 / 720.0;
    const C5: f32 = 1.0 / 120.0;
    const C4: f32 = 1.0 / 24.0;
    const C3: f32 = 1.0 / 6.0;
    const C2: f32 = 0.5;

    let lower_bounded = x.max(EXP_MIN);
    let clamped = lower_bounded.min(EXP_MAX);
    let k = (clamped * LOG2_E).round();
    let neg_k = -k;
    let r_hi = neg_k.mul_add(LN2_HI, clamped);
    let r = neg_k.mul_add(LN2_LO, r_hi);

    let p5 = C6.mul_add(r, C5);
    let p4 = p5.mul_add(r, C4);
    let p3 = p4.mul_add(r, C3);
    let p2 = p3.mul_add(r, C2);
    let p1 = p2.mul_add(r, 1.0);
    let poly = p1.mul_add(r, 1.0);

    let biased_exp = (k as i32) + 127;
    let exp_bits = (biased_exp as u32) << 23;
    let two_pow_k = f32::from_bits(exp_bits);
    let scaled = poly * two_pow_k;
    let is_above_underflow = x >= EXP_MIN;
    if is_above_underflow { scaled } else { 0.0 }
}
