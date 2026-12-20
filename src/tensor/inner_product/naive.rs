use super::InnerProduct;

/// Evaluates the naive serial inner product with one accumulator, the semantic baseline.
#[derive(Debug, Default, Clone, Copy)]
pub struct InnerProductNaive;

impl InnerProduct for InnerProductNaive {
    #[inline(always)]
    fn eval(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
}
