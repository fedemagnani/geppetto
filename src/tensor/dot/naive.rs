use super::DotProduct;

/// Computes the naive serial dot product: one accumulator, the semantic baseline.
#[derive(Debug, Default, Clone, Copy)]
pub struct DotProductNaive;

impl DotProduct for DotProductNaive {
    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
}
