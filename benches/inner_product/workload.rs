//! Defines the inner-product workload: one kernel x length cell on synthetic data.

use std::hint::black_box;
use std::marker::PhantomData;

use geppetto::bench::{SampleBudget, Samples};
use geppetto::tensor::inner_product::InnerProduct;
use geppetto::tensor::test::Rng;

/// Batches inner products per timed call to stay above timer resolution, operands cache-hot.
pub const INNER_PRODUCTS_PER_CALL: usize = 512;

/// Holds one inner-product x length workload: two seeded synthetic rows, evaluated [`INNER_PRODUCTS_PER_CALL`] times per timed call.
pub struct InnerProductWorkload<I> {
    a: Vec<f32>,
    b: Vec<f32>,
    _inner: PhantomData<I>,
}

impl<I: InnerProduct> InnerProductWorkload<I> {
    pub fn new(len: usize) -> InnerProductWorkload<I> {
        let mut rng = Rng::new(0xD07);
        let a = rng.uniform_vec(len, 1.0);
        let b = rng.uniform_vec(len, 1.0);
        InnerProductWorkload {
            a,
            b,
            _inner: PhantomData,
        }
    }

    /// Samples the inner-product batch under `budget`, consuming the workload.
    pub fn compute_samples(self, budget: SampleBudget) -> Samples {
        budget.sample(|| self.run_inner_product_batch())
    }

    /// Runs one batch black-boxed on both sides, so the compiler can neither hoist nor fold it.
    fn run_inner_product_batch(&self) {
        let mut sum = 0.0f32;
        for _eval_index in 0..INNER_PRODUCTS_PER_CALL {
            let a_slice = self.a.as_slice();
            let b_slice = self.b.as_slice();
            let a = black_box(a_slice);
            let b = black_box(b_slice);
            sum += I::eval(a, b);
        }
        black_box(sum);
    }
}
