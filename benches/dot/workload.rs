//! Defines the dot workload: one dot x length cell on synthetic data.

use std::hint::black_box;
use std::marker::PhantomData;

use geppetto::bench::{SampleBudget, Samples, TimedCall};
use geppetto::tensor::ops::mul::matmul_nt::DotProduct;
use geppetto::tensor::test::Rng;

/// Batches dots per timed call to stay above timer resolution, operands cache-hot.
pub const DOTS_PER_CALL: usize = 512;

/// Holds one dot x length workload: two seeded synthetic rows, dotted [`DOTS_PER_CALL`] times per timed call.
pub struct DotWorkload<D> {
    a: Vec<f32>,
    b: Vec<f32>,
    _dot: PhantomData<D>,
}

impl<D: DotProduct> DotWorkload<D> {
    pub fn new(len: usize) -> DotWorkload<D> {
        let mut rng = Rng::new(0xD07);
        let a = rng.uniform_vec(len, 1.0);
        let b = rng.uniform_vec(len, 1.0);
        DotWorkload {
            a,
            b,
            _dot: PhantomData,
        }
    }

    /// Samples the dot batch under `budget`, consuming the workload.
    pub fn compute_samples(self, budget: SampleBudget) -> Samples {
        let mut timed = TimedCall::new(|| self.run_dot_batch());
        timed.sample(budget)
    }

    /// Runs one batch of dots black-boxed on both sides, so the compiler can neither hoist nor fold them.
    fn run_dot_batch(&self) {
        let mut sum = 0.0f32;
        for _dot_index in 0..DOTS_PER_CALL {
            let a = black_box(self.a.as_slice());
            let b = black_box(self.b.as_slice());
            sum += D::dot(a, b);
        }
        black_box(sum);
    }
}
