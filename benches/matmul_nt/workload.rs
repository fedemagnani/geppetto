//! The measured unit: one kernel x shape cell on synthetic data.

use std::hint::black_box;

use geppetto::bench::{SampleBudget, Samples, TimedCall};
use geppetto::tensor::test::{Rng, weight_tensor};
use geppetto::tensor::{MatmulNtKernel, Shape, TensorView, TensorViewMut};

/// One kernel x shape cell: synthetic operands built once, buffers reused
/// across every timed call. The RNG is a construction detail -- each cell
/// seeds its own, so a cell's data never depends on which cells ran before
/// it.
pub struct Sampler<'k, K: MatmulNtKernel> {
    kernel: &'k K,
    a: Shape,
    out: Shape,
    input: Vec<f32>,
    packed: K::Weights,
    out_buf: Vec<f32>,
    scratch: Vec<f32>,
}

impl<'k, K: MatmulNtKernel> Sampler<'k, K> {
    /// Builds `[m, k]` activations and an `[n, k]` weight, transposed at rest per the nt convention.
    pub fn new(kernel: &'k K, m: usize, k: usize, n: usize) -> Sampler<'k, K> {
        let mut rng = Rng::new(0xBE7C4);
        let input = rng.vec(m * k, 1.0);
        let weight = rng.vec(n * k, 1.0);
        let packed = kernel.pack(weight_tensor(&weight, n, k));
        let scratch = vec![0.0f32; kernel.scratch_len(m, k, n)];
        let out_buf = vec![0.0f32; m * n];
        Sampler {
            kernel,
            a: Shape::new(m, k),
            out: Shape::new(m, n),
            input,
            packed,
            out_buf,
            scratch,
        }
    }

    /// One matmul call, black-boxed: the unit both warmup and sampling
    /// measure. View mounting rides inside the measured region; it is two
    /// stack constructions, noise against a microseconds-scale kernel.
    fn call(&mut self) {
        let a = TensorView::contiguous(black_box(&self.input), self.a);
        let out = TensorViewMut::contiguous(&mut self.out_buf, self.out);
        self.kernel
            .matmul_nt(a, &self.packed, out, &mut self.scratch);
        black_box(&self.out_buf);
    }

    /// Samples the call under `budget`, consuming the workload.
    pub fn compute_samples(mut self, budget: SampleBudget) -> Samples {
        let mut timed = TimedCall::new(|| self.call());
        timed.sample(budget)
    }
}
