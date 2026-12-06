//! Defines the matmul_nt workload: one kernel x shape cell on synthetic data.

use std::hint::black_box;

use geppetto::bench::{SampleBudget, Samples, TimedCall};
use geppetto::tensor::test::{Rng, weight_tensor};
use geppetto::tensor::{MatMulNtKernel, Shape, TensorView, TensorViewMut};

/// Holds one kernel x shape workload: seeded synthetic operands built once, buffers reused across timed calls.
pub struct MatMulNtWorkload<'k, K: MatMulNtKernel> {
    kernel: &'k K,
    input_shape: Shape,
    output_shape: Shape,
    input: Vec<f32>,
    packed_weight: K::Weights,
    output: Vec<f32>,
    scratch: Vec<f32>,
}

impl<'k, K: MatMulNtKernel> MatMulNtWorkload<'k, K> {
    /// Builds `[m, k]` activations and an `[n, k]` weight, transposed at rest per the nt convention.
    pub fn new(kernel: &'k K, m: usize, k: usize, n: usize) -> MatMulNtWorkload<'k, K> {
        let mut rng = Rng::new(0xBE7C4);
        let input = rng.uniform_vec(m * k, 1.0);
        let weight = rng.uniform_vec(n * k, 1.0);
        let raw_weight = weight_tensor(&weight, n, k);
        let packed_weight = kernel.pack(raw_weight);
        let scratch_len = kernel.scratch_len(m, k, n);
        let scratch = vec![0.0f32; scratch_len];
        let output = vec![0.0f32; m * n];
        let input_shape = Shape::new(m, k);
        let output_shape = Shape::new(m, n);
        MatMulNtWorkload {
            kernel,
            input_shape,
            output_shape,
            input,
            packed_weight,
            output,
            scratch,
        }
    }

    /// Samples the matmul under `budget`, consuming the workload.
    pub fn compute_samples(mut self, budget: SampleBudget) -> Samples {
        let mut timed = TimedCall::new(|| self.run_matmul());
        timed.sample(budget)
    }

    /// Runs one black-boxed matmul call, view mounting included.
    fn run_matmul(&mut self) {
        let input = black_box(&self.input);
        let input_view = TensorView::contiguous(input, self.input_shape);
        let output_view = TensorViewMut::contiguous(&mut self.output, self.output_shape);
        self.kernel.matmul_nt(
            input_view,
            &self.packed_weight,
            output_view,
            &mut self.scratch,
        );
        black_box(&self.output);
    }
}
