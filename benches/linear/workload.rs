//! Defines the linear workload: one linear x shape cell on synthetic data.

use std::hint::black_box;

use geppetto::bench::{SampleBudget, Samples};
use geppetto::tensor::linear::Linear;
use geppetto::tensor::test::{Rng, weight_tensor};
use geppetto::tensor::{Shape, TensorView, TensorViewMut};

/// Holds one linear x shape workload: seeded synthetic operands built once, buffers reused across timed calls.
pub struct LinearWorkload<L> {
    input_shape: Shape,
    output_shape: Shape,
    input: Vec<f32>,
    linear: L,
    output: Vec<f32>,
    scratch: Vec<f32>,
}

impl<L: Linear> LinearWorkload<L> {
    /// Builds `[m, k]` activations and a bias-free linear built from an `[n, k]` weight, so the timed call is the product alone.
    pub fn new(m: usize, k: usize, n: usize) -> LinearWorkload<L> {
        let mut rng = Rng::new(0xBE7C4);
        let input = rng.uniform_vec(m * k, 1.0);
        let weight = rng.uniform_vec(n * k, 1.0);
        let raw_weight = weight_tensor(&weight, n, k);
        let linear = L::bind(raw_weight, None);
        let scratch_len = linear.scratch_len(m);
        let scratch = vec![0.0f32; scratch_len];
        let output = vec![0.0f32; m * n];
        let input_shape = Shape::new(m, k);
        let output_shape = Shape::new(m, n);
        LinearWorkload {
            input_shape,
            output_shape,
            input,
            linear,
            output,
            scratch,
        }
    }

    /// Samples the linear under `budget`, consuming the workload.
    pub fn compute_samples(mut self, budget: SampleBudget) -> Samples {
        budget.sample(|| self.run_linear())
    }

    /// Runs one black-boxed linear call, view mounting included.
    fn run_linear(&mut self) {
        let input = black_box(&self.input);
        let input_view = TensorView::contiguous(input, self.input_shape);
        let output_view = TensorViewMut::contiguous(&mut self.output, self.output_shape);
        self.linear.eval(input_view, output_view, &mut self.scratch);
        black_box(&self.output);
    }
}
