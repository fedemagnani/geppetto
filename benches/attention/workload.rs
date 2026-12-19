//! Defines the attention workload: one attention x shape cell on synthetic data.

use std::hint::black_box;

use geppetto::bench::{SampleBudget, Samples};
use geppetto::tensor::causal_attention::Attention;
use geppetto::tensor::test::Rng;
use geppetto::tensor::{Shape, TensorView, TensorViewMut};

/// Holds one attention x shape workload: seeded synthetic QKV and KV cache built once, buffers reused across timed calls.
pub struct AttentionWorkload<A> {
    qkv_shape: Shape,
    kv_shape: Shape,
    out_shape: Shape,
    n_embd: usize,
    qkv: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    attention: A,
    output: Vec<f32>,
    scratch: Vec<f32>,
}

impl<A: Attention> AttentionWorkload<A> {
    /// Builds `[n_new, 3 * n_embd]` QKV activations and `[n_kv, n_embd]` cached keys and values, matching `Gpt2Model::forward_block`.
    pub fn new(n_new: usize, n_kv: usize, n_head: usize, head_dim: usize) -> AttentionWorkload<A> {
        let n_embd = n_head * head_dim;
        let qkv_width = 3 * n_embd;
        let mut rng = Rng::new(0xA77E);
        let qkv = rng.uniform_vec(n_new * qkv_width, 1.0);
        let keys = rng.uniform_vec(n_kv * n_embd, 1.0);
        let values = rng.uniform_vec(n_kv * n_embd, 1.0);
        let attention = A::new(n_head);
        let scratch_len = attention.scratch_len(n_new, n_kv);
        let scratch = vec![0.0f32; scratch_len];
        let output = vec![0.0f32; n_new * n_embd];
        let qkv_shape = Shape::new(n_new, qkv_width);
        let kv_shape = Shape::new(n_kv, n_embd);
        let out_shape = Shape::new(n_new, n_embd);
        AttentionWorkload {
            qkv_shape,
            kv_shape,
            out_shape,
            n_embd,
            qkv,
            keys,
            values,
            attention,
            output,
            scratch,
        }
    }

    /// Samples the attention operator under `budget`, consuming the workload.
    pub fn compute_samples(mut self, budget: SampleBudget) -> Samples {
        budget.sample(|| self.run_attention())
    }

    /// Runs one black-boxed attention call, `q` strided-view mounting included.
    fn run_attention(&mut self) {
        let qkv = black_box(&self.qkv);
        let keys = black_box(&self.keys);
        let values = black_box(&self.values);
        let qkv_view = TensorView::contiguous(qkv, self.qkv_shape);
        let queries = qkv_view.column_block(0, self.n_embd);
        let keys_view = TensorView::contiguous(keys, self.kv_shape);
        let values_view = TensorView::contiguous(values, self.kv_shape);
        let output_view = TensorViewMut::contiguous(&mut self.output, self.out_shape);
        self.attention.eval(
            queries,
            keys_view,
            values_view,
            output_view,
            &mut self.scratch,
        );
        black_box(&self.output);
    }
}
