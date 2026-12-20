//! Benchmarks every attention variant over the decode and prefill shapes GPT-2 large calls, in isolation on synthetic data.

#[path = "../common/mod.rs"]
#[allow(dead_code)]
mod common;
mod workload;

use std::time::Duration;

use geppetto::bench::SampleBudget;
use geppetto::tensor::causal_attention::{
    Attention, AttentionNaive, attention_scores_inner_autovec_values_outer,
    attention_scores_inner_tiled_2d_values_outer, attention_scores_outer_packed_k_values_outer,
};
use geppetto::tensor::test::assert_close;

use crate::common::{Collector, progress_bar};
use crate::workload::{AttentionInputs, KEY_PANEL_VECS};

/// Lists `(n_new, n_kv, n_head, head_dim)` workloads for GPT-2 large (`20 x 64 = 1280`): decode across growing cache depths, prefill, and chunked prefill.
const SHAPES: [(usize, usize, usize, usize); 6] = [
    (1, 64, 20, 64),
    (1, 256, 20, 64),
    (1, 1024, 20, 64),
    (128, 128, 20, 64),
    (512, 512, 20, 64),
    (128, 512, 20, 64),
];

/// Bounds sampling to a stable median while keeping the full sweep in tens of seconds.
const BUDGET: SampleBudget = SampleBudget::new(Duration::from_millis(200), 5, 200);

/// Bounds how far each variant may drift from the naive reference.
const TOLERANCE: f32 = 1e-4;

/// Runs one attention variant on the inputs into `out`, with `scratch` sized for any variant.
type Variant = fn(&AttentionInputs, &mut [f32], &mut [f32]);

/// Lists every benchmarked variant by name, the naive reference first.
const VARIANTS: [(&str, Variant); 8] = [
    ("naive", naive),
    (
        "scores inner tiled 2d, 1 query/tile",
        scores_inner_tiled_2d::<1>,
    ),
    (
        "scores inner tiled 2d, 2 queries/tile",
        scores_inner_tiled_2d::<2>,
    ),
    (
        "scores inner tiled 2d, 4 queries/tile",
        scores_inner_tiled_2d::<4>,
    ),
    (
        "scores inner tiled 2d, 8 queries/tile",
        scores_inner_tiled_2d::<8>,
    ),
    ("scores inner autovec, 4 queries/tile", scores_inner_autovec),
    ("scores outer, K packed beforehand", scores_outer_packed_k),
    (
        "scores outer, K repacked every call",
        scores_outer_repacked_k,
    ),
];

fn main() {
    let mut collector = Collector::default();
    for &(name, variant) in &VARIANTS {
        let bar = progress_bar(name, SHAPES.len());
        for &(n_new, n_kv, n_head, head_dim) in &SHAPES {
            let label = format!("q={n_new} kv={n_kv} {n_head}x{head_dim}");
            bar.set_message(label.clone());
            let inputs = AttentionInputs::new(n_new, n_kv, n_head, head_dim);
            let mut out = inputs.zeroed_out();
            let mut scratch = inputs.zeroed_scratch();
            variant(&inputs, &mut out, &mut scratch);
            let expected = reference_out(&inputs);
            assert_close(
                &out,
                &expected,
                TOLERANCE,
                format_args!("'{name}' must match the naive attention at {label}"),
            );
            let samples = BUDGET.sample(|| variant(&inputs, &mut out, &mut scratch));
            let flops = causal_attention_flops(n_new, n_kv, n_head, head_dim);
            collector.record(name, label, flops, &samples);
            bar.inc(1);
        }
        bar.finish_and_clear();
    }
    collector.print_table();
}

fn naive(inputs: &AttentionInputs, out: &mut [f32], scratch: &mut [f32]) {
    let attention = AttentionNaive::new(inputs.n_head);
    let out_view = inputs.out_view(out);
    attention.eval(
        inputs.queries(),
        inputs.keys(),
        inputs.values(),
        out_view,
        scratch,
    );
}

fn scores_inner_tiled_2d<const ROWS: usize>(
    inputs: &AttentionInputs,
    out: &mut [f32],
    scratch: &mut [f32],
) {
    let out_view = inputs.out_view(out);
    attention_scores_inner_tiled_2d_values_outer::<ROWS>(
        inputs.queries(),
        inputs.keys(),
        inputs.values(),
        out_view,
        scratch,
        inputs.n_head,
    );
}

fn scores_inner_autovec(inputs: &AttentionInputs, out: &mut [f32], scratch: &mut [f32]) {
    let out_view = inputs.out_view(out);
    attention_scores_inner_autovec_values_outer::<4>(
        inputs.queries(),
        inputs.keys(),
        inputs.values(),
        out_view,
        scratch,
        inputs.n_head,
    );
}

fn scores_outer_packed_k(inputs: &AttentionInputs, out: &mut [f32], scratch: &mut [f32]) {
    let out_view = inputs.out_view(out);
    attention_scores_outer_packed_k_values_outer::<4, KEY_PANEL_VECS>(
        inputs.queries(),
        &inputs.packed_keys,
        inputs.values(),
        out_view,
        scratch,
        inputs.n_head,
    );
}

fn scores_outer_repacked_k(inputs: &AttentionInputs, out: &mut [f32], scratch: &mut [f32]) {
    let repacked_keys = inputs.repack_keys_per_head();
    let out_view = inputs.out_view(out);
    attention_scores_outer_packed_k_values_outer::<4, KEY_PANEL_VECS>(
        inputs.queries(),
        &repacked_keys,
        inputs.values(),
        out_view,
        scratch,
        inputs.n_head,
    );
}

/// Computes the naive attention output every variant is checked against.
fn reference_out(inputs: &AttentionInputs) -> Vec<f32> {
    let mut expected = inputs.zeroed_out();
    let mut scratch = inputs.zeroed_scratch();
    naive(inputs, &mut expected, &mut scratch);
    expected
}

/// Counts useful causal `Q @ K^T` + `probs @ V` matmul FLOPs: `4 * n_embd * sum_{i=0..n_new} (n_past + i + 1)`.
fn causal_attention_flops(n_new: usize, n_kv: usize, n_head: usize, head_dim: usize) -> f64 {
    let n_past = n_kv - n_new;
    let n_embd = n_head * head_dim;
    let causal_pairs = n_new * n_past + n_new * (n_new + 1) / 2;
    (4 * n_embd * causal_pairs) as f64
}
