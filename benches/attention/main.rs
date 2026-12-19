//! Benchmarks every [`Attention`] over the decode and prefill shapes GPT-2 large calls, in isolation on synthetic data.

#[path = "../common/mod.rs"]
mod common;
mod workload;

use std::time::Duration;

use geppetto::bench::SampleBudget;
use geppetto::tensor::causal_attention::{
    Attention, AttentionFused, AttentionMatMulNt, AttentionNaive,
};
use geppetto::tensor::matmul_nt::{
    MatMulNtAutoVecFma, MatMulNtAutoVecUnfused, MatMulNtNeonTiled, MatMulNtTiledFma,
};

use crate::common::{Collector, progress_bar, short_type_name};
use crate::workload::AttentionWorkload;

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

fn main() {
    let mut collector = Collector::default();
    run_bench::<AttentionNaive>(&mut collector, &SHAPES);
    run_bench::<AttentionMatMulNt<MatMulNtAutoVecUnfused<16>>>(&mut collector, &SHAPES);
    run_bench::<AttentionMatMulNt<MatMulNtAutoVecFma<16>>>(&mut collector, &SHAPES);
    run_bench::<AttentionMatMulNt<MatMulNtTiledFma<4, 16>>>(&mut collector, &SHAPES);
    run_bench::<AttentionMatMulNt<MatMulNtNeonTiled<4, 4>>>(&mut collector, &SHAPES);

    run_bench::<AttentionFused<1>>(&mut collector, &SHAPES);
    run_bench::<AttentionFused<2>>(&mut collector, &SHAPES);
    run_bench::<AttentionFused<4>>(&mut collector, &SHAPES);
    run_bench::<AttentionFused<8>>(&mut collector, &SHAPES);
    collector.print_table();
}

/// Benchmarks `A` over every `(n_new, n_kv, n_head, head_dim)` cell, counting causal matmul FLOPs.
fn run_bench<A: Attention>(collector: &mut Collector, shapes: &[(usize, usize, usize, usize)]) {
    let type_name = std::any::type_name::<A>();
    let name = short_type_name(type_name);
    let bar = progress_bar(&name, shapes.len());
    for &(n_new, n_kv, n_head, head_dim) in shapes {
        let label = format!("q={n_new} kv={n_kv} {n_head}x{head_dim}");
        bar.set_message(label.clone());
        let workload = AttentionWorkload::<A>::new(n_new, n_kv, n_head, head_dim);
        let samples = workload.compute_samples(BUDGET);
        let flops = causal_attention_flops(n_new, n_kv, n_head, head_dim);
        collector.record(&name, label, flops, &samples);
        bar.inc(1);
    }
    bar.finish_and_clear();
}

/// Counts useful causal `Q @ K^T` + `probs @ V` matmul FLOPs: `4 * n_embd * sum_{i=0..n_new} (n_past + i + 1)`.
fn causal_attention_flops(n_new: usize, n_kv: usize, n_head: usize, head_dim: usize) -> f64 {
    let n_past = n_kv - n_new;
    let n_embd = n_head * head_dim;
    let causal_pairs = n_new * n_past + n_new * (n_new + 1) / 2;
    (4 * n_embd * causal_pairs) as f64
}
