//! Benchmarks every [`Linear`] over the shapes GPT-2 large calls, in isolation on synthetic data.

#[path = "../common/mod.rs"]
mod common;
mod workload;

use std::time::Duration;

use geppetto::bench::SampleBudget;
use geppetto::tensor::linear::{
    Linear, LinearInnerProductAutoVecFma, LinearInnerProductAutoVecUnfused,
    LinearInnerProductNaive, LinearInnerProductTiled1dFma, LinearInnerProductTiled1dUnfused,
    LinearInnerProductTiled2d, LinearOuterProductTiled2d,
};

use crate::common::{Collector, progress_bar, short_type_name};
use crate::workload::LinearWorkload;

/// Lists the `(m, k, n)` matmuls one GPT-2 large layer stack issues: decode rows (`m = 1`) for qkv, attn-proj, mlp-up, mlp-down, unembed, then qkv and mlp-up at a prefill tile.
const SHAPES: [(usize, usize, usize); 7] = [
    (1, 1280, 3840),
    (1, 1280, 1280),
    (1, 1280, 5120),
    (1, 5120, 1280),
    (1, 1280, 50257),
    (128, 1280, 3840),
    (128, 1280, 5120),
];

/// Bounds sampling to a stable median while keeping the vocab-sized shapes in tens of seconds.
const BUDGET: SampleBudget = SampleBudget::new(Duration::from_millis(250), 5, 200);

fn main() {
    let mut collector = Collector::default();
    run_bench::<LinearInnerProductNaive>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductAutoVecUnfused<8>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductAutoVecUnfused<16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductAutoVecUnfused<32>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductAutoVecUnfused<64>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductAutoVecFma<8>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductAutoVecFma<16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductAutoVecFma<32>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductAutoVecFma<64>>(&mut collector, &SHAPES);

    run_bench::<LinearInnerProductTiled1dUnfused<2, 16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled1dUnfused<4, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled1dUnfused<4, 8>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled1dFma<2, 16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled1dFma<4, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled1dFma<4, 8>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled1dFma<4, 16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled1dFma<8, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled1dFma<8, 8>>(&mut collector, &SHAPES);

    run_bench::<LinearInnerProductTiled2d<2, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerProductTiled2d<4, 4>>(&mut collector, &SHAPES);

    run_bench::<LinearOuterProductTiled2d<4, 2>>(&mut collector, &SHAPES);
    run_bench::<LinearOuterProductTiled2d<4, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearOuterProductTiled2d<6, 4>>(&mut collector, &SHAPES);
    collector.print_table();
}

/// Benchmarks `L` over every shape, building one workload at a time to bound memory.
fn run_bench<L: Linear>(collector: &mut Collector, shapes: &[(usize, usize, usize)]) {
    let type_name = std::any::type_name::<L>();
    let name = short_type_name(type_name);
    let bar = progress_bar(&name, shapes.len());
    for &(m, k, n) in shapes {
        let label = format!("[{m}, {k}] @ [{k}, {n}]");
        bar.set_message(label.clone());
        let workload = LinearWorkload::<L>::new(m, k, n);
        let samples = workload.compute_samples(BUDGET);
        let flops = (2 * m * k * n) as f64;
        collector.record(&name, label, flops, &samples);
        bar.inc(1);
    }
    bar.finish_and_clear();
}
