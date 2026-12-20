//! Benchmarks every [`Linear`] over the shapes GPT-2 large calls, in isolation on synthetic data.

#[path = "../common/mod.rs"]
mod common;
mod workload;

use std::time::Duration;

use geppetto::bench::SampleBudget;
use geppetto::tensor::linear::{
    Linear, LinearInnerAutoVecFma, LinearInnerAutoVecUnfused, LinearInnerTiled1dFma,
    LinearInnerTiled1dUnfused, LinearInnerTiled2d, LinearNaive, LinearOuterTiled2d,
    LinearPackedNeon,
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
    run_bench::<LinearNaive>(&mut collector, &SHAPES);
    run_bench::<LinearInnerAutoVecUnfused<8>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerAutoVecUnfused<16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerAutoVecUnfused<32>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerAutoVecUnfused<64>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerAutoVecFma<8>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerAutoVecFma<16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerAutoVecFma<32>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerAutoVecFma<64>>(&mut collector, &SHAPES);

    run_bench::<LinearInnerTiled1dUnfused<2, 16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled1dUnfused<4, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled1dUnfused<4, 8>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled1dFma<2, 16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled1dFma<4, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled1dFma<4, 8>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled1dFma<4, 16>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled1dFma<8, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled1dFma<8, 8>>(&mut collector, &SHAPES);

    run_bench::<LinearInnerTiled2d<2, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearInnerTiled2d<4, 4>>(&mut collector, &SHAPES);

    run_bench::<LinearOuterTiled2d<4, 2>>(&mut collector, &SHAPES);
    run_bench::<LinearOuterTiled2d<4, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearOuterTiled2d<6, 4>>(&mut collector, &SHAPES);

    // TODO: temporary until LinearOuterTiled2d replaces LinearPackedNeon in step 4.
    run_bench::<LinearPackedNeon<2, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearPackedNeon<4, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearPackedNeon<6, 4>>(&mut collector, &SHAPES);
    run_bench::<LinearPackedNeon<8, 2>>(&mut collector, &SHAPES);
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
