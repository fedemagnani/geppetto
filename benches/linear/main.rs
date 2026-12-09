//! Benchmarks every [`Linear`] over the shapes GPT-2 large calls, in isolation on synthetic data.

#[path = "../common/mod.rs"]
mod common;
mod workload;

use std::time::Duration;

use geppetto::bench::SampleBudget;
use geppetto::tensor::linear::{Linear, LinearMatMulNt, LinearPackedNeon};
use geppetto::tensor::ops::mul::matmul_nt::{
    MatMulNtAutoVecFma, MatMulNtAutoVecUnfused, MatMulNtNaive, MatMulNtNeonTiled, MatMulNtTiledFma,
    MatMulNtTiledUnfused,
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
    run_bench::<LinearMatMulNt<MatMulNtNaive>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtAutoVecUnfused<8>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtAutoVecUnfused<16>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtAutoVecUnfused<32>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtAutoVecUnfused<64>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtAutoVecFma<8>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtAutoVecFma<16>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtAutoVecFma<32>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtAutoVecFma<64>>>(&mut collector, &SHAPES);

    run_bench::<LinearMatMulNt<MatMulNtTiledUnfused<2, 16>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtTiledUnfused<4, 4>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtTiledUnfused<4, 8>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtTiledFma<2, 16>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtTiledFma<4, 4>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtTiledFma<4, 8>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtTiledFma<4, 16>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtTiledFma<8, 4>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtTiledFma<8, 8>>>(&mut collector, &SHAPES);

    run_bench::<LinearMatMulNt<MatMulNtNeonTiled<2, 4>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtNeonTiled<4, 2>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtNeonTiled<4, 4>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtNeonTiled<6, 4>>>(&mut collector, &SHAPES);
    run_bench::<LinearMatMulNt<MatMulNtNeonTiled<8, 2>>>(&mut collector, &SHAPES);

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
