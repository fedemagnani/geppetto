//! Benchmarks every [`DotProduct`] on two contiguous rows, without the matmul loop nest around it.

#[path = "../common/mod.rs"]
mod common;
mod workload;

use std::time::Duration;

use geppetto::bench::SampleBudget;
use geppetto::tensor::ops::mul::matmul_nt::{
    DotAutoVecFma, DotAutoVecUnfused, DotProduct, DotProductNaive,
};

use crate::common::{Collector, progress_bar, short_type_name};
use crate::workload::{DOTS_PER_CALL, DotWorkload};

/// Lists the dot lengths: head width 64, GPT-2 large's 1280 and 5120, and 1283 to exercise every tail path.
const LENGTHS: [usize; 4] = [64, 1280, 1283, 5120];

/// Bounds sampling to a stable median while keeping the run in seconds with every lane width enrolled.
const BUDGET: SampleBudget = SampleBudget::new(Duration::from_millis(250), 5, 200);

fn main() {
    let mut collector = Collector::default();
    run_bench::<DotProductNaive>(&mut collector, &LENGTHS);
    run_bench::<DotAutoVecUnfused<8>>(&mut collector, &LENGTHS);
    run_bench::<DotAutoVecUnfused<16>>(&mut collector, &LENGTHS);
    run_bench::<DotAutoVecUnfused<32>>(&mut collector, &LENGTHS);
    run_bench::<DotAutoVecUnfused<64>>(&mut collector, &LENGTHS);
    run_bench::<DotAutoVecFma<8>>(&mut collector, &LENGTHS);
    run_bench::<DotAutoVecFma<16>>(&mut collector, &LENGTHS);
    run_bench::<DotAutoVecFma<32>>(&mut collector, &LENGTHS);
    run_bench::<DotAutoVecFma<64>>(&mut collector, &LENGTHS);
    collector.print_table();
}

/// Benchmarks `D` over every length, labelled by its short type name.
fn run_bench<D: DotProduct>(collector: &mut Collector, lengths: &[usize]) {
    let type_name = std::any::type_name::<D>();
    let name = short_type_name(type_name);
    let bar = progress_bar(&name, lengths.len());
    for &len in lengths {
        let label = format!("k = {len}");
        bar.set_message(label.clone());
        let workload = DotWorkload::<D>::new(len);
        let samples = workload.compute_samples(BUDGET);
        let flops = (2 * len * DOTS_PER_CALL) as f64;
        collector.record(&name, label, flops, &samples);
        bar.inc(1);
    }
    bar.finish_and_clear();
}
