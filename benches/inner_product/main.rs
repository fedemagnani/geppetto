//! Benchmarks every [`InnerProduct`] on two contiguous rows, without the matmul loop nest around it.

#[path = "../common/mod.rs"]
mod common;
mod workload;

use std::time::Duration;

use geppetto::bench::SampleBudget;
use geppetto::tensor::inner_product::{
    InnerProduct, InnerProductAutoVecFma, InnerProductAutoVecUnfused, InnerProductNaive,
};

use crate::common::{Collector, progress_bar, short_type_name};
use crate::workload::{INNER_PRODUCTS_PER_CALL, InnerProductWorkload};

/// Lists the row lengths: head width 64, GPT-2 large's 1280 and 5120, and 1283 to exercise every tail path.
const LENGTHS: [usize; 4] = [64, 1280, 1283, 5120];

/// Bounds sampling to a stable median while keeping the run in seconds with every lane width enrolled.
const BUDGET: SampleBudget = SampleBudget::new(Duration::from_millis(250), 5, 200);

fn main() {
    let mut collector = Collector::default();
    run_bench::<InnerProductNaive>(&mut collector, &LENGTHS);
    run_bench::<InnerProductAutoVecUnfused<8>>(&mut collector, &LENGTHS);
    run_bench::<InnerProductAutoVecUnfused<16>>(&mut collector, &LENGTHS);
    run_bench::<InnerProductAutoVecUnfused<32>>(&mut collector, &LENGTHS);
    run_bench::<InnerProductAutoVecUnfused<64>>(&mut collector, &LENGTHS);
    run_bench::<InnerProductAutoVecFma<8>>(&mut collector, &LENGTHS);
    run_bench::<InnerProductAutoVecFma<16>>(&mut collector, &LENGTHS);
    run_bench::<InnerProductAutoVecFma<32>>(&mut collector, &LENGTHS);
    run_bench::<InnerProductAutoVecFma<64>>(&mut collector, &LENGTHS);
    collector.print_table();
}

/// Benchmarks `I` over every length, labelled by its short type name.
fn run_bench<I: InnerProduct>(collector: &mut Collector, lengths: &[usize]) {
    let type_name = std::any::type_name::<I>();
    let name = short_type_name(type_name);
    let lengths_count = lengths.len();
    let bar = progress_bar(&name, lengths_count);
    for &len in lengths {
        let label = format!("k = {len}");
        let bar_label = label.clone();
        bar.set_message(bar_label);
        let workload = InnerProductWorkload::<I>::new(len);
        let samples = workload.compute_samples(BUDGET);
        let flops = (2 * len * INNER_PRODUCTS_PER_CALL) as f64;
        collector.record(&name, label, flops, &samples);
        bar.inc(1);
    }
    bar.finish_and_clear();
}
