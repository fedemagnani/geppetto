//! Provides the kernel-agnostic bench pieces: result collector, progress bar and type-name shortener.

use geppetto::bench::Samples;
use indicatif::{ProgressBar, ProgressStyle};

/// Collects one [`SummaryStats`] row per kernel x workload cell, to print them as one table.
#[derive(Default)]
pub struct Collector {
    rows: Vec<SummaryStats>,
}

impl Collector {
    /// Records one cell: `workload` labels the row, `flops` is the work of one timed call.
    pub fn record(&mut self, kernel: &str, workload: String, flops: f64, samples: &Samples) {
        let kernel_name = kernel.to_string();
        let row = SummaryStats::new(kernel_name, workload, flops, samples);
        self.rows.push(row);
    }

    /// Prints every recorded row as a table on stdout, the kernel column as wide as its longest name.
    pub fn print_table(&self) {
        let kernel_header = "kernel";
        let kernel_name_lens = self.rows.iter().map(|row| row.kernel.len());
        let kernel_width = kernel_name_lens.fold(kernel_header.len(), usize::max);
        println!(
            "{:<kernel_width$} {:>27} {:>12} {:>12} {:>8} {:>9}",
            kernel_header, "workload", "p50", "p95", "spread", "GFLOP/s"
        );
        for row in &self.rows {
            let p50 = format_seconds(row.p50);
            let p95 = format_seconds(row.p95);
            let spread_percent = row.spread * 100.0;
            println!(
                "{:<kernel_width$} {:>27} {:>12} {:>12} {:>7.1}% {:>9.2}",
                row.kernel, row.workload, p50, p95, spread_percent, row.gflops,
            );
        }
    }
}

/// Shortens a `type_name` by dropping every module path, generic arguments included.
pub fn short_type_name(full: &str) -> String {
    let mut short = String::new();
    let mut segment = String::new();
    for character in full.chars() {
        let is_identifier_character = character.is_alphanumeric() || character == '_';
        if is_identifier_character {
            segment.push(character);
        } else if character == ':' {
            segment.clear();
        } else {
            short.push_str(&segment);
            segment.clear();
            short.push(character);
        }
    }
    short.push_str(&segment);
    short
}

/// Builds a per-kernel progress bar on stderr, ticking once per cell and clearing on finish.
pub fn progress_bar(kernel: &str, cells: usize) -> ProgressBar {
    let template = "{spinner:.green} {prefix:43.bold.cyan} [{bar:30.cyan/blue}] {pos}/{len} {elapsed} {msg:.dim}";
    let style = ProgressStyle::with_template(template)
        .expect("static template is valid")
        .progress_chars("=> ");
    let kernel_name = kernel.to_string();
    let bar = ProgressBar::new(cells as u64)
        .with_style(style)
        .with_prefix(kernel_name);
    let spinner_tick_interval = std::time::Duration::from_millis(200);
    bar.enable_steady_tick(spinner_tick_interval);
    bar
}

/// Summarizes one kernel x workload cell's [`Samples`] into the stats the table prints.
struct SummaryStats {
    kernel: String,
    workload: String,
    p50: f64,
    p95: f64,
    spread: f64,
    gflops: f64,
}

impl SummaryStats {
    fn new(kernel: String, workload: String, flops: f64, samples: &Samples) -> SummaryStats {
        let p50 = samples.median();
        let p95 = samples.percentile(0.95);
        let spread = samples.relative_spread();
        SummaryStats {
            kernel,
            workload,
            p50,
            p95,
            spread,
            gflops: flops / p50 / 1e9,
        }
    }
}

fn format_seconds(seconds: f64) -> String {
    let is_seconds_scale = seconds >= 1.0;
    let is_millis_scale = seconds >= 1e-3;
    if is_seconds_scale {
        format!("{seconds:.2} s")
    } else if is_millis_scale {
        format!("{:.2} ms", seconds * 1e3)
    } else {
        format!("{:.2} µs", seconds * 1e6)
    }
}
