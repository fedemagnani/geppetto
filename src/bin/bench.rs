//! Benchmark the KPIs in `docs/prompts/onboarding/OPTIMIZATIONS.md`: `cargo run --release --bin bench -- <model.gguf>`.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use geppetto::bench::{BenchError, Environment, Harness, Report, Scenario, peak_rss_bytes};

/// Counts load samples: each one maps and packs a whole model.
const LOAD_SAMPLES: usize = 3;

/// Counts discarded load runs, warming the page cache.
const LOAD_WARMUP: usize = 1;

#[cfg(not(feature = "hotpath-alloc"))]
#[global_allocator]
static ALLOCATOR: geppetto::bench::alloc::CountingAllocator =
    geppetto::bench::alloc::CountingAllocator;

/// Measure geppetto's inference KPIs.
#[derive(Parser)]
struct Cli {
    /// Path to a GPT-2 GGUF model with f32/f16 weights.
    model: PathBuf,
    /// Measured samples per scenario, defaulting to a per-scenario count scaled to sample cost.
    #[arg(long)]
    samples: Option<usize>,
    /// Discarded runs before measuring.
    #[arg(long)]
    warmup: Option<usize>,
    /// Emit machine-readable JSON instead of a table.
    #[arg(long)]
    json: bool,
    /// One quick decode scenario and no load, for checking the harness works.
    #[arg(long)]
    quick: bool,
}

#[hotpath::main]
fn main() -> ExitCode {
    let args = Cli::parse();
    let report = match measure_report(&args) {
        Ok(report) => report,
        Err(err) => {
            let model_path = args.model.display();
            eprintln!("bench: {model_path}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let rendered = if args.json {
        report.to_json()
    } else {
        report.to_text()
    };
    print!("{rendered}");
    ExitCode::SUCCESS
}

/// Measures every selected scenario, then the model load on a full run, into one report.
fn measure_report(args: &Cli) -> Result<Report, BenchError> {
    let environment = Environment::detect();
    let model_bytes = std::fs::metadata(&args.model).map_or(0, |metadata| metadata.len());
    let is_text_output = !args.json;

    let scenarios = if args.quick {
        vec![Scenario::Decode {
            prompt: 1,
            new_tokens: 8,
        }]
    } else {
        Scenario::defaults()
    };

    if is_text_output {
        let model_path = args.model.display();
        eprintln!("loading {model_path} ...");
    }
    let harness = Harness::load(&args.model)?;

    let mut results = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        let samples = args.samples.unwrap_or_else(|| scenario.default_samples());
        let warmup = args.warmup.unwrap_or_else(|| scenario.default_warmup());
        if is_text_output {
            eprintln!("  {scenario}: {warmup} warmup + {samples} samples ...");
        }
        let result = harness.measure_scenario(scenario, samples, warmup)?;
        results.push(result);
    }

    let is_full_run = !args.quick;
    let load_seconds = if is_full_run {
        let samples = args.samples.unwrap_or(LOAD_SAMPLES);
        let warmup = args.warmup.unwrap_or(LOAD_WARMUP);
        if is_text_output {
            eprintln!("  load: {warmup} warmup + {samples} samples ...");
        }
        let measured = harness.measure_load(samples, warmup)?;
        Some(measured)
    } else {
        None
    };

    let model_name = args.model.display().to_string();
    let peak_rss_bytes = peak_rss_bytes();
    let report = Report::new(
        environment,
        model_name,
        model_bytes,
        results,
        peak_rss_bytes,
    );
    let report = match load_seconds {
        Some(load_seconds) => report.with_load_seconds(load_seconds),
        None => report,
    };
    Ok(report)
}
