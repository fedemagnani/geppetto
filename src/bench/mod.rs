//! Benchmark the KPIs defined in `docs/prompts/onboarding/OPTIMIZATIONS.md`.

pub mod alloc;
mod calibrate;
mod env;
mod report;
mod runner;
mod scenario;
mod stats;
mod timed;

pub use calibrate::SampleBudget;
pub use env::{Environment, peak_rss_bytes};
pub use report::Report;
pub use runner::{BenchError, Harness, Measurement, ScenarioResult};
pub use scenario::Scenario;
pub use stats::Samples;
pub use timed::TimedCall;

/// Prompt the harness with a real English corpus, repeated to build longer deterministic prompts.
pub const CORPUS: &str = "The quick brown fox jumps over the lazy dog. \
Machine learning models process sequences of tokens, and each token attends \
to every token before it. In a transformer, the cost of that attention grows \
with the length of the context, while the cost of the feed-forward layers \
stays the same per position. Understanding which of the two dominates a given \
workload is the whole point of measuring instead of guessing. ";
