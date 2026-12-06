use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::bench::alloc::AllocStats;
use crate::bench::{CORPUS, Samples, Scenario};
use crate::generate::{GenerateError, GenerationConfig, Generator};
use crate::gguf::{GgufError, GgufFile};
use crate::gpt2::{Gpt2Model, ModelError};
use crate::sampling::Greedy;
use crate::tokenizer::{TokenId, Tokenizer, TokenizerError};

/// Measure scenarios with a harness that loads the model once.
pub struct Harness {
    model_path: PathBuf,
    model: Gpt2Model,
    /// Token ids of the corpus, cycled to build prompts of any length.
    corpus_tokens: Vec<TokenId>,
}

impl Harness {
    pub fn load(model_path: &Path) -> Result<Harness, BenchError> {
        let file = GgufFile::open(model_path)?;
        let model = Gpt2Model::from_gguf(&file)?;
        let tokenizer = Tokenizer::from_gguf(&file)?;
        let corpus_tokens = tokenizer.encode(CORPUS)?;
        let has_corpus_tokens = !corpus_tokens.is_empty();
        assert!(has_corpus_tokens, "corpus tokenized to nothing");

        let model_path = model_path.to_path_buf();
        Ok(Harness {
            model_path,
            model,
            corpus_tokens,
        })
    }

    /// Measure one scenario: `warmup` discarded runs, then `samples` measured ones.
    pub fn measure_scenario(
        &self,
        scenario: Scenario,
        samples: usize,
        warmup: usize,
    ) -> Result<ScenarioResult, BenchError> {
        let n_ctx = self.model.hparams().n_ctx;
        let needed = scenario.max_context();
        let is_context_too_small = needed > n_ctx;
        if is_context_too_small {
            return Err(BenchError::ContextTooSmall {
                scenario,
                needed,
                n_ctx,
            });
        }

        for _warmup_index in 0..warmup {
            self.measure_once(scenario)?;
        }
        let mut measurements = Vec::with_capacity(samples);
        for _sample_index in 0..samples {
            let measurement = self.measure_once(scenario)?;
            measurements.push(measurement);
        }
        let peak_rss_bytes = crate::bench::peak_rss_bytes();
        Ok(ScenarioResult {
            scenario,
            measurements,
            peak_rss_bytes,
        })
    }

    fn measure_once(&self, scenario: Scenario) -> Result<Measurement, BenchError> {
        match scenario {
            Scenario::Load => self.measure_load(),
            Scenario::Decode { prompt, new_tokens } => self.measure_decode(prompt, new_tokens),
            Scenario::Prefill { prompt } => self.measure_prefill(prompt),
        }
    }

    /// Measure opening the file and building the model, charging no tokens.
    fn measure_load(&self) -> Result<Measurement, BenchError> {
        let allocs_before = AllocStats::now();
        let started = Instant::now();
        let file = GgufFile::open(&self.model_path)?;
        let model = Gpt2Model::from_gguf(&file)?;
        let elapsed = started.elapsed();
        std::hint::black_box(&model);

        let allocs = AllocStats::since_snapshot(allocs_before);
        Ok(Measurement {
            elapsed,
            tokens: 0,
            forward_calls: 0,
            allocs,
        })
    }

    /// Measure `new_tokens` single-token steps on top of an untimed prefill.
    fn measure_decode(
        &self,
        prompt_len: usize,
        new_tokens: usize,
    ) -> Result<Measurement, BenchError> {
        let prompt = self.prompt(prompt_len);
        let config = GenerationConfig {
            max_new_tokens: new_tokens + 1,
            eos: None,
        };
        let mut generator = Generator::new(&self.model, Greedy, config, &prompt)?;
        let _untimed_prefill_token = generator.next_token()?;

        let allocs_before = AllocStats::now();
        let started = Instant::now();
        let mut produced_tokens = 0;
        for _step_index in 0..new_tokens {
            let next_token = generator.next_token()?;
            let is_exhausted = next_token.is_none();
            if is_exhausted {
                break;
            }
            produced_tokens += 1;
        }
        let elapsed = started.elapsed();
        let allocs = AllocStats::since_snapshot(allocs_before);

        if produced_tokens == 0 {
            let scenario = Scenario::Decode {
                prompt: prompt_len,
                new_tokens,
            };
            return Err(BenchError::NoTokens(scenario));
        }
        Ok(Measurement {
            elapsed,
            tokens: produced_tokens,
            forward_calls: produced_tokens,
            allocs,
        })
    }

    /// Measure the single forward pass consuming the whole prompt, i.e. the time to first token.
    fn measure_prefill(&self, prompt_len: usize) -> Result<Measurement, BenchError> {
        let prompt = self.prompt(prompt_len);
        let config = GenerationConfig {
            max_new_tokens: 1,
            eos: None,
        };
        let mut generator = Generator::new(&self.model, Greedy, config, &prompt)?;

        let allocs_before = AllocStats::now();
        let started = Instant::now();
        let token = generator.next_token()?;
        let elapsed = started.elapsed();
        let allocs = AllocStats::since_snapshot(allocs_before);

        let is_exhausted = token.is_none();
        if is_exhausted {
            let scenario = Scenario::Prefill { prompt: prompt_len };
            return Err(BenchError::NoTokens(scenario));
        }
        Ok(Measurement {
            elapsed,
            tokens: prompt_len,
            forward_calls: 1,
            allocs,
        })
    }

    /// Build a prompt of exactly `prompt_len` tokens by cycling the corpus.
    fn prompt(&self, prompt_len: usize) -> Vec<TokenId> {
        self.corpus_tokens
            .iter()
            .copied()
            .cycle()
            .take(prompt_len)
            .collect()
    }
}

/// Record one timed run of one scenario.
#[derive(Debug, Clone, Copy)]
pub struct Measurement {
    pub elapsed: Duration,
    pub tokens: usize,
    /// Forward passes in the timed region, the allocation denominator since the forward pass is what allocates.
    pub forward_calls: usize,
    /// `None` when the counting allocator is not installed.
    pub allocs: Option<AllocStats>,
}

impl Measurement {
    pub fn tokens_per_second(&self) -> f64 {
        let seconds = self.elapsed.as_secs_f64();
        self.tokens as f64 / seconds
    }

    pub fn allocs_per_forward(&self) -> Option<f64> {
        let allocs = self.allocs?;
        let per_forward = allocs.count as f64 / self.forward_calls as f64;
        Some(per_forward)
    }

    pub fn bytes_per_forward(&self) -> Option<f64> {
        let allocs = self.allocs?;
        let per_forward = allocs.bytes as f64 / self.forward_calls as f64;
        Some(per_forward)
    }
}

/// Every sample of one scenario, plus the statistics the report prints.
#[derive(Debug)]
pub struct ScenarioResult {
    pub scenario: Scenario,
    pub measurements: Vec<Measurement>,
    peak_rss_bytes: Option<u64>,
}

impl ScenarioResult {
    pub fn tokens_per_second(&self) -> Samples {
        let tokens_per_second = self
            .measurements
            .iter()
            .map(Measurement::tokens_per_second)
            .collect();
        Samples::new(tokens_per_second)
    }

    pub fn seconds(&self) -> Samples {
        let seconds = self
            .measurements
            .iter()
            .map(|measurement| measurement.elapsed.as_secs_f64())
            .collect();
        Samples::new(seconds)
    }

    /// Measure milliseconds per timed token: per prompt token for prefill, inter-token latency for decode.
    pub fn millis_per_token(&self) -> Samples {
        let millis_per_token = self
            .measurements
            .iter()
            .map(|measurement| {
                let millis = measurement.elapsed.as_secs_f64() * 1000.0;
                millis / measurement.tokens as f64
            })
            .collect();
        Samples::new(millis_per_token)
    }

    /// Collect allocations per forward pass, comparable across decode and prefill.
    pub fn allocs_per_forward(&self) -> Option<Samples> {
        let per_forward: Option<Vec<f64>> = self
            .measurements
            .iter()
            .map(Measurement::allocs_per_forward)
            .collect();
        per_forward.map(Samples::new)
    }

    pub fn bytes_per_forward(&self) -> Option<Samples> {
        let per_forward: Option<Vec<f64>> = self
            .measurements
            .iter()
            .map(Measurement::bytes_per_forward)
            .collect();
        per_forward.map(Samples::new)
    }

    pub fn samples(&self) -> usize {
        self.measurements.len()
    }

    /// Get the monotonic process peak RSS once this scenario finished, so the jump from the previous one is its cost.
    pub const fn peak_rss_bytes(&self) -> Option<u64> {
        self.peak_rss_bytes
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BenchError {
    #[error(transparent)]
    Gguf(#[from] GgufError),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error(transparent)]
    Generate(#[from] GenerateError),
    #[error("scenario {scenario} needs {needed} context positions, model has {n_ctx}")]
    ContextTooSmall {
        scenario: Scenario,
        needed: usize,
        n_ctx: usize,
    },
    #[error("scenario {0} produced no tokens, so there is nothing to time")]
    NoTokens(Scenario),
}
