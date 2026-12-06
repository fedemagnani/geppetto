use std::fmt;

/// Describe one measurable benchmark scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scenario {
    /// Decode `new_tokens` timed single-token steps at the cache depth of an untimed `prompt` prefill.
    Decode { prompt: usize, new_tokens: usize },
    /// Prefill `prompt` tokens in one timed forward pass, i.e. the time to first token.
    Prefill { prompt: usize },
}

impl Scenario {
    /// List the defaults, headline decode first.
    pub fn defaults() -> Vec<Scenario> {
        vec![
            Scenario::Decode {
                prompt: 1,
                new_tokens: 32,
            },
            Scenario::Decode {
                prompt: 256,
                new_tokens: 32,
            },
            Scenario::Prefill { prompt: 128 },
            Scenario::Prefill { prompt: 512 },
        ]
    }

    /// Pick the default samples count, scaled down for slow scenarios.
    pub const fn default_samples(self) -> usize {
        match self {
            Scenario::Decode { prompt, .. } => {
                let is_cold_cache = prompt <= 1;
                if is_cold_cache { 10 } else { 3 }
            }
            Scenario::Prefill { prompt } => {
                let is_short_prompt = prompt <= 128;
                if is_short_prompt { 10 } else { 3 }
            }
        }
    }

    pub const fn default_warmup(self) -> usize {
        match self {
            Scenario::Decode { prompt, .. } => {
                let is_cold_cache = prompt <= 1;
                if is_cold_cache { 2 } else { 1 }
            }
            Scenario::Prefill { .. } => 1,
        }
    }

    /// Report the cache depth the timed work starts from.
    pub const fn cache_depth(self) -> usize {
        match self {
            Scenario::Prefill { .. } => 0,
            Scenario::Decode { prompt, .. } => prompt,
        }
    }

    /// Compute the longest context the scenario touches, checked against `n_ctx` before running.
    pub const fn max_context(self) -> usize {
        match self {
            Scenario::Decode { prompt, new_tokens } => prompt + new_tokens + 1,
            Scenario::Prefill { prompt } => prompt + 1,
        }
    }

    pub const fn key(self) -> &'static str {
        match self {
            Scenario::Decode { .. } => "decode",
            Scenario::Prefill { .. } => "prefill",
        }
    }
}

impl fmt::Display for Scenario {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scenario::Decode { prompt, new_tokens } => {
                write!(f, "decode@{prompt} x{new_tokens}")
            }
            Scenario::Prefill { prompt } => write!(f, "prefill@{prompt}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_scenarios_fit_the_gpt2_context_window() {
        let gpt2_n_ctx = 1024;
        for scenario in Scenario::defaults() {
            let max_context = scenario.max_context();
            assert!(
                max_context <= gpt2_n_ctx,
                "default scenario {scenario} needs {max_context} positions, more than GPT-2's {gpt2_n_ctx}"
            );
        }
    }
}
