use std::fmt;

/// Describe one measurable benchmark scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scenario {
    /// Decode `new_tokens` timed single-token steps at the cache depth of an untimed `prompt` prefill.
    Decode { prompt: usize, new_tokens: usize },
    /// Prefill `prompt` tokens in one timed forward pass, i.e. the time to first token.
    Prefill { prompt: usize },
    /// Load the GGUF and build the model.
    Load,
}

impl Scenario {
    /// List the defaults, headline decode first and `Load` last so its second model never inflates later peak RSS.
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
            Scenario::Load,
        ]
    }

    /// Pick the default samples count, scaled down for slow scenarios.
    pub const fn default_samples(self) -> usize {
        match self {
            Scenario::Load => 3,
            Scenario::Decode { prompt, .. } => {
                if prompt <= 1 {
                    10
                } else {
                    3
                }
            }
            Scenario::Prefill { prompt } => {
                if prompt <= 128 {
                    10
                } else {
                    3
                }
            }
        }
    }

    pub const fn default_warmup(self) -> usize {
        match self {
            Scenario::Load => 1,
            Scenario::Decode { prompt, .. } => {
                if prompt <= 1 {
                    2
                } else {
                    1
                }
            }
            Scenario::Prefill { .. } => 1,
        }
    }

    /// Report the cache depth the timed work starts from.
    pub const fn cache_depth(self) -> usize {
        match self {
            Scenario::Load | Scenario::Prefill { .. } => 0,
            Scenario::Decode { prompt, .. } => prompt,
        }
    }

    /// Compute the longest context the scenario touches, checked against `n_ctx` before running.
    pub const fn max_context(self) -> usize {
        match self {
            Scenario::Load => 0,
            Scenario::Decode { prompt, new_tokens } => prompt + new_tokens + 1,
            Scenario::Prefill { prompt } => prompt + 1,
        }
    }

    pub const fn key(self) -> &'static str {
        match self {
            Scenario::Load => "load",
            Scenario::Decode { .. } => "decode",
            Scenario::Prefill { .. } => "prefill",
        }
    }
}

impl fmt::Display for Scenario {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scenario::Load => write!(f, "load"),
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
