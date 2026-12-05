use std::num::NonZeroUsize;

use crate::sampling::{Greedy, Sampler, SamplingError, Stochastic, StochasticConfig};

#[test]
fn draws_follow_the_probabilities() {
    let probs = [0.6f32, 0.3, 0.1];
    let logits = log_probs(&probs);
    let mut sampler = Stochastic::new(config(1.0, 0, 1.0, 2024)).unwrap();

    const N: usize = 60_000;
    let mut counts = [0usize; 3];
    for _ in 0..N {
        counts[sampler.sample(&logits).unwrap() as usize] += 1;
    }
    for (token, &expected) in probs.iter().enumerate() {
        let observed = counts[token] as f32 / N as f32;
        assert!(
            (observed - expected).abs() < 0.01,
            "draw frequencies must match the softmax: token {token} sampled {observed}, expected {expected}"
        );
    }
}

#[test]
fn draws_stay_within_the_top_k_then_top_p_survivors() {
    // top-k 3 renormalizes to [.44, .33, .22], so top-p 0.75 keeps ids 0 and 1;
    // top-p alone would have kept id 2 as well (cumulative .4, .7, .9)
    let logits = log_probs(&[0.4, 0.3, 0.2, 0.06, 0.04]);
    let mut sampler = Stochastic::new(config(1.0, 3, 0.75, 5)).unwrap();
    let mut is_drawn = [false; 5];
    for _ in 0..500 {
        let token = sampler.sample(&logits).unwrap();
        is_drawn[token as usize] = true;
    }
    assert_eq!(
        is_drawn,
        [true, true, false, false, false],
        "top-k must run before top-p, and only their survivors may be drawn"
    );
}

#[test]
fn temperature_approaching_zero_converges_to_greedy() {
    let logits = [0.5, 2.0, 1.0, 1.9];
    let greedy_token = Greedy.sample(&logits).unwrap();
    let mut near_zero_temperature = Stochastic::new(config(1e-6, 0, 1.0, 99)).unwrap();
    for _ in 0..64 {
        let token = near_zero_temperature.sample(&logits).unwrap();
        assert_eq!(
            token, greedy_token,
            "a vanishing temperature must collapse the draw onto the argmax"
        );
    }
}

#[test]
fn greedy_breaks_ties_toward_the_lowest_id() {
    let token = Greedy.sample(&[1.0, 3.0, 3.0, 2.0]).unwrap();
    assert_eq!(token, 1, "greedy must take the first of the tied maxima");
}

#[test]
fn invalid_logits_are_rejected() {
    let mut greedy = Greedy;
    let mut stochastic = Stochastic::new(config(1.0, 0, 1.0, 0)).unwrap();
    let samplers: [&mut dyn Sampler; 2] = [&mut greedy, &mut stochastic];
    for sampler in samplers {
        let empty_error = sampler.sample(&[]).unwrap_err();
        assert_eq!(
            empty_error,
            SamplingError::EmptyLogits,
            "an empty row has nothing to sample"
        );
        let nan_error = sampler.sample(&[1.0, f32::NAN]).unwrap_err();
        assert_eq!(
            nan_error,
            SamplingError::NaNLogit { index: 1 },
            "a NaN logit must be rejected before it poisons the comparisons"
        );
    }
}

#[test]
fn invalid_configs_are_rejected() {
    for bad in [0.0, -1.0, f32::NAN] {
        let error = Stochastic::new(config(bad, 0, 1.0, 0)).unwrap_err();
        assert!(
            matches!(error, SamplingError::InvalidTemperature(_)),
            "temperature {bad} must be rejected: greedy is its own sampler"
        );
    }
    for bad in [-0.1, 1.5, f32::NAN] {
        let error = Stochastic::new(config(1.0, 0, bad, 0)).unwrap_err();
        assert!(
            matches!(error, SamplingError::InvalidTopP(_)),
            "top_p {bad} must be rejected: it is a probability mass in [0, 1]"
        );
    }
}

fn config(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> StochasticConfig {
    StochasticConfig {
        temperature,
        top_k,
        top_p,
        min_keep: NonZeroUsize::MIN,
        seed,
    }
}

/// Logits that are log-probabilities, so an untruncated softmax reproduces them.
fn log_probs(probs: &[f32]) -> Vec<f32> {
    probs.iter().map(|p| p.ln()).collect()
}
