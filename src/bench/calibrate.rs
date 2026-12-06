//! Sample a timed call under a wall-clock budget.

use std::time::{Duration, Instant};

use crate::bench::Samples;

/// Budget samples as `clamp(target / once, min_samples, max_samples)` for a call measured to take `once`.
#[derive(Debug, Clone, Copy)]
pub struct SampleBudget {
    target: Duration,
    min_samples: usize,
    max_samples: usize,
}

impl SampleBudget {
    /// Build a budget, panicking when `min_samples` is zero or exceeds `max_samples`.
    pub const fn new(target: Duration, min_samples: usize, max_samples: usize) -> SampleBudget {
        assert!(min_samples >= 1, "a budget must afford at least one sample");
        assert!(
            min_samples <= max_samples,
            "inverted sample bounds: min_samples > max_samples"
        );
        SampleBudget {
            target,
            min_samples,
            max_samples,
        }
    }

    /// Sample `call` as often as the budget allows, the calibration run doubling as warmup.
    pub fn sample(&self, mut call: impl FnMut()) -> Samples {
        let calibration_duration = measure(&mut call);
        let num_iterations = self.num_iterations(calibration_duration);
        let times = (0..num_iterations)
            .map(|_iteration| measure(&mut call).as_secs_f64())
            .collect();
        Samples::new(times)
    }

    /// Count the iterations of a call taking `once` that fit `target`, a zero `once` saturating to `max_samples`.
    fn num_iterations(&self, once: Duration) -> usize {
        let target_seconds = self.target.as_secs_f64();
        let once_seconds = once.as_secs_f64();
        let affordable_iterations = (target_seconds / once_seconds) as usize;
        affordable_iterations.clamp(self.min_samples, self.max_samples)
    }
}

/// Measure the wall-clock duration of one call.
fn measure(call: &mut impl FnMut()) -> Duration {
    let started = Instant::now();
    call();
    started.elapsed()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn num_iterations_clamps_the_budget_quotient_to_the_sample_bounds() {
        let target = Duration::from_millis(50);
        let budget = SampleBudget::new(target, 2, 30);
        let mid_range_duration = Duration::from_millis(5);
        let over_budget_duration = Duration::from_millis(100);
        let instant_call = budget.num_iterations(Duration::ZERO);
        let mid_range_call = budget.num_iterations(mid_range_duration);
        let over_budget_call = budget.num_iterations(over_budget_duration);
        assert_eq!(
            instant_call, 30,
            "a zero-duration call must saturate to max_samples"
        );
        assert_eq!(
            mid_range_call, 10,
            "a mid-range call gets target / once samples"
        );
        assert_eq!(
            over_budget_call, 2,
            "a call slower than the budget still gets min_samples"
        );
    }
}
