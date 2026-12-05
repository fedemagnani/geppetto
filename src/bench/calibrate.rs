//! Turns a wall-clock budget into a sample count.

use std::time::Duration;

/// How many samples a time budget affords: divide the budget by one call's
/// duration, clamp to `[min, max]` samples. Pure arithmetic over a
/// measurement someone else took, usually a first [`TimedCall::measure`].
///
/// One measured call is deliberately all the calibration spends: the
/// functions benchmarked here (matmul-sized, microseconds and up) dwarf
/// timer resolution, and the `min` floor absorbs what noise remains. Calls
/// too fast to time saturate to `max` samples; calls slower than the whole
/// budget still get `min`.
///
/// [`TimedCall::measure`]: crate::bench::TimedCall::measure
#[derive(Debug, Clone, Copy)]
pub struct SampleBudget {
    target: Duration,
    min_samples: usize,
    max_samples: usize,
}

impl SampleBudget {
    /// Panics if the bounds are inverted or `min_samples` is zero: a budget
    /// affording no samples is a bug in the caller, not a value to return.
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

    /// How many iterations of a call taking `once` fit
    /// [`target`](SampleBudget::new). A zero duration divides to infinity,
    /// which the float-to-int cast saturates and the clamp caps at
    /// `max_samples`.
    pub fn num_iterations(&self, once: Duration) -> usize {
        let fits = (self.target.as_secs_f64() / once.as_secs_f64()) as usize;
        fits.clamp(self.min_samples, self.max_samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn num_iterations_clamps_the_budget_quotient_to_the_sample_bounds() {
        let budget = SampleBudget::new(Duration::from_millis(50), 2, 30);
        let instant_call = budget.num_iterations(Duration::ZERO);
        let mid_range_call = budget.num_iterations(Duration::from_millis(5));
        let over_budget_call = budget.num_iterations(Duration::from_millis(100));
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
