//! Time every bench measurement through one primitive.

use std::time::{Duration, Instant};

use crate::bench::{SampleBudget, Samples};

/// Measure a timed call on demand, the one place bench code reads a clock.
pub struct TimedCall<F: FnMut()> {
    call: F,
}

impl<F: FnMut()> TimedCall<F> {
    pub fn new(call: F) -> TimedCall<F> {
        TimedCall { call }
    }

    /// Measure the wall-clock duration of one call.
    pub fn measure(&mut self) -> Duration {
        let started = Instant::now();
        (self.call)();
        started.elapsed()
    }

    /// Sample the call as often as `budget` allows, the calibration run doubling as warmup.
    pub fn sample(&mut self, budget: SampleBudget) -> Samples {
        let calibration_duration = self.measure();
        let num_iterations = budget.num_iterations(calibration_duration);
        let times = (0..num_iterations)
            .map(|_iteration| self.measure().as_secs_f64())
            .collect();
        Samples::new(times)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measure_brackets_the_whole_call() {
        let nap = Duration::from_millis(5);
        let mut timed = TimedCall::new(|| std::thread::sleep(nap));
        let measured = timed.measure();
        assert!(
            measured >= nap,
            "measured {measured:?} < {nap:?}: the clock must be read before and after the call"
        );
    }
}
