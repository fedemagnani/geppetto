//! The timing primitive every bench measurement goes through.

use std::time::{Duration, Instant};

use crate::bench::{SampleBudget, Samples};

/// A closure captured once, measured on demand: [`measure`] runs it and
/// returns how long it took. The one place bench code touches a clock --
/// calibration ([`SampleBudget`]) and sampling loops share an instance, so
/// a bench author never hand-rolls `Instant` pairs or forgets which side of
/// the call to read the clock on.
///
/// Setup that should not be timed (buffer allocation, weight packing)
/// belongs outside the closure, in whatever constructed it.
///
/// [`measure`]: TimedCall::measure
/// [`SampleBudget`]: crate::bench::SampleBudget
pub struct TimedCall<F: FnMut()> {
    call: F,
}

impl<F: FnMut()> TimedCall<F> {
    pub fn new(call: F) -> TimedCall<F> {
        TimedCall { call }
    }

    /// Runs the call once and returns its wall-clock duration.
    pub fn measure(&mut self) -> Duration {
        let start = Instant::now();
        (self.call)();
        start.elapsed()
    }

    /// Samples the call as often as `budget` allows; the calibration run doubles as the warmup.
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
