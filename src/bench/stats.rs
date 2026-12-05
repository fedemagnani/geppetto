//! Order statistics over a sample set.
//!
//! The median is the headline everywhere rather than the mean: benchmark noise
//! on a laptop is one-sided (something else steals a core, never gives one
//! back), so the mean chases outliers the median ignores.

/// A sorted sample set. Construction sorts once; every query is then a lookup.
#[derive(Debug, Clone)]
pub struct Samples {
    sorted: Vec<f64>,
}

impl Samples {
    /// Panics if `values` is empty: a statistic over no samples is a bug in
    /// the caller, not a value to propagate.
    pub fn new(mut values: Vec<f64>) -> Samples {
        assert!(!values.is_empty(), "statistics over an empty sample set");
        values.sort_by(f64::total_cmp);
        Samples { sorted: values }
    }

    pub fn len(&self) -> usize {
        self.sorted.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty()
    }

    /// Linearly interpolated percentile, `q` in `[0, 1]`. Interpolating rather
    /// than picking a nearest rank matters at the sample counts we use: with
    /// 10 samples, nearest-rank p10 and p90 would just be the min and max.
    pub fn percentile(&self, q: f64) -> f64 {
        debug_assert!((0.0..=1.0).contains(&q), "percentile out of range: {q}");
        let n = self.sorted.len();
        if n == 1 {
            return self.sorted[0];
        }
        let pos = q * (n - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        if lo == hi {
            return self.sorted[lo];
        }
        let frac = pos - lo as f64;
        self.sorted[lo] * (1.0 - frac) + self.sorted[hi] * frac
    }

    pub fn median(&self) -> f64 {
        self.percentile(0.5)
    }

    /// Median absolute deviation: the median of the distances from the median.
    /// Reported instead of the standard deviation because it is not inflated
    /// by the single slow run a scheduler hiccup produces.
    pub fn mad(&self) -> f64 {
        let median = self.median();
        let deviations = self.sorted.iter().map(|v| (v - median).abs()).collect();
        Samples::new(deviations).median()
    }

    /// MAD as a fraction of the median, the spread figure worth eyeballing:
    /// anything above a few percent means the machine was not quiet.
    pub fn relative_spread(&self) -> f64 {
        let median = self.median();
        if median == 0.0 {
            return 0.0;
        }
        self.mad() / median
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate_between_ranks_of_the_sorted_samples() {
        let shuffled_zero_to_ten = vec![7.0, 2.0, 10.0, 0.0, 5.0, 9.0, 1.0, 4.0, 8.0, 3.0, 6.0];
        let samples = Samples::new(shuffled_zero_to_ten);
        for q in [0.0, 0.1, 0.25, 0.5, 0.9, 1.0] {
            let percentile = samples.percentile(q);
            let expected = 10.0 * q;
            assert!(
                close(percentile, expected),
                "p{q} of 0..=10 is {percentile}, expected {expected}: percentiles must interpolate over sorted samples"
            );
        }
    }

    #[test]
    fn mad_ignores_a_lone_outlier() {
        let clean = Samples::new(vec![10.0, 10.0, 10.0, 11.0, 9.0]);
        let spiked = Samples::new(vec![10.0, 10.0, 10.0, 11.0, 1000.0]);
        let clean_median = clean.median();
        let spiked_median = spiked.median();
        let spiked_mad = spiked.mad();
        assert!(
            close(clean_median, spiked_median),
            "median moved from {clean_median} to {spiked_median}: a single slow run must not shift it"
        );
        assert!(
            spiked_mad <= 1.0,
            "mad was {spiked_mad}: a single slow run must not inflate it"
        );
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }
}
