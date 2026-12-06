//! Compute order statistics over a sample set.

/// Hold samples sorted once at construction, so every statistic is a lookup.
#[derive(Debug, Clone)]
pub struct Samples {
    sorted: Vec<f64>,
}

impl Samples {
    /// Sort `values` into samples, panicking when empty.
    pub fn new(mut values: Vec<f64>) -> Samples {
        let has_values = !values.is_empty();
        assert!(has_values, "statistics over an empty sample set");
        values.sort_by(f64::total_cmp);
        Samples { sorted: values }
    }

    /// Interpolate the `q` percentile as `s[⌊rank⌋] * (1 - frac) + s[⌈rank⌉] * frac` at `rank = q * (n - 1)`.
    pub fn percentile(&self, q: f64) -> f64 {
        let is_unit_q = (0.0..=1.0).contains(&q);
        debug_assert!(is_unit_q, "percentile out of range: {q}");
        let n = self.sorted.len();
        let rank = q * (n - 1) as f64;
        let rank_below = rank.floor() as usize;
        let rank_above = rank.ceil() as usize;
        let is_exact_rank = rank_below == rank_above;
        if is_exact_rank {
            return self.sorted[rank_below];
        }
        let frac = rank - rank_below as f64;
        self.sorted[rank_below] * (1.0 - frac) + self.sorted[rank_above] * frac
    }

    pub fn median(&self) -> f64 {
        self.percentile(0.5)
    }

    /// Compute the median absolute deviation `MAD = median_i |x_i - median|`.
    pub fn mad(&self) -> f64 {
        let median = self.median();
        let deviations = self
            .sorted
            .iter()
            .map(|value| (value - median).abs())
            .collect();
        Samples::new(deviations).median()
    }

    /// Measure the relative spread `MAD / median`, `0` for a zero median.
    pub fn relative_spread(&self) -> f64 {
        let median = self.median();
        let is_zero_median = median == 0.0;
        if is_zero_median {
            return 0.0;
        }
        self.mad() / median
    }

    pub fn len(&self) -> usize {
        self.sorted.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty()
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
            let is_interpolated = are_close(percentile, expected);
            assert!(
                is_interpolated,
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
        let is_median_unmoved = are_close(clean_median, spiked_median);
        assert!(
            is_median_unmoved,
            "median moved from {clean_median} to {spiked_median}: a single slow run must not shift it"
        );
        assert!(
            spiked_mad <= 1.0,
            "mad was {spiked_mad}: a single slow run must not inflate it"
        );
    }

    fn are_close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }
}
