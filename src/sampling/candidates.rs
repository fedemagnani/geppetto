use std::num::NonZeroUsize;

use crate::sampling::SamplingError;
use crate::tokenizer::TokenId;

/// Pair a candidate token id with its (possibly rescaled) logit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub id: TokenId,
    pub logit: f32,
}

/// Narrows a reused set of candidates, mirroring llama.cpp's `llama_token_data_array`.
#[derive(Debug, Default)]
pub struct Candidates {
    entries: Vec<Candidate>,
}

impl Candidates {
    pub fn new() -> Candidates {
        Candidates::default()
    }

    /// Refills from one row of logits, one candidate per vocab entry, reusing the allocation.
    pub fn reset_from_logits(&mut self, logits: &[f32]) -> Result<(), SamplingError> {
        validate_logits(logits)?;
        self.entries.clear();
        let candidates = logits.iter().enumerate().map(|(index, &logit)| Candidate {
            id: index as TokenId,
            logit,
        });
        self.entries.extend(candidates);
        Ok(())
    }

    /// Divides every logit by a positive `temperature`, which preserves their order.
    pub fn divide_logits(&mut self, temperature: f32) {
        for entry in &mut self.entries {
            entry.logit /= temperature;
        }
    }

    /// Keeps the `k` highest-logit candidates, leaving the order untouched when all fit.
    pub fn keep_top_k(&mut self, k: NonZeroUsize) {
        let is_k_below_len = k.get() < self.entries.len();
        if is_k_below_len {
            self.sort_desc();
            self.truncate(k);
        }
    }

    /// Sorts by descending logit, breaking ties by ascending id.
    pub fn sort_desc(&mut self) {
        self.entries.sort_unstable_by(|a, b| {
            let by_logit_desc = b.logit.total_cmp(&a.logit);
            let by_id_asc = a.id.cmp(&b.id);
            by_logit_desc.then(by_id_asc)
        });
    }

    /// Keeps the first `n` candidates.
    pub fn truncate(&mut self, n: NonZeroUsize) {
        self.entries.truncate(n.get());
    }

    /// Write into `probs` the softmax `p_i = exp(l_i - max) / Σ exp(l_j - max)`, uniform when no logit is finite.
    pub fn softmax(&self, probs: &mut Vec<f32>) {
        let max_logit = self
            .entries
            .iter()
            .fold(f32::NEG_INFINITY, |acc, entry| acc.max(entry.logit));
        probs.clear();
        let is_max_finite = max_logit.is_finite();
        if is_max_finite {
            let unnormalized = self
                .entries
                .iter()
                .map(|entry| (entry.logit - max_logit).exp());
            probs.extend(unnormalized);
        } else {
            probs.resize(self.entries.len(), 1.0);
        }
        let sum: f64 = probs.iter().map(|&p| f64::from(p)).sum();
        let inv_sum = 1.0 / sum;
        for p in probs.iter_mut() {
            *p = (f64::from(*p) * inv_sum) as f32;
        }
    }

    /// Draw `argmin_i { Σ_{j<=i} p_j > r }` over entry-aligned `probs`, else `argmax_i p_i` when rounding falls short.
    pub fn draw(&self, probs: &[f32], r: f64) -> Option<TokenId> {
        let mut argmax_index = 0;
        let mut cumulative = 0.0f64;
        for (index, &p) in probs.iter().enumerate() {
            cumulative += f64::from(p);
            if cumulative > r {
                return Some(self.entries[index].id);
            }
            if p > probs[argmax_index] {
                argmax_index = index;
            }
        }
        let argmax_candidate = self.entries.get(argmax_index)?;
        Some(argmax_candidate.id)
    }

    pub fn entries(&self) -> &[Candidate] {
        &self.entries
    }
}

/// Rejects an empty row and any NaN logit, which would poison every comparison downstream.
pub(super) fn validate_logits(logits: &[f32]) -> Result<(), SamplingError> {
    if logits.is_empty() {
        return Err(SamplingError::EmptyLogits);
    }
    let nan_index = logits.iter().position(|logit| logit.is_nan());
    if let Some(index) = nan_index {
        return Err(SamplingError::NaNLogit { index });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draw_inverts_the_cumulative_distribution() {
        let live_at_1_and_3 = candidates(&[f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY, 0.0]);
        let mut probs = Vec::new();
        live_at_1_and_3.softmax(&mut probs);
        for (r, expected) in [(0.0, 1), (0.49, 1), (0.5, 3), (0.999, 3)] {
            let drawn = live_at_1_and_3.draw(&probs, r);
            assert_eq!(
                drawn,
                Some(expected),
                "r = {r} over p = {probs:?}: the first candidate whose cumulative mass exceeds r wins, so a zero-probability one never does"
            );
        }
    }

    #[test]
    fn sort_is_descending_with_ties_by_id() {
        let mut tied = candidates(&[1.0, 3.0, 3.0, 2.0]);
        tied.sort_desc();
        let sorted_ids: Vec<TokenId> = tied.entries().iter().map(|entry| entry.id).collect();
        assert_eq!(
            sorted_ids,
            vec![1, 2, 3, 0],
            "candidates sort by descending logit, ties by ascending id"
        );
    }

    #[test]
    fn softmax_normalizes_and_is_shift_invariant() {
        let mut probs = Vec::new();
        let mut shifted_probs = Vec::new();
        candidates(&[1.0, 2.0, 3.0]).softmax(&mut probs);
        candidates(&[1001.0, 1002.0, 1003.0]).softmax(&mut shifted_probs);

        let sum: f32 = probs.iter().sum();
        let is_normalized = (sum - 1.0).abs() < 1e-6;
        assert!(is_normalized, "probabilities must sum to 1, got {sum}");
        for (p, shifted_p) in probs.iter().zip(&shifted_probs) {
            let is_shift_invariant = (p - shifted_p).abs() < 1e-6;
            assert!(
                is_shift_invariant,
                "softmax must ignore a common logit shift, even where exp(1000) overflows f32: {p} vs {shifted_p}"
            );
        }
    }

    #[test]
    fn softmax_treats_an_all_neg_inf_set_as_uniform() {
        let mut probs = Vec::new();
        candidates(&[f32::NEG_INFINITY, f32::NEG_INFINITY]).softmax(&mut probs);
        assert_eq!(
            probs,
            vec![0.5, 0.5],
            "with no finite logit the distribution falls back to uniform instead of NaN"
        );
    }

    fn candidates(logits: &[f32]) -> Candidates {
        let mut filled = Candidates::new();
        filled.reset_from_logits(logits).expect("valid logits");
        filled
    }
}
