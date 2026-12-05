use std::num::NonZeroUsize;

use crate::sampling::Candidates;

/// Keeps the shortest leading run of candidates whose probabilities reach `p`.
#[derive(Debug)]
pub struct TopP {
    p: f32,
    min_keep: NonZeroUsize,
}

impl TopP {
    pub const fn new(p: f32, min_keep: NonZeroUsize) -> TopP {
        TopP { p, min_keep }
    }

    /// Mirrors `llama_sampler_top_p_apply`; `probs` is scratch.
    // kept_len = max(min_keep, 1 + argmin_i { Σ_{j<=i} p_j >= p })
    pub fn apply(&self, candidates: &mut Candidates, probs: &mut Vec<f32>) {
        candidates.sort_desc();
        candidates.softmax(probs);

        let mut cumulative = 0.0f32;
        let reached_p_index = probs.iter().position(|&p| {
            cumulative += p;
            cumulative >= self.p
        });
        let Some(reached_p_index) = reached_p_index else {
            return;
        };
        let reached_p_len = NonZeroUsize::MIN.saturating_add(reached_p_index);
        let kept_len = reached_p_len.max(self.min_keep);
        candidates.truncate(kept_len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::TokenId;

    #[test]
    fn keeps_the_shortest_most_probable_prefix_reaching_p() {
        // sorted: 0.5 (id 1), 0.25 (id 3), 0.15, 0.1 -> cumulative 0.5, 0.75
        let mut c = candidates_with_probs(&[0.15, 0.5, 0.1, 0.25]);
        top_p(0.7, 1).apply(&mut c, &mut Vec::new());
        let surviving_ids: Vec<TokenId> = c.entries().iter().map(|e| e.id).collect();
        assert_eq!(
            surviving_ids,
            vec![1, 3],
            "top-p keeps the most probable candidates until their mass reaches p"
        );
    }

    #[test]
    fn min_keep_is_a_floor_on_the_survivors() {
        let mut c = candidates_with_probs(&[0.9, 0.05, 0.05]);
        top_p(0.8, 3).apply(&mut c, &mut Vec::new());
        let n_survivors = c.entries().len();
        assert_eq!(
            n_survivors, 3,
            "top-p must never leave fewer than min_keep candidates"
        );
    }

    fn top_p(p: f32, min_keep: usize) -> TopP {
        let min_keep = NonZeroUsize::new(min_keep).expect("min_keep >= 1");
        TopP::new(p, min_keep)
    }

    /// Logits that are log-probabilities, so softmax reproduces `probs`.
    fn candidates_with_probs(probs: &[f32]) -> Candidates {
        let logits: Vec<f32> = probs.iter().map(|p| p.ln()).collect();
        let mut c = Candidates::new();
        c.reset_from_logits(&logits).expect("valid logits");
        c
    }
}
