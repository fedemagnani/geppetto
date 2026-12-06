use std::collections::HashMap;

use super::text_token_id_bmap::TextTokenIdBmap;
use crate::tokenizer::{TokenId, TokenizerError};

/// Pair the token `left` with the token `right` immediately following it, order-sensitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenPair {
    pub left: TokenId,
    pub right: TokenId,
}

impl TokenPair {
    pub const fn new(left: TokenId, right: TokenId) -> TokenPair {
        TokenPair { left, right }
    }
}

/// Map each learned [`TokenPair`] to its BPE [`Merge`] rule, all symbols being vocab ids.
#[derive(Debug, Default)]
pub struct BPEMergeTable(HashMap<TokenPair, Merge>);

impl BPEMergeTable {
    /// Build the merge table from `"left right"` merge lines, ranked by position and resolved to vocab ids.
    pub fn from_merges(
        merges: &[String],
        token_table: &TextTokenIdBmap,
    ) -> Result<BPEMergeTable, TokenizerError> {
        let mut table = BPEMergeTable::with_capacity(merges.len());
        for (index, merge) in merges.iter().enumerate() {
            let split = merge.split_once(' ');
            let split = split.filter(|(left, right)| {
                let has_left = !left.is_empty();
                let has_right = !right.is_empty();
                let has_single_space = !right.contains(' ');
                has_left && has_right && has_single_space
            });
            let Some((left, right)) = split else {
                return Err(TokenizerError::BadMerge {
                    index,
                    merge: merge.clone(),
                });
            };
            let concat = [left, right].concat();
            let left_id = token_table.id(left);
            let right_id = token_table.id(right);
            let merged_id = token_table.id(&concat);
            let (Some(left_id), Some(right_id), Some(merged_id)) = (left_id, right_id, merged_id)
            else {
                return Err(TokenizerError::MergeNotInVocab {
                    index,
                    merge: merge.clone(),
                });
            };
            let pair = TokenPair::new(left_id, right_id);
            let rule = Merge {
                rank: index as u32,
                merged: merged_id,
            };
            table.insert_if_absent(pair, rule);
        }
        Ok(table)
    }

    fn with_capacity(n: usize) -> BPEMergeTable {
        BPEMergeTable(HashMap::with_capacity(n))
    }

    /// Insert `merge` for `pair` only if absent, so the lowest rank wins.
    fn insert_if_absent(&mut self, pair: TokenPair, merge: Merge) {
        self.0.entry(pair).or_insert(merge);
    }

    /// Apply BPE in place on `symbols[tail_start..]`, fusing pair `argmin_i (rank_i, i)` until none is learned.
    pub fn apply_bpe(&self, symbols: &mut Vec<TokenId>, tail_start: usize) {
        while symbols.len() > tail_start + 1 {
            let lowest_rank_merge = symbols[tail_start..]
                .windows(2)
                .enumerate()
                .filter_map(|(offset, window)| {
                    let pair = TokenPair::new(window[0], window[1]);
                    self.get(pair).map(|merge| (merge, offset))
                })
                .min_by_key(|(merge, offset)| (merge.rank, *offset));

            let Some((merge, offset)) = lowest_rank_merge else {
                break;
            };
            symbols[tail_start + offset] = merge.merged;
            symbols.remove(tail_start + offset + 1);
        }
    }

    /// Get the merge rule learned for `pair`, if any.
    pub fn get(&self, pair: TokenPair) -> Option<Merge> {
        self.0.get(&pair).copied()
    }
}

/// Merge a [`TokenPair`] key into the vocab id `merged`, with priority `rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Merge {
    /// Position in the merges list, lower merging first; a priority, not a token id.
    pub rank: u32,
    pub merged: TokenId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::TokenizerError;

    // ids: l=0 o=1 w=2 e=3 r=4 s=9; lo=5 low=6 er=7 lower=8
    const LOWER: &[((u32, u32), u32)] = &[((0, 1), 5), ((5, 2), 6), ((3, 4), 7), ((6, 7), 8)];

    #[test]
    fn apply_bpe_merges_lowest_rank_first_then_leftmost() {
        let lower_merges = table(LOWER);
        let lower = apply(vec![0, 1, 2, 3, 4], &lower_merges);
        assert_eq!(
            lower,
            vec![8],
            "merges must apply in rank order until no pair is learned"
        );
        let lowers = apply(vec![0, 1, 2, 3, 4, 9], &lower_merges);
        assert_eq!(
            lowers,
            vec![8, 9],
            "symbols without a learned pair must pass through"
        );

        let self_merge = table(&[((0, 0), 1)]);
        let triple_merged = apply(vec![0, 0, 0], &self_merge);
        assert_eq!(
            triple_merged,
            vec![1, 0],
            "rank ties must merge the leftmost pair first"
        );
    }

    #[test]
    fn merging_from_an_offset_leaves_the_prefix_alone() {
        let merges = table(&[((0, 1), 2)]);
        let mut symbols = vec![0, 1, 0, 1];
        merges.apply_bpe(&mut symbols, 2);
        assert_eq!(
            symbols,
            vec![0, 1, 2],
            "symbols before `tail_start` must never merge"
        );
    }

    #[test]
    fn from_merges_resolves_every_merge_to_vocab_ids() {
        let tokens = strings(&["a", "b", "ab", "abb"]);
        let vocab = TextTokenIdBmap::new(tokens).unwrap();

        let merge_lines = strings(&["a b", "ab b", "a b"]);
        let merges = BPEMergeTable::from_merges(&merge_lines, &vocab).unwrap();
        let a_b = TokenPair::new(0, 1);
        let a_b_merge = merges.get(a_b);
        assert_eq!(
            a_b_merge,
            Some(Merge { rank: 0, merged: 2 }),
            "a merge line must map its id pair to the concatenation id, first rank winning"
        );
        let ab_b = TokenPair::new(2, 1);
        let ab_b_merge = merges.get(ab_b);
        assert_eq!(
            ab_b_merge,
            Some(Merge { rank: 1, merged: 3 }),
            "a merge's rank must be its line index"
        );

        let unknown_merge_lines = strings(&["b b"]);
        let not_in_vocab = BPEMergeTable::from_merges(&unknown_merge_lines, &vocab);
        let is_rejected = matches!(
            not_in_vocab,
            Err(TokenizerError::MergeNotInVocab { index: 0, .. })
        );
        assert!(
            is_rejected,
            "a merge whose concatenation is not a vocab token must be rejected"
        );
    }

    fn table(merges: &[((u32, u32), u32)]) -> BPEMergeTable {
        let mut table = BPEMergeTable::with_capacity(merges.len());
        for (rank, &((left, right), merged)) in merges.iter().enumerate() {
            let pair = TokenPair::new(left, right);
            let rule = Merge {
                rank: rank as u32,
                merged,
            };
            table.insert_if_absent(pair, rule);
        }
        table
    }

    fn apply(mut symbols: Vec<u32>, merges: &BPEMergeTable) -> Vec<u32> {
        merges.apply_bpe(&mut symbols, 0);
        symbols
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| item.to_string()).collect()
    }
}
