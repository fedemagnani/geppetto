use fancy_regex::Regex;

use crate::tokenizer::TokenizerError;

/// The original OpenAI GPT-2 split pattern. llama.cpp's copy
/// (`src/llama-vocab.cpp`, `LLAMA_VOCAB_PRE_TYPE_GPT2`) drops the final
/// `\s+` branch because its splitter keeps unmatched gaps as pieces; with
/// match-based iteration the full pattern is the equivalent form.
pub const GPT2_SPLIT_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

pub struct Pretokenizer {
    regex: Regex,
}

impl Pretokenizer {
    pub fn gpt2() -> Result<Pretokenizer, TokenizerError> {
        Ok(Pretokenizer {
            regex: Regex::new(GPT2_SPLIT_PATTERN)?,
        })
    }

    /// Splits `text` into pre-tokens; the pattern's branches cover every char, so matches tile the whole string.
    pub fn split_iter<'t>(
        &self,
        text: &'t str,
    ) -> impl Iterator<Item = Result<&'t str, TokenizerError>> {
        let matches = self.regex.find_iter(text);
        matches.map(|found| {
            let piece = found?;
            Ok(piece.as_str())
        })
    }
}
