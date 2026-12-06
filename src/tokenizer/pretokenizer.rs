use fancy_regex::Regex;

use crate::tokenizer::TokenizerError;

/// Split text with OpenAI's full GPT-2 pattern, keeping the trailing `\s+` llama.cpp drops.
pub const GPT2_SPLIT_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Pretokenizer: owns the compiled split regex, exposes the pre-token pieces of a text.
pub struct Pretokenizer {
    regex: Regex,
}

impl Pretokenizer {
    pub fn gpt2() -> Result<Pretokenizer, TokenizerError> {
        let regex = Regex::new(GPT2_SPLIT_PATTERN)?;
        Ok(Pretokenizer { regex })
    }

    /// Split `text` into pre-tokens that tile the whole string.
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
