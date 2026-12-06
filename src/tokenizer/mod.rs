//! Tokenize text with GPT-2's byte-level BPE, mirroring the gpt2 paths of llama.cpp.

mod error;
mod pretokenizer;
mod vocab;

#[cfg(test)]
mod tests;

pub use error::TokenizerError;
pub use pretokenizer::Pretokenizer;
pub use vocab::Vocab;

use crate::gguf::GgufFile;

/// Identify a vocab token by its position in the vocab list.
pub type TokenId = u32;

/// Tokenizer: owns the vocab and pretokenizer, hides BPE merging, exposes lossless encode/decode.
pub struct Tokenizer {
    vocab: Vocab,
    pretokenizer: Pretokenizer,
}

impl Tokenizer {
    pub fn new(vocab: Vocab) -> Result<Tokenizer, TokenizerError> {
        let pretokenizer = Pretokenizer::gpt2()?;
        Ok(Tokenizer {
            vocab,
            pretokenizer,
        })
    }

    pub fn from_gguf(file: &GgufFile) -> Result<Tokenizer, TokenizerError> {
        let vocab = Vocab::from_gguf(file)?;
        Self::new(vocab)
    }

    /// Encode `text` into token ids, adding no BOS/EOS and no special tokens, as llama.cpp's gpt2.
    pub fn encode(&self, text: &str) -> Result<Vec<TokenId>, TokenizerError> {
        let mut ids = Vec::new();
        self.encode_into(text, &mut ids)?;
        Ok(ids)
    }

    /// Encode `text` by appending its token ids to `out`, without clearing it.
    #[hotpath::measure]
    pub fn encode_into(&self, text: &str, out: &mut Vec<TokenId>) -> Result<(), TokenizerError> {
        for piece in self.pretokenizer.split_iter(text) {
            let piece = piece?;
            let tail_start = out.len();
            let piece_ids = piece.as_bytes().iter().map(|&b| self.vocab.byte_to_id(b));
            out.extend(piece_ids);
            self.vocab.apply_bpe_merges(out, tail_start);
        }
        Ok(())
    }

    /// Decode `ids` into a string, replacing invalid UTF-8 with U+FFFD.
    pub fn decode_lossy(&self, ids: &[TokenId]) -> Result<String, TokenizerError> {
        let decoded = self.decode(ids)?;
        let lossy_text = String::from_utf8_lossy(&decoded);
        Ok(lossy_text.into_owned())
    }

    /// Decode `ids` into the raw bytes they stand for, which may split a multi-byte char.
    pub fn decode(&self, ids: &[TokenId]) -> Result<Vec<u8>, TokenizerError> {
        let mut bytes = Vec::new();
        self.decode_into(ids, &mut bytes)?;
        Ok(bytes)
    }

    /// Decode `ids` by appending their bytes to `out`, without clearing it.
    pub fn decode_into(&self, ids: &[TokenId], out: &mut Vec<u8>) -> Result<(), TokenizerError> {
        for &id in ids {
            let bytes = self.vocab.id_to_bytes(id);
            let bytes = bytes.ok_or_else(|| {
                let n_tokens = self.vocab.n_tokens();
                TokenizerError::IdOutOfRange { id, n_tokens }
            })?;
            out.extend_from_slice(bytes);
        }
        Ok(())
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }
}
