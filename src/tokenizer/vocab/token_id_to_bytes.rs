use super::byte_char_bmap::ByteCharBmap;
use super::text_token_id_bmap::TextTokenIdBmap;
use crate::tokenizer::{TokenId, TokenizerError};

/// Map each token id to its raw bytes in one flat arena, validated so [`Self::get`] never fails in range.
pub struct TokenIdToBytes {
    bytes: Box<[u8]>,
    /// `n_tokens + 1` offsets: token `id` occupies `bytes[offsets[id]..offsets[id + 1]]`.
    offsets: Box<[usize]>,
}

impl TokenIdToBytes {
    pub fn new(
        token_table: &TextTokenIdBmap,
        byte_map: &ByteCharBmap,
    ) -> Result<TokenIdToBytes, TokenizerError> {
        let n_tokens = token_table.len();
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(n_tokens + 1);
        offsets.push(0);
        for id in 0..n_tokens as TokenId {
            let token = token_table.token(id).expect("id < len");
            for ch in token.chars() {
                let Some(byte) = byte_map.char_to_byte(ch) else {
                    return Err(TokenizerError::UnmappableChar { id, ch });
                };
                bytes.push(byte);
            }
            offsets.push(bytes.len());
        }
        let bytes = bytes.into_boxed_slice();
        let offsets = offsets.into_boxed_slice();
        Ok(TokenIdToBytes { bytes, offsets })
    }

    /// Get the raw bytes of `id`, `None` if out of range.
    pub fn get(&self, id: TokenId) -> Option<&[u8]> {
        let start = *self.offsets.get(id as usize)?;
        let end = self.offsets[id as usize + 1];
        Some(&self.bytes[start..end])
    }

    /// Counts the mapped tokens, one fewer than the offsets.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }
}
