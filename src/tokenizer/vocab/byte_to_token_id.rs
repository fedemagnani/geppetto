use super::byte_char_bmap::ByteCharBmap;
use super::text_token_id_bmap::TextTokenIdBmap;
use crate::tokenizer::{TokenId, TokenizerError};

/// Map each raw byte to its single-char token id, validated at build so [`Self::get`] is infallible.
pub struct ByteToTokenId([TokenId; 256]);

impl ByteToTokenId {
    pub fn new(
        token_table: &TextTokenIdBmap,
        byte_map: &ByteCharBmap,
    ) -> Result<ByteToTokenId, TokenizerError> {
        let mut byte_token_ids = [0; 256];
        let mut utf8_buf = [0u8; 4];
        for (byte_index, slot) in byte_token_ids.iter_mut().enumerate() {
            let byte = byte_index as u8;
            let mapped = byte_map.byte_to_char(byte);
            let token = mapped.encode_utf8(&mut utf8_buf);
            let Some(id) = token_table.id(token) else {
                let token = token.into();
                return Err(TokenizerError::ByteNotInVocab { byte, token });
            };
            *slot = id;
        }
        Ok(ByteToTokenId(byte_token_ids))
    }

    /// Get the token id of `byte`'s single-character token.
    pub const fn get(&self, byte: u8) -> TokenId {
        self.0[byte as usize]
    }
}
