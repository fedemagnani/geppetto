use std::collections::HashMap;

use crate::tokenizer::{TokenId, TokenizerError};

/// Map token text to its id and back, rejecting duplicates so both directions agree.
pub struct TextTokenIdBmap {
    text_tokens: Vec<String>,
    token_ids: HashMap<String, TokenId>,
}

impl TextTokenIdBmap {
    pub fn new(tokens: Vec<String>) -> Result<TextTokenIdBmap, TokenizerError> {
        let mut token_ids = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            let owned_token = token.clone();
            let previous_id = token_ids.insert(owned_token, id as TokenId);
            let is_duplicate = previous_id.is_some();
            if is_duplicate {
                let duplicate = token.clone();
                return Err(TokenizerError::DuplicateToken(duplicate));
            }
        }
        Ok(TextTokenIdBmap {
            text_tokens: tokens,
            token_ids,
        })
    }

    /// Get the token text of `id`.
    pub fn token(&self, id: TokenId) -> Option<&str> {
        self.text_tokens.get(id as usize).map(String::as_str)
    }

    /// Get the id of the token `text`.
    pub fn id(&self, text: &str) -> Option<TokenId> {
        self.token_ids.get(text).copied()
    }

    pub fn len(&self) -> usize {
        self.text_tokens.len()
    }
}
