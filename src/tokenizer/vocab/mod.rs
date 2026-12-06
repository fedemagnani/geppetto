mod bpe;
mod byte_char_bmap;
mod byte_to_token_id;
mod text_token_id_bmap;
mod token_id_to_bytes;

pub use byte_char_bmap::ByteCharBmap;
pub use text_token_id_bmap::TextTokenIdBmap;

use self::bpe::BPEMergeTable;
use self::byte_to_token_id::ByteToTokenId;
use self::token_id_to_bytes::TokenIdToBytes;
use crate::gguf::GgufFile;
use crate::tokenizer::{TokenId, TokenizerError};

/// Hold the GPT-2 vocab tables, built and validated once so encode/decode lookups never fail on the alphabet.
pub struct Vocab {
    bpe_merge_table: BPEMergeTable,
    /// text <--> token_id
    text_tokenid_bmap: TextTokenIdBmap,
    /// byte --> token_id
    byte_to_tokenid: ByteToTokenId,
    /// token_id --> bytes
    tokenid_to_bytes: TokenIdToBytes,
    bos: TokenId,
    eos: TokenId,
}

impl Vocab {
    pub const MODEL_KEY: &'static str = "tokenizer.ggml.model";
    pub const MODEL_VALUE: &'static str = "gpt2";
    pub const MODEL_VALUE_PRE: &'static str = "gpt-2";

    pub const PRE_KEY: &'static str = "tokenizer.ggml.pre";
    pub const TOKENS_KEY: &'static str = "tokenizer.ggml.tokens";
    pub const MERGES_KEY: &'static str = "tokenizer.ggml.merges";
    pub const BOS_KEY: &'static str = "tokenizer.ggml.bos_token_id";
    pub const EOS_KEY: &'static str = "tokenizer.ggml.eos_token_id";

    /// Build the vocab from `tokens` and `merges`, validating every derived table and `bos`/`eos`.
    pub fn new(
        tokens: Vec<String>,
        merges: &[String],
        bos: TokenId,
        eos: TokenId,
    ) -> Result<Vocab, TokenizerError> {
        let text_tokenid_bmap = TextTokenIdBmap::new(tokens)?;
        let byte_char_bmap = ByteCharBmap::new();
        let byte_to_tokenid = ByteToTokenId::new(&text_tokenid_bmap, &byte_char_bmap)?;
        let tokenid_to_bytes = TokenIdToBytes::new(&text_tokenid_bmap, &byte_char_bmap)?;
        let bpe_merge_table = BPEMergeTable::from_merges(merges, &text_tokenid_bmap)?;

        let n_tokens = text_tokenid_bmap.len();
        for id in [bos, eos] {
            let is_out_of_range = id as usize >= n_tokens;
            if is_out_of_range {
                return Err(TokenizerError::IdOutOfRange { id, n_tokens });
            }
        }

        Ok(Vocab {
            text_tokenid_bmap,
            bpe_merge_table,
            byte_to_tokenid,
            tokenid_to_bytes,
            bos,
            eos,
        })
    }

    pub fn from_gguf(file: &GgufFile) -> Result<Vocab, TokenizerError> {
        let metadata = file.metadata();
        let model = metadata.get_str(Self::MODEL_KEY)?;
        if model != Self::MODEL_VALUE {
            return Err(TokenizerError::UnsupportedModel(model.into()));
        }
        let pretokenizer = metadata.get(Self::PRE_KEY).and_then(|value| value.as_str());
        if let Some(pre) = pretokenizer
            && pre != Self::MODEL_VALUE_PRE
        {
            return Err(TokenizerError::UnsupportedPretokenizer(pre.into()));
        }
        let tokens = metadata.get_arr_str(Self::TOKENS_KEY)?;
        let tokens = tokens.to_vec();
        let merges = metadata.get_arr_str(Self::MERGES_KEY)?;
        let bos = metadata.get_u32(Self::BOS_KEY)?;
        let eos = metadata.get_u32(Self::EOS_KEY)?;
        Self::new(tokens, merges, bos, eos)
    }

    /// Map `byte` to the id of its single-character token, infallible by construction.
    pub const fn byte_to_id(&self, byte: u8) -> TokenId {
        self.byte_to_tokenid.get(byte)
    }

    /// Apply BPE merges in place on `symbols[tail_start..]`.
    pub fn apply_bpe_merges(&self, symbols: &mut Vec<TokenId>, tail_start: usize) {
        self.bpe_merge_table.apply_bpe(symbols, tail_start);
    }

    /// Map `id` to its raw bytes, `None` if out of range.
    pub fn id_to_bytes(&self, id: TokenId) -> Option<&[u8]> {
        self.tokenid_to_bytes.get(id)
    }

    /// Map `id` to its mapped-space token text.
    pub fn id_to_text(&self, id: TokenId) -> Option<&str> {
        self.text_tokenid_bmap.token(id)
    }

    pub fn n_tokens(&self) -> usize {
        self.text_tokenid_bmap.len()
    }

    pub const fn bos(&self) -> TokenId {
        self.bos
    }

    pub const fn eos(&self) -> TokenId {
        self.eos
    }
}
