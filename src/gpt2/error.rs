use crate::gguf::GgufError;
use crate::tensor::TensorError;

/// Enumerates the failures of loading or running the GPT-2 model.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Gguf(#[from] GgufError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error("unsupported architecture '{0}', expected 'gpt2'")]
    UnsupportedArch(String),
    #[error("invalid hyperparameters: {0}")]
    InvalidHParams(String),
    #[error(
        "tensor '{name}' has shape [{got_rows}, {got_cols}], expected [{want_rows}, {want_cols}]"
    )]
    ShapeMismatch {
        name: String,
        got_rows: usize,
        got_cols: usize,
        want_rows: usize,
        want_cols: usize,
    },
    #[error("token id {token} is out of range for a vocab of {n_vocab}")]
    TokenOutOfRange { token: u32, n_vocab: usize },
    #[error("context overflow: {n_past} cached + {n_new} new exceeds n_ctx {n_ctx}")]
    ContextOverflow {
        n_past: usize,
        n_new: usize,
        n_ctx: usize,
    },
}
