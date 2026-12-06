use crate::tensor::DType;

/// Enumerates the failures of binding raw bytes as a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TensorError {
    #[error("{dtype} tensor of {n_elements} elements needs {expected} bytes but got {got}")]
    ByteCountMismatch {
        dtype: DType,
        n_elements: usize,
        expected: usize,
        got: usize,
    },
}
