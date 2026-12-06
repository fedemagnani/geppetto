//! Reads the GGUF container format (versions 2 and 3, little-endian).

mod error;
mod reader;
mod tensor_info;
mod value;

#[cfg(test)]
pub(crate) mod test;

pub use error::GgufError;
pub use reader::{GgufFile, MetadataTable, Table};
pub use tensor_info::TensorInfo;
pub(crate) use tensor_info::{MAX_DIMS, MAX_NAME_LEN};
pub use value::{ArrayValue, Value, ValueType};

pub(crate) const MAGIC: [u8; 4] = *b"GGUF";

/// Caps array lengths, mirroring `GGUF_MAX_ARRAY_ELEMENTS`.
pub(crate) const MAX_ARRAY_ELEMENTS: u64 = 1 << 30;
