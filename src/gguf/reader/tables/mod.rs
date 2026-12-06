//! Groups the two lookup tables of a GGUF file, both backed by [`Table`].

mod metadata_table;
mod table;

pub use metadata_table::MetadataTable;
pub use table::{DuplicateKey, Table};
