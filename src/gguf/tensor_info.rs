use crate::gguf::GgufError;
use crate::tensor::{DType, Shape};

/// Caps tensor dims, mirroring `GGML_MAX_DIMS`.
pub(crate) const MAX_DIMS: usize = 4;
/// Caps tensor name length (exclusive), mirroring `GGML_MAX_NAME`.
pub(crate) const MAX_NAME_LEN: usize = 64;

/// Describes one tensor-table entry, keeping the raw type id so unsupported types still parse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions as written in the file; `dims[0]` is the row length.
    pub dims: Vec<u64>,
    /// Raw ggml type id.
    pub type_id: u32,
    /// Offset from the start of the data section, a multiple of the alignment.
    pub offset: u64,
}

impl TensorInfo {
    /// Checks this tensor starts at `expected` and returns the end offset where the next one starts, `None` if unknown.
    pub fn end_offset(&self, expected: u64, alignment: u64) -> Result<Option<u64>, GgufError> {
        let is_misplaced = self.offset != expected;
        if is_misplaced {
            return Err(GgufError::BadTensorOffset {
                name: self.name.clone(),
                offset: self.offset,
                expected,
            });
        }
        let Some(nbytes) = self.nbytes() else {
            return Ok(None);
        };
        // expected + ceil(nbytes / alignment) * alignment
        let end_offset = nbytes
            .checked_next_multiple_of(alignment)
            .and_then(|padded_nbytes| expected.checked_add(padded_nbytes))
            .ok_or_else(|| GgufError::SizeOverflow {
                name: self.name.clone(),
            })?;
        Ok(Some(end_offset))
    }

    /// Computes the nbytes of the tensor data, `None` for an unsupported type or an overflow.
    pub fn nbytes(&self) -> Option<u64> {
        let dtype = self.dtype()?;
        let type_size = dtype.type_size() as u64;
        self.n_elements().checked_mul(type_size)
    }

    /// Maps the raw type id to its supported [`DType`].
    pub const fn dtype(&self) -> Option<DType> {
        match self.type_id {
            0 => Some(DType::F32),
            1 => Some(DType::F16),
            _unsupported_type_id => None,
        }
    }

    /// Counts the tensor's elements.
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Converts the GGUF dims to a `[rows, cols]` [`Shape`], with `dims[0]` as `cols`.
    pub fn dims_to_shape(&self) -> Shape {
        let cols = self.dims.first().copied().unwrap_or(1) as usize;
        let rows = self.dims.iter().skip(1).product::<u64>() as usize;

        Shape::new(rows, cols)
    }
}
