use crate::gguf::GgufError;
use crate::tensor::{DType, Shape};

/// Caps tensor dims, mirroring `GGML_MAX_DIMS`.
pub(crate) const MAX_DIMS: usize = 4;
/// Caps tensor name length (exclusive), mirroring `GGML_MAX_NAME`.
pub(crate) const MAX_NAME_LEN: usize = 64;

/// Describes one validated tensor-table entry, keeping the raw type id so unsupported types still parse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    name: String,
    /// Dimensions as written in the file; `dims[0]` is the row length.
    dims: Vec<u64>,
    type_id: u32,
    /// Offset from the start of the data section, a multiple of the alignment.
    offset: u64,
}

impl TensorInfo {
    /// Validates an entry: a short name, non-zero dims, an i64 element count and, for a known type, a u64 byte size.
    pub fn new(
        name: String,
        dims: Vec<u64>,
        type_id: u32,
        offset: u64,
    ) -> Result<TensorInfo, GgufError> {
        let name_len = name.len();
        let is_name_too_long = name_len >= MAX_NAME_LEN;
        if is_name_too_long {
            return Err(GgufError::NameTooLong(name_len));
        }
        let is_any_dim_zero = dims.contains(&0);
        if is_any_dim_zero {
            return Err(GgufError::ZeroDim { name });
        }
        let n_elements = dims
            .iter()
            .try_fold(1u64, |product, &dim| product.checked_mul(dim));
        let is_beyond_i64 = n_elements.is_none_or(|n_elements| n_elements > i64::MAX as u64);
        if is_beyond_i64 {
            return Err(GgufError::ElementsOverflow { name });
        }
        let info = TensorInfo {
            name,
            dims,
            type_id,
            offset,
        };
        let type_size = info.dtype().map(DType::type_size);
        let is_size_overflow = type_size.is_some_and(|type_size| {
            let n_elements = info.n_elements();
            n_elements.checked_mul(type_size as u64).is_none()
        });
        if is_size_overflow {
            return Err(GgufError::SizeOverflow { name: info.name });
        }
        Ok(info)
    }

    /// Returns the offset where the next tensor starts, `offset + ceil(nbytes / alignment) * alignment`, `None` if unknown.
    pub fn end_offset(&self, alignment: u64) -> Result<Option<u64>, GgufError> {
        let Some(nbytes) = self.nbytes() else {
            return Ok(None);
        };
        let end_offset = nbytes
            .checked_next_multiple_of(alignment)
            .and_then(|padded_nbytes| self.offset.checked_add(padded_nbytes))
            .ok_or_else(|| GgufError::SizeOverflow {
                name: self.name.clone(),
            })?;
        Ok(Some(end_offset))
    }

    /// Computes the nbytes of the tensor data, `None` for an unsupported type.
    pub fn nbytes(&self) -> Option<u64> {
        let dtype = self.dtype()?;
        let type_size = dtype.type_size() as u64;
        let nbytes = self.n_elements() * type_size;
        Some(nbytes)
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

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Returns the raw ggml type id.
    pub const fn type_id(&self) -> u32 {
        self.type_id
    }

    pub const fn offset(&self) -> u64 {
        self.offset
    }
}
