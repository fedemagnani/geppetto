mod metadata_table;
mod table;

pub use metadata_table::MetadataTable;
pub use table::{DuplicateKey, Table};

use std::path::Path;

use bytes::Bytes;

use crate::gguf::{
    ArrayValue, GgufError, MAGIC, MAX_ARRAY_ELEMENTS, MAX_DIMS, TensorInfo, Value, ValueType,
};
use crate::tensor::WeightTensor;

/// Parses a GGUF file eagerly into tables, keeping tensor data in the shared buffer for zero-copy access.
pub struct GgufFile {
    data: Bytes,
    version: u32,
    metadata: MetadataTable,
    tensors: Table<TensorInfo>,
    /// Absolute offset of the data section.
    data_offset: usize,
}

impl GgufFile {
    #[hotpath::measure]
    pub fn open(path: impl AsRef<Path>) -> Result<GgufFile, GgufError> {
        let file = std::fs::File::open(path)?;
        // SAFETY: read-only map of a file geppetto never mutates; external truncation is accepted UB, like llama.cpp's mmap loader.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let raw = Bytes::from_owner(mmap);
        Self::parse(raw)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<GgufFile, GgufError> {
        let raw = Bytes::from(bytes);
        Self::parse(raw)
    }

    fn parse(data: Bytes) -> Result<GgufFile, GgufError> {
        let mut cursor = Cursor {
            data: data.as_ref(),
            pos: 0,
        };

        let version = cursor.read_header()?;
        let n_tensors = cursor.read_u64()?;
        let n_kv = cursor.read_u64()?;
        let metadata = cursor.read_metadata(n_kv)?;
        let alignment = metadata.alignment()?;
        let (tensors, required_data_len) = cursor.read_tensor_table(n_tensors, alignment)?;

        let data_offset = if n_tensors > 0 {
            // ceil(pos / alignment) * alignment
            (cursor.pos as u64).next_multiple_of(alignment) as usize
        } else {
            cursor.pos
        };
        let is_data_offset_past_eof = data_offset > data.len();
        if is_data_offset_past_eof {
            return Err(GgufError::UnexpectedEof {
                offset: cursor.pos,
                wanted: data_offset - cursor.pos,
            });
        }

        let data_len = (data.len() - data_offset) as u64;
        if let Some(required_len) = required_data_len
            && required_len > data_len
        {
            let missing_len = usize::try_from(required_len - data_len).unwrap_or(usize::MAX);
            return Err(GgufError::UnexpectedEof {
                offset: data.len(),
                wanted: missing_len,
            });
        }

        Ok(GgufFile {
            version,
            metadata,
            tensors,
            data_offset,
            data,
        })
    }

    /// Decodes tensor `name` into an f32 [`WeightTensor`] of its stored shape, slicing its data zero-copy and bounds-checked against the file.
    pub fn weight_tensor(&self, name: &str) -> Result<WeightTensor, GgufError> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.into()))?;
        let dtype = info
            .dtype()
            .ok_or_else(|| GgufError::UnsupportedTensorType {
                name: name.into(),
                type_id: info.type_id(),
            })?;
        let shape = info.dims_to_shape();
        let len = shape.len() * dtype.type_size();
        let offset =
            usize::try_from(info.offset()).map_err(|_overflow| tensor_out_of_bounds(name))?;
        let start = self
            .data_offset
            .checked_add(offset)
            .ok_or_else(|| tensor_out_of_bounds(name))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| tensor_out_of_bounds(name))?;
        let is_end_past_eof = end > self.data.len();
        if is_end_past_eof {
            return Err(tensor_out_of_bounds(name));
        }
        let tensor_bytes = self.data.slice(start..end);
        let weight = WeightTensor::from_gguf_bytes(dtype, shape, tensor_bytes)?;
        Ok(weight)
    }

    pub const fn version(&self) -> u32 {
        self.version
    }

    pub fn metadata(&self) -> &MetadataTable {
        &self.metadata
    }

    pub fn tensors(&self) -> &Table<TensorInfo> {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }
}

fn tensor_out_of_bounds(name: &str) -> GgufError {
    GgufError::TensorOutOfBounds { name: name.into() }
}

/// Reads little-endian GGUF primitives forward from `pos`, failing with the offset on a short read.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    /// Reads the magic and version, rejecting a non-GGUF file and versions other than 2 and 3.
    fn read_header(&mut self) -> Result<u32, GgufError> {
        let magic: [u8; 4] = self.read_array()?;
        let is_diff_magic = magic != MAGIC;
        if is_diff_magic {
            return Err(GgufError::BadMagic(magic));
        }
        let version = self.read_u32()?;
        let is_unsupported_version = !(2..=3).contains(&version);
        if is_unsupported_version {
            return Err(GgufError::UnsupportedVersion(version));
        }
        Ok(version)
    }

    /// Reads `n_kv` metadata entries, rejecting duplicate keys.
    fn read_metadata(&mut self, n_kv: u64) -> Result<MetadataTable, GgufError> {
        let max_preallocated_kvs = 1 << 10;
        let metadata_capacity = usize::try_from(n_kv).unwrap_or(0).min(max_preallocated_kvs);
        let mut metadata = MetadataTable::with_capacity(metadata_capacity);
        for _kv_index in 0..n_kv {
            let key = self.read_string()?;
            let value = self.read_value(&key)?;
            metadata.insert(key, value)?;
        }
        Ok(metadata)
    }

    /// Reads `n_tensors` entries packed back to back at `alignment`, returning them with the data length they span, `None` past an unsupported type.
    fn read_tensor_table(
        &mut self,
        n_tensors: u64,
        alignment: u64,
    ) -> Result<(Table<TensorInfo>, Option<u64>), GgufError> {
        let max_preallocated_tensors = 1 << 13;
        let tensors_capacity = usize::try_from(n_tensors)
            .unwrap_or(0)
            .min(max_preallocated_tensors);
        let mut tensors = Table::with_capacity(tensors_capacity);
        let mut required_data_len: Option<u64> = Some(0);
        for _tensor_index in 0..n_tensors {
            let tensor_info = self.read_tensor_info()?;
            if let Some(expected_offset) = required_data_len {
                let offset = tensor_info.offset();
                let is_misplaced = offset != expected_offset;
                if is_misplaced {
                    return Err(GgufError::BadTensorOffset {
                        offset,
                        name: tensor_info.name().into(),
                        expected: expected_offset,
                    });
                }
                required_data_len = tensor_info.end_offset(alignment)?;
            }
            let name = tensor_info.name().to_owned();
            tensors
                .insert(name, tensor_info)
                .map_err(|DuplicateKey(name)| GgufError::DuplicateTensor(name))?;
        }
        Ok((tensors, required_data_len))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let encoded_len = self.read_u64()?;
        let len = usize::try_from(encoded_len).map_err(|_overflow| GgufError::UnexpectedEof {
            offset: self.pos,
            wanted: usize::MAX,
        })?;
        let offset = self.pos;
        let bytes = self.read_bytes(len)?;
        let owned_bytes = bytes.to_vec();
        String::from_utf8(owned_bytes).map_err(|_utf8_error| GgufError::InvalidUtf8 { offset })
    }

    fn read_value(&mut self, key: &str) -> Result<Value, GgufError> {
        let value_type = self.read_value_type()?;
        match value_type {
            ValueType::U8 => self.read_u8().map(Value::U8),
            ValueType::I8 => self.read_i8().map(Value::I8),
            ValueType::U16 => self.read_u16().map(Value::U16),
            ValueType::I16 => self.read_i16().map(Value::I16),
            ValueType::U32 => self.read_u32().map(Value::U32),
            ValueType::I32 => self.read_i32().map(Value::I32),
            ValueType::F32 => self.read_f32().map(Value::F32),
            ValueType::Bool => self.read_bool().map(Value::Bool),
            ValueType::String => self.read_string().map(Value::String),
            ValueType::U64 => self.read_u64().map(Value::U64),
            ValueType::I64 => self.read_i64().map(Value::I64),
            ValueType::F64 => self.read_f64().map(Value::F64),
            ValueType::Array => self.read_array_value(key).map(Value::Array),
        }
    }

    fn read_value_type(&mut self) -> Result<ValueType, GgufError> {
        let type_id = self.read_u32()?;
        ValueType::from_repr(type_id).ok_or_else(|| GgufError::InvalidValueType(type_id))
    }

    /// Reads a homogeneous array, rejecting nested arrays and lengths past [`MAX_ARRAY_ELEMENTS`].
    fn read_array_value(&mut self, key: &str) -> Result<ArrayValue, GgufError> {
        let elem_type = self.read_value_type()?;
        let encoded_len = self.read_u64()?;
        let is_array_too_long = encoded_len > MAX_ARRAY_ELEMENTS;
        if is_array_too_long {
            return Err(GgufError::ArrayTooLong {
                key: key.into(),
                len: encoded_len,
            });
        }
        let len = encoded_len as usize;

        macro_rules! read_vec {
            ($variant:ident, $read:ident) => {{
                let preallocated_len = len.min(1 << 20);
                let mut elements = Vec::with_capacity(preallocated_len);
                for _elem_index in 0..len {
                    let element = self.$read()?;
                    elements.push(element);
                }
                Ok(ArrayValue::$variant(elements))
            }};
        }
        match elem_type {
            ValueType::U8 => read_vec!(U8, read_u8),
            ValueType::I8 => read_vec!(I8, read_i8),
            ValueType::U16 => read_vec!(U16, read_u16),
            ValueType::I16 => read_vec!(I16, read_i16),
            ValueType::U32 => read_vec!(U32, read_u32),
            ValueType::I32 => read_vec!(I32, read_i32),
            ValueType::F32 => read_vec!(F32, read_f32),
            ValueType::Bool => read_vec!(Bool, read_bool),
            ValueType::String => read_vec!(String, read_string),
            ValueType::U64 => read_vec!(U64, read_u64),
            ValueType::I64 => read_vec!(I64, read_i64),
            ValueType::F64 => read_vec!(F64, read_f64),
            ValueType::Array => Err(GgufError::NestedArray(key.into())),
        }
    }

    /// Reads one tensor-table entry, bounding `n_dims` before reading the dims.
    fn read_tensor_info(&mut self) -> Result<TensorInfo, GgufError> {
        let name = self.read_string()?;
        let n_dims = self.read_u32()?;
        let is_too_many_dims = n_dims as usize > MAX_DIMS;
        if is_too_many_dims {
            return Err(GgufError::TooManyDims { name, n_dims });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _dim_index in 0..n_dims {
            let dim = self.read_u64()?;
            dims.push(dim);
        }
        let type_id = self.read_u32()?;
        let offset = self.read_u64()?;
        TensorInfo::new(name, dims, type_id, offset)
    }

    fn read_bool(&mut self) -> Result<bool, GgufError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            invalid_byte => Err(GgufError::InvalidBool(invalid_byte)),
        }
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        let [byte] = self.read_array()?;
        Ok(byte)
    }

    fn read_i8(&mut self) -> Result<i8, GgufError> {
        self.read_u8().map(|byte| byte as i8)
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        self.read_array().map(u16::from_le_bytes)
    }

    fn read_i16(&mut self) -> Result<i16, GgufError> {
        self.read_array().map(i16::from_le_bytes)
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        self.read_array().map(u32::from_le_bytes)
    }

    fn read_i32(&mut self) -> Result<i32, GgufError> {
        self.read_array().map(i32::from_le_bytes)
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        self.read_array().map(u64::from_le_bytes)
    }

    fn read_i64(&mut self) -> Result<i64, GgufError> {
        self.read_array().map(i64::from_le_bytes)
    }

    fn read_f32(&mut self) -> Result<f32, GgufError> {
        self.read_array().map(f32::from_le_bytes)
    }

    fn read_f64(&mut self) -> Result<f64, GgufError> {
        self.read_array().map(f64::from_le_bytes)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let bytes = self.read_bytes(N)?;
        let array: [u8; N] = bytes.try_into().expect("length checked");
        Ok(array)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], GgufError> {
        let unexpected_eof = || GgufError::UnexpectedEof {
            offset: self.pos,
            wanted: len,
        };
        let end = self.pos.checked_add(len).ok_or_else(unexpected_eof)?;
        let bytes = self.data.get(self.pos..end).ok_or_else(unexpected_eof)?;
        self.pos = end;
        Ok(bytes)
    }
}
