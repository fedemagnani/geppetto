//! Writes GGUF fixture files in memory for tests.

use crate::gguf::{ArrayValue, MAGIC, MetadataTable, Value, ValueType};

/// Holds one tensor to serialize: its table entry and its raw data.
struct FixtureTensor {
    name: String,
    dims: Vec<u64>,
    type_id: u32,
    data: Vec<u8>,
    /// Overrides the computed sequential offset, to craft malformed layouts.
    offset_override: Option<u64>,
}

const SUPPORTED_VERSION: u32 = 3;

/// Builds GGUF bytes from metadata and tensors, padding offsets to the alignment like a real writer.
pub struct FixtureBuilder {
    alignment: Option<u32>,
    kvs: Vec<(String, Value)>,
    tensors: Vec<FixtureTensor>,
}

impl FixtureBuilder {
    pub fn new() -> FixtureBuilder {
        FixtureBuilder {
            alignment: None,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Sets the emitted `general.alignment`, also used to pad tensor offsets.
    pub fn with_alignment(mut self, alignment: u32) -> Self {
        self.alignment = Some(alignment);
        self
    }

    pub fn kv(mut self, key: &str, value: Value) -> Self {
        self.kvs.push((key.into(), value));
        self
    }

    pub fn tensor(self, name: &str, dims: &[u64], type_id: u32, data: Vec<u8>) -> Self {
        self.push_tensor(name, dims, type_id, data, None)
    }

    pub fn tensor_at(
        self,
        name: &str,
        dims: &[u64],
        type_id: u32,
        data: Vec<u8>,
        offset: u64,
    ) -> Self {
        self.push_tensor(name, dims, type_id, data, Some(offset))
    }

    fn push_tensor(
        mut self,
        name: &str,
        dims: &[u64],
        type_id: u32,
        data: Vec<u8>,
        offset_override: Option<u64>,
    ) -> Self {
        self.tensors.push(FixtureTensor {
            name: name.into(),
            dims: dims.to_vec(),
            type_id,
            data,
            offset_override,
        });
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let alignment_u32 = self
            .alignment
            .unwrap_or(MetadataTable::DEFAULT_ALIGNMENT as u32);
        let alignment = u64::from(alignment_u32);
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        write_u32(&mut out, SUPPORTED_VERSION);
        write_u64(&mut out, self.tensors.len() as u64);
        let has_alignment_kv = self.alignment.is_some();
        let n_kv = self.kvs.len() + usize::from(has_alignment_kv);
        write_u64(&mut out, n_kv as u64);

        if let Some(alignment_kv) = self.alignment {
            write_string(&mut out, MetadataTable::ALIGNMENT_KEY);
            write_u32(&mut out, ValueType::U32 as u32);
            write_u32(&mut out, alignment_kv);
        }
        for (key, value) in &self.kvs {
            write_string(&mut out, key);
            write_value(&mut out, value);
        }

        let mut next_offset: u64 = 0;
        for tensor in &self.tensors {
            write_string(&mut out, &tensor.name);
            write_u32(&mut out, tensor.dims.len() as u32);
            for &dim in &tensor.dims {
                write_u64(&mut out, dim);
            }
            write_u32(&mut out, tensor.type_id);
            let tensor_offset = tensor.offset_override.unwrap_or(next_offset);
            write_u64(&mut out, tensor_offset);
            // next_offset += ceil(len / alignment) * alignment
            let padded_len = (tensor.data.len() as u64).next_multiple_of(alignment);
            next_offset += padded_len;
        }

        let has_tensors = !self.tensors.is_empty();
        if has_tensors {
            let data_start = (out.len() as u64).next_multiple_of(alignment);
            out.resize(data_start as usize, 0);
            for tensor in &self.tensors {
                out.extend_from_slice(&tensor.data);
                let padded = (out.len() as u64).next_multiple_of(alignment);
                out.resize(padded as usize, 0);
            }
        }
        out
    }
}

fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_string(out: &mut Vec<u8>, string: &str) {
    write_u64(out, string.len() as u64);
    out.extend_from_slice(string.as_bytes());
}

fn write_value(out: &mut Vec<u8>, value: &Value) {
    let type_id = value.value_type() as u32;
    write_u32(out, type_id);
    match value {
        Value::U8(scalar) => out.push(*scalar),
        Value::I8(scalar) => out.push(*scalar as u8),
        Value::U16(scalar) => out.extend_from_slice(&scalar.to_le_bytes()),
        Value::I16(scalar) => out.extend_from_slice(&scalar.to_le_bytes()),
        Value::U32(scalar) => out.extend_from_slice(&scalar.to_le_bytes()),
        Value::I32(scalar) => out.extend_from_slice(&scalar.to_le_bytes()),
        Value::F32(scalar) => out.extend_from_slice(&scalar.to_le_bytes()),
        Value::Bool(scalar) => out.push(u8::from(*scalar)),
        Value::String(scalar) => write_string(out, scalar),
        Value::U64(scalar) => out.extend_from_slice(&scalar.to_le_bytes()),
        Value::I64(scalar) => out.extend_from_slice(&scalar.to_le_bytes()),
        Value::F64(scalar) => out.extend_from_slice(&scalar.to_le_bytes()),
        Value::Array(array) => {
            let elem_type_id = array.elem_type() as u32;
            let array_len = array.len() as u64;
            write_u32(out, elem_type_id);
            write_u64(out, array_len);
            match array {
                ArrayValue::U8(elements) => out.extend_from_slice(elements),
                ArrayValue::I8(elements) => elements.iter().for_each(|elem| out.push(*elem as u8)),
                ArrayValue::U16(elements) => elements
                    .iter()
                    .for_each(|elem| out.extend_from_slice(&elem.to_le_bytes())),
                ArrayValue::I16(elements) => elements
                    .iter()
                    .for_each(|elem| out.extend_from_slice(&elem.to_le_bytes())),
                ArrayValue::U32(elements) => elements
                    .iter()
                    .for_each(|elem| out.extend_from_slice(&elem.to_le_bytes())),
                ArrayValue::I32(elements) => elements
                    .iter()
                    .for_each(|elem| out.extend_from_slice(&elem.to_le_bytes())),
                ArrayValue::F32(elements) => elements
                    .iter()
                    .for_each(|elem| out.extend_from_slice(&elem.to_le_bytes())),
                ArrayValue::Bool(elements) => {
                    elements.iter().for_each(|elem| out.push(u8::from(*elem)))
                }
                ArrayValue::String(elements) => {
                    elements.iter().for_each(|elem| write_string(out, elem))
                }
                ArrayValue::U64(elements) => elements
                    .iter()
                    .for_each(|elem| out.extend_from_slice(&elem.to_le_bytes())),
                ArrayValue::I64(elements) => elements
                    .iter()
                    .for_each(|elem| out.extend_from_slice(&elem.to_le_bytes())),
                ArrayValue::F64(elements) => elements
                    .iter()
                    .for_each(|elem| out.extend_from_slice(&elem.to_le_bytes())),
            }
        }
    }
}
