use super::table::{DuplicateKey, Table};
use crate::gguf::{GgufError, Value};

/// Stores GGUF metadata in a [`Table`], mapping duplicate keys to [`GgufError::DuplicateKey`].
#[derive(Debug, Default)]
pub struct MetadataTable(Table<Value>);

impl MetadataTable {
    /// Names the metadata key that overrides the data-section alignment.
    pub const ALIGNMENT_KEY: &'static str = "general.alignment";
    pub const DEFAULT_ALIGNMENT: u64 = 32;

    pub fn with_capacity(capacity: usize) -> MetadataTable {
        MetadataTable(Table::with_capacity(capacity))
    }

    pub fn insert(&mut self, key: String, value: Value) -> Result<(), GgufError> {
        self.0
            .insert(key, value)
            .map_err(|DuplicateKey(key)| GgufError::DuplicateKey(key))
    }

    /// Reads the data-section alignment from a power-of-two u32 `general.alignment`, else [`Self::DEFAULT_ALIGNMENT`].
    pub fn alignment(&self) -> Result<u64, GgufError> {
        let Some(value) = self.get(Self::ALIGNMENT_KEY) else {
            return Ok(Self::DEFAULT_ALIGNMENT);
        };
        let Some(alignment) = value.as_u32() else {
            return Err(GgufError::TypeMismatch {
                key: Self::ALIGNMENT_KEY.into(),
                expected: "u32",
                found: value.value_type(),
            });
        };
        let alignment = u64::from(alignment);
        let is_invalid_alignment = !alignment.is_power_of_two();
        if is_invalid_alignment {
            return Err(GgufError::InvalidAlignment(alignment));
        }
        Ok(alignment)
    }

    pub fn get_u32(&self, key: &str) -> Result<u32, GgufError> {
        self.get_typed(key, "u32", Value::as_u32)
    }

    pub fn get_f32(&self, key: &str) -> Result<f32, GgufError> {
        self.get_typed(key, "f32", Value::as_f32)
    }

    pub fn get_str(&self, key: &str) -> Result<&str, GgufError> {
        self.get_typed(key, "string", Value::as_str)
    }

    /// Gets a key's string array, reporting the element type on mismatch.
    pub fn get_arr_str(&self, key: &str) -> Result<&[String], GgufError> {
        let array = self.get_typed(key, "array", Value::as_array)?;
        array.as_str_slice().ok_or_else(|| GgufError::TypeMismatch {
            key: key.into(),
            expected: "string array",
            found: array.elem_type(),
        })
    }

    /// Gets a key's value converted to `T`, with a typed error for each failure.
    fn get_typed<'a, T>(
        &'a self,
        key: &str,
        expected: &'static str,
        convert_value: impl Fn(&'a Value) -> Option<T>,
    ) -> Result<T, GgufError> {
        let value = self
            .get(key)
            .ok_or_else(|| GgufError::KeyNotFound(key.into()))?;
        convert_value(value).ok_or_else(|| GgufError::TypeMismatch {
            key: key.into(),
            expected,
            found: value.value_type(),
        })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key)
    }

    /// Iterates entries in file order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
