/// Identifies a metadata value's type, as encoded in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::FromRepr)]
#[strum(serialize_all = "lowercase")]
#[repr(u32)]
pub enum ValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

/// Holds a single metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(ArrayValue),
    U64(u64),
    I64(i64),
    F64(f64),
}

/// Holds a homogeneous metadata array value; nested arrays are unsupported, matching the C++ reader.
#[derive(Debug, Clone, PartialEq)]
pub enum ArrayValue {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl Value {
    pub const fn value_type(&self) -> ValueType {
        match self {
            Value::U8(_payload) => ValueType::U8,
            Value::I8(_payload) => ValueType::I8,
            Value::U16(_payload) => ValueType::U16,
            Value::I16(_payload) => ValueType::I16,
            Value::U32(_payload) => ValueType::U32,
            Value::I32(_payload) => ValueType::I32,
            Value::F32(_payload) => ValueType::F32,
            Value::Bool(_payload) => ValueType::Bool,
            Value::String(_payload) => ValueType::String,
            Value::Array(_payload) => ValueType::Array,
            Value::U64(_payload) => ValueType::U64,
            Value::I64(_payload) => ValueType::I64,
            Value::F64(_payload) => ValueType::F64,
        }
    }

    /// Widens any unsigned value that fits losslessly into a u32.
    pub const fn as_u32(&self) -> Option<u32> {
        match self {
            Value::U8(unsigned) => Some(*unsigned as u32),
            Value::U16(unsigned) => Some(*unsigned as u32),
            Value::U32(unsigned) => Some(*unsigned),
            _other_variant => None,
        }
    }

    /// Widens any unsigned value losslessly into a u64.
    pub const fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U8(unsigned) => Some(*unsigned as u64),
            Value::U16(unsigned) => Some(*unsigned as u64),
            Value::U32(unsigned) => Some(*unsigned as u64),
            Value::U64(unsigned) => Some(*unsigned),
            _other_variant => None,
        }
    }

    /// Widens any signed value that fits losslessly into an i32.
    pub const fn as_i32(&self) -> Option<i32> {
        match self {
            Value::I8(signed) => Some(*signed as i32),
            Value::I16(signed) => Some(*signed as i32),
            Value::I32(signed) => Some(*signed),
            _other_variant => None,
        }
    }

    pub const fn as_f32(&self) -> Option<f32> {
        match self {
            Value::F32(float) => Some(*float),
            _other_variant => None,
        }
    }

    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(flag) => Some(*flag),
            _other_variant => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(string) => Some(string),
            _other_variant => None,
        }
    }

    pub const fn as_array(&self) -> Option<&ArrayValue> {
        match self {
            Value::Array(array) => Some(array),
            _other_variant => None,
        }
    }
}

impl ArrayValue {
    pub const fn elem_type(&self) -> ValueType {
        match self {
            ArrayValue::U8(_elements) => ValueType::U8,
            ArrayValue::I8(_elements) => ValueType::I8,
            ArrayValue::U16(_elements) => ValueType::U16,
            ArrayValue::I16(_elements) => ValueType::I16,
            ArrayValue::U32(_elements) => ValueType::U32,
            ArrayValue::I32(_elements) => ValueType::I32,
            ArrayValue::F32(_elements) => ValueType::F32,
            ArrayValue::Bool(_elements) => ValueType::Bool,
            ArrayValue::String(_elements) => ValueType::String,
            ArrayValue::U64(_elements) => ValueType::U64,
            ArrayValue::I64(_elements) => ValueType::I64,
            ArrayValue::F64(_elements) => ValueType::F64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            ArrayValue::U8(elements) => elements.len(),
            ArrayValue::I8(elements) => elements.len(),
            ArrayValue::U16(elements) => elements.len(),
            ArrayValue::I16(elements) => elements.len(),
            ArrayValue::U32(elements) => elements.len(),
            ArrayValue::I32(elements) => elements.len(),
            ArrayValue::F32(elements) => elements.len(),
            ArrayValue::Bool(elements) => elements.len(),
            ArrayValue::String(elements) => elements.len(),
            ArrayValue::U64(elements) => elements.len(),
            ArrayValue::I64(elements) => elements.len(),
            ArrayValue::F64(elements) => elements.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_str_slice(&self) -> Option<&[String]> {
        match self {
            ArrayValue::String(strings) => Some(strings),
            _other_variant => None,
        }
    }

    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            ArrayValue::U32(elements) => Some(elements),
            _other_variant => None,
        }
    }

    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            ArrayValue::I32(elements) => Some(elements),
            _other_variant => None,
        }
    }

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            ArrayValue::F32(elements) => Some(elements),
            _other_variant => None,
        }
    }
}
