/// Element type of tensor data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, strum::Display, strum::EnumIter)]
#[strum(serialize_all = "lowercase")]
pub enum DType {
    F32,
    F16,
}

impl DType {
    /// Size in bytes of one element.
    pub const fn type_size(self) -> usize {
        match self {
            DType::F32 => size_of::<f32>(),
            // no f16 primitive on stable; u16 is the storage type
            DType::F16 => size_of::<u16>(),
        }
    }
}
