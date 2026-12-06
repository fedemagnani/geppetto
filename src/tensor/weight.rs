//! Binds model weights to the mmap'd GGUF file wherever possible.

use bytes::Bytes;

use crate::tensor::{DType, Shape, TensorError, TensorView};

#[cfg(target_endian = "big")]
compile_error!("GGUF tensor data is little-endian; big-endian targets would need a byte swap");

/// Holds a `[rows, cols]` f32 weight tensor: owns refcounted bytes, hides the file dtype, exposes f32 views.
#[derive(Debug, Clone)]
pub struct WeightTensor {
    data: Bytes,
    shape: Shape,
}

impl WeightTensor {
    /// Binds raw GGUF bytes as f32: zero-copy when aligned F32, copied otherwise, widened for F16.
    pub fn from_gguf_bytes(
        dtype: DType,
        shape: Shape,
        bytes: Bytes,
    ) -> Result<WeightTensor, TensorError> {
        let n_elements = shape.len();
        let type_size = dtype.type_size();
        let expected = n_elements * type_size;
        let got = bytes.len();
        let is_byte_count_mismatch = got != expected;
        if is_byte_count_mismatch {
            return Err(TensorError::ByteCountMismatch {
                dtype,
                n_elements,
                expected,
                got,
            });
        }
        let raw_bytes: &[u8] = bytes.as_ref();
        let is_aligned_f32 = bytemuck::try_cast_slice::<u8, f32>(raw_bytes).is_ok();
        let data = match dtype {
            DType::F32 if is_aligned_f32 => bytes,
            DType::F32 => F32Buffer::copy_f32(raw_bytes),
            DType::F16 => F32Buffer::widen_f16(raw_bytes),
        };
        Ok(WeightTensor { data, shape })
    }

    pub fn view(&self) -> TensorView<'_> {
        let data = self.data();
        TensorView::contiguous(data, self.shape)
    }

    /// Returns the full weight data as a contiguous f32 slice.
    pub fn data(&self) -> &[f32] {
        let raw_bytes: &[u8] = self.data.as_ref();
        bytemuck::cast_slice(raw_bytes)
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    pub fn rows(&self) -> usize {
        self.shape.rows()
    }

    pub fn cols(&self) -> usize {
        self.shape.cols()
    }
}

/// Owns an f32 buffer presentable as `Bytes`, always f32-aligned.
struct F32Buffer(Vec<f32>);

impl F32Buffer {
    /// Copies little-endian f32 bytes (the fallback for an unaligned source).
    fn copy_f32(bytes: &[u8]) -> Bytes {
        let (f32_words, _trailing_bytes) = bytes.as_chunks::<4>();
        let floats = f32_words.iter().copied().map(f32::from_le_bytes).collect();
        let buffer = F32Buffer(floats);
        Bytes::from_owner(buffer)
    }

    /// Widens little-endian f16 bytes; half -> f32 is exact.
    fn widen_f16(bytes: &[u8]) -> Bytes {
        let (f16_words, _trailing_byte) = bytes.as_chunks::<2>();
        let floats = f16_words
            .iter()
            .copied()
            .map(half::f16::from_le_bytes)
            .map(half::f16::to_f32)
            .collect();
        let buffer = F32Buffer(floats);
        Bytes::from_owner(buffer)
    }
}

impl AsRef<[u8]> for F32Buffer {
    fn as_ref(&self) -> &[u8] {
        bytemuck::cast_slice(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_round_trips() {
        let values = [1.0f32, -2.5, 3.25, 0.0];
        let shape = Shape::new(2, 2);
        let bytes = f32_bytes(&values);
        let weight = WeightTensor::from_gguf_bytes(DType::F32, shape, bytes)
            .expect("byte count matches [2, 2]");
        assert_eq!(weight.data(), &values, "f32 bytes must decode unchanged");
        assert_eq!(
            weight.view().row(1),
            &[3.25, 0.0],
            "the view must be row-major over the decoded data"
        );
    }

    #[test]
    fn f16_widens_exactly_on_representable_values() {
        let one_two_minus_two_half: [u16; 4] = [0x3C00, 0x4000, 0xC000, 0x3800];
        let raw: Vec<u8> = one_two_minus_two_half
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect();
        let shape = Shape::new(1, 4);
        let bytes = Bytes::from(raw);
        let weight = WeightTensor::from_gguf_bytes(DType::F16, shape, bytes)
            .expect("byte count matches [1, 4]");
        assert_eq!(
            weight.data(),
            &[1.0, 2.0, -2.0, 0.5],
            "f16 values must widen to f32 exactly"
        );
    }

    #[test]
    fn unaligned_f32_bytes_fall_back_to_a_copy() {
        let mut raw = vec![0u8];
        raw.extend(1.5f32.to_le_bytes());
        raw.extend(2.5f32.to_le_bytes());
        let misaligned_by_one_byte = Bytes::from(raw).slice(1..);
        let shape = Shape::new(1, 2);
        let weight = WeightTensor::from_gguf_bytes(DType::F32, shape, misaligned_by_one_byte)
            .expect("byte count matches [1, 2]");
        assert_eq!(
            weight.data(),
            &[1.5, 2.5],
            "misaligned f32 bytes must decode to the same values"
        );
    }

    #[test]
    fn clones_share_the_backing_storage() {
        let values: Vec<f32> = (0..8).map(|x| x as f32).collect();
        let shape = Shape::new(2, 4);
        let bytes = f32_bytes(&values);
        let weight = WeightTensor::from_gguf_bytes(DType::F32, shape, bytes)
            .expect("byte count matches [2, 4]");
        let tied = weight.clone();
        assert_eq!(
            weight.data().as_ptr(),
            tied.data().as_ptr(),
            "a clone must be a refcount move, not a copy of the weight"
        );
    }

    #[test]
    fn wrong_byte_count_is_rejected() {
        let one_float_for_a_2x2 = f32_bytes(&[1.0]);
        let shape = Shape::new(2, 2);
        let result = WeightTensor::from_gguf_bytes(DType::F32, shape, one_float_for_a_2x2);
        let is_byte_count_mismatch = matches!(result, Err(TensorError::ByteCountMismatch { .. }));
        assert!(
            is_byte_count_mismatch,
            "bytes not matching the shape must be rejected"
        );
    }

    fn f32_bytes(values: &[f32]) -> Bytes {
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Bytes::from(raw)
    }
}
