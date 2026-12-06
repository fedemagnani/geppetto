//! Provides deterministic test helpers shared by op unit tests and benches.

use bytes::Bytes;

use crate::tensor::{DType, Shape, WeightTensor};

/// Generates deterministic xorshift64* test values, not fit for sampling.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }

    /// Returns a vec of `len` values uniform in `[-range, range)`.
    pub fn uniform_vec(&mut self, len: usize, range: f32) -> Vec<f32> {
        (0..len).map(|_index| self.next_f32(range)).collect()
    }

    /// Returns the next f32 uniform in `[-range, range)`: `(top_24_bits / 2^24 * 2 - 1) * range`.
    pub fn next_f32(&mut self, range: f32) -> f32 {
        let top_24_bits = self.next_u64() >> 40;
        let unit = top_24_bits as f32 / (1u64 << 24) as f32;
        (unit * 2.0 - 1.0) * range
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

/// Computes `a [m, k] @ b^T [n, k]` naively with flat indexing, as an independent reference.
pub fn reference_matmul_nt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for l in 0..k {
                acc += a[i * k + l] * b[j * k + l];
            }
            out[i * n + j] = acc;
        }
    }
    out
}

/// Asserts two buffers have the same length and elementwise-close data, reporting `invariant` on failure.
pub fn assert_close(a: &[f32], b: &[f32], tol: f32, invariant: impl std::fmt::Display) {
    assert_eq!(a.len(), b.len(), "length mismatch: {invariant}");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "element {i}: {x} vs {y} exceeds tol {tol}: {invariant}"
        );
    }
}

/// Binds raw values as an `[n, k]` weight tensor, the way the model hands one to `MatMulNtKernel::pack`.
pub fn weight_tensor(values: &[f32], n: usize, k: usize) -> WeightTensor {
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bytes = Bytes::from(raw);
    let shape = Shape::new(n, k);
    WeightTensor::from_gguf_bytes(DType::F32, shape, bytes)
        .expect("byte count matches [n, k] by construction")
}
