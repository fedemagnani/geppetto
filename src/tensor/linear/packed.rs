//! Provides the panel-packed NEON linear layer: `ROWS` weight rows interleaved into one sequential stream once at bind.
// TODO: temporary until LinearOuterTiled2d replaces LinearPackedNeon in step 4.

use std::arch::aarch64::{float32x4_t, vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

use super::{Linear, assert_bias_is_one_row_of, assert_linear_shapes};
use crate::arena::Arena;
use crate::tensor::FLOATS_IN_VECTOR;
use crate::tensor::{Shape, TensorView, TensorViewMut, WeightTensor};

/// Owns a panel-packed `[n, k]` weight and its bias, hides the panel format, exposes a NEON-tiled linear.
pub struct LinearPackedNeon<const ROWS: usize = 8, const VECS: usize = 2> {
    panels: PackedPanels<ROWS, VECS>,
    bias: Option<WeightTensor>,
}

impl<const ROWS: usize, const VECS: usize> Linear for LinearPackedNeon<ROWS, VECS> {
    fn bind(weight: WeightTensor, bias: Option<WeightTensor>) -> LinearPackedNeon<ROWS, VECS> {
        let n = weight.rows();
        let given_bias = bias.as_ref();
        assert_bias_is_one_row_of(given_bias, n);
        let panels = PackedPanels::pack(weight);
        LinearPackedNeon { panels, bias }
    }

    fn scratch_len(&self, max_rows: usize) -> usize {
        self.panels.scratch_len(max_rows)
    }

    #[hotpath::measure]
    fn eval(&self, input: TensorView, mut out: TensorViewMut, scratch: &mut [f32]) {
        let product_out = out.reborrow();
        matmul_nt_packed::<ROWS, VECS>(input, &self.panels, product_out, scratch);
        let Some(bias) = &self.bias else {
            return;
        };
        let bias_row = bias.data();
        for r in 0..out.rows() {
            let out_row = out.row_mut(r);
            for (slot, &shift) in out_row.iter_mut().zip(bias_row) {
                *slot += shift;
            }
        }
    }
}

/// Owns a weight packed into zero-padded panels of `ROWS` rows interleaved chunk-wise, hides the padding, exposes each panel as one sequential stream.
struct PackedPanels<const ROWS: usize, const VECS: usize> {
    storage: Arena,
    n: usize,
    k: usize,
}

impl<const ROWS: usize, const VECS: usize> PackedPanels<ROWS, VECS> {
    /// Counts the floats of one interleaved chunk: `VECS` NEON vectors of one row.
    const TOT_LANES: usize = FLOATS_IN_VECTOR * VECS;

    /// Packs an `[n, k]` weight into `ceil(n / ROWS)` panels, each row zero-padded to `k_pad`.
    fn pack(b: WeightTensor) -> PackedPanels<ROWS, VECS> {
        const {
            let is_non_empty_tile = ROWS > 0 && VECS > 0;
            assert!(is_non_empty_tile);
        }
        let view = b.view();
        let (n, k) = (view.rows(), view.cols());
        let k_pad = Self::padded_k(k);
        let n_panels = n.div_ceil(ROWS);
        let panel_len = ROWS * k_pad;

        let lanes = Self::TOT_LANES;
        let mut storage = Arena::new(n_panels * panel_len);
        let data = storage.floats_mut();
        for (dst_chunk, slot) in data.chunks_exact_mut(lanes).enumerate() {
            // offset = dst_chunk * TOT_LANES = panel * panel_len + chunk * ROWS * TOT_LANES + row * TOT_LANES
            let offset = dst_chunk * lanes;
            let panel = offset / panel_len;
            let within_panel = offset % panel_len;
            let chunk = within_panel / (ROWS * lanes);
            let row = within_panel / lanes % ROWS;
            let j = panel * ROWS + row;
            let src_start = chunk * lanes;
            let is_padding_chunk = j >= n || src_start >= k;
            if is_padding_chunk {
                slot.fill(0.0);
                continue;
            }
            let src_row = view.row(j);
            let src_end = k.min(src_start + lanes);
            let src = &src_row[src_start..src_end];
            slot[..src.len()].copy_from_slice(src);
            slot[src.len()..].fill(0.0);
        }
        PackedPanels { storage, n, k }
    }

    /// Returns the scratch len [`matmul_nt_packed`] needs for `m` zero-padded activation rows: `m * k_pad`.
    fn scratch_len(&self, m: usize) -> usize {
        let k_pad = Self::padded_k(self.k);
        m * k_pad
    }

    /// Pads `k` to whole chunks: `ceil(k / TOT_LANES) * TOT_LANES`.
    const fn padded_k(k: usize) -> usize {
        k.next_multiple_of(Self::TOT_LANES)
    }

    /// Iterates the panels in order, each `ROWS * k_pad` floats.
    fn panels(&self) -> std::slice::ChunksExact<'_, f32> {
        let k_pad = Self::padded_k(self.k);
        let panel_len = ROWS * k_pad;
        let floats = self.storage.floats();
        floats.chunks_exact(panel_len)
    }

    /// Returns the unpadded `[n, k]` shape the weight was packed from.
    fn shape(&self) -> Shape {
        Shape::new(self.n, self.k)
    }
}

/// Computes matmul_nt panel-outer, row-inner, so each panel stays cache-hot across activation rows.
#[hotpath::measure]
fn matmul_nt_packed<const ROWS: usize, const VECS: usize>(
    a: TensorView,
    b: &PackedPanels<ROWS, VECS>,
    mut out: TensorViewMut,
    scratch: &mut [f32],
) {
    let (m, k, n) = (a.rows(), a.cols(), b.n);
    let (a_shape, packed_shape, out_shape) = (a.shape(), b.shape(), out.shape());
    assert_linear_shapes(a_shape, packed_shape, out_shape);

    let k_pad = PackedPanels::<ROWS, VECS>::padded_k(k);
    let a_pad = &mut scratch[..m * k_pad];
    for (i, row_pad) in a_pad.chunks_exact_mut(k_pad).enumerate() {
        let a_row = a.row(i);
        row_pad[..k].copy_from_slice(a_row);
        row_pad[k..].fill(0.0);
    }

    for (panel_index, panel) in b.panels().enumerate() {
        let j = panel_index * ROWS;
        let width = ROWS.min(n - j);
        for (i, row_pad) in a_pad.chunks_exact(k_pad).enumerate() {
            let sums = panel_tile::<ROWS, VECS>(row_pad, panel);
            let out_row = out.row_mut(i);
            out_row[j..j + width].copy_from_slice(&sums[..width]);
        }
    }
}

/// Computes one panel tile against one padded activation row, walking the panel strictly forward with no tails.
#[inline(always)]
fn panel_tile<const ROWS: usize, const VECS: usize>(a_pad: &[f32], panel: &[f32]) -> [f32; ROWS] {
    let k_pad = a_pad.len();
    let lanes = PackedPanels::<ROWS, VECS>::TOT_LANES;
    assert_eq!(panel.len(), ROWS * k_pad);
    assert_eq!(k_pad % lanes, 0);

    // SAFETY: `a` loads stay below `base + lanes <= k_pad`; panel loads read exactly `ROWS * VECS * 4 * k_pad / lanes == panel.len()` floats.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); VECS]; ROWS];
        let a_ptr = a_pad.as_ptr();
        let mut panel_ptr = panel.as_ptr();
        let mut base = 0;
        while base < k_pad {
            let mut a_vecs = [vdupq_n_f32(0.0); VECS];
            for (v, a_vec) in a_vecs.iter_mut().enumerate() {
                *a_vec = vld1q_f32(a_ptr.add(base + FLOATS_IN_VECTOR * v));
            }
            for acc_row in acc.iter_mut() {
                for (v, acc_vec) in acc_row.iter_mut().enumerate() {
                    let b_vec = vld1q_f32(panel_ptr);
                    panel_ptr = panel_ptr.add(FLOATS_IN_VECTOR);
                    *acc_vec = vfmaq_f32(*acc_vec, a_vecs[v], b_vec);
                }
            }
            base += lanes;
        }

        let mut sums = [0.0f32; ROWS];
        for (row, sum) in sums.iter_mut().enumerate() {
            *sum = sum_lanes(acc[row]);
        }
        sums
    }
}

/// Sums every lane of `VECS` accumulator vectors into one f32.
#[inline(always)]
fn sum_lanes<const VECS: usize>(vectors: [float32x4_t; VECS]) -> f32 {
    // SAFETY: NEON is baseline on aarch64 and these intrinsics touch no memory.
    unsafe {
        let mut vec_sum = vectors[0];
        for vector in &vectors[1..] {
            vec_sum = vaddq_f32(vec_sum, *vector);
        }
        vaddvq_f32(vec_sum)
    }
}
