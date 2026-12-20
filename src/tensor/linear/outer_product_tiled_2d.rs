//! Evaluates a linear layer via 2D-tiled outer products over `m`-major output strips with fused bias.

use super::{Linear, assert_bias_is_one_row_of, assert_linear_shapes};
use crate::arena::Arena;
use crate::tensor::FLOATS_IN_VECTOR;
use crate::tensor::{Shape, TensorView, TensorViewMut, WeightTensor};

/// Unrolls single-row outer products 4-way along `m` so decode keeps `4 * N_VECS` independent accumulators in flight.
const SINGLE_ROW_M_STREAMS: usize = 4;

/// Evaluates a linear layer via 2D-tiled outer products (`N_TILE x 4*N_VECS`) with fused bias: owns the packed strip panels, hides outer-product tiling, exposes a zero-scratch linear.
pub struct LinearOuterProductTiled2d<const N_TILE: usize = 4, const N_VECS: usize = 4> {
    panels: PackedStripPanels<N_VECS>,
}

impl<const N_TILE: usize, const N_VECS: usize> Linear
    for LinearOuterProductTiled2d<N_TILE, N_VECS>
{
    fn bind(
        weight: WeightTensor,
        bias: Option<WeightTensor>,
    ) -> LinearOuterProductTiled2d<N_TILE, N_VECS> {
        const {
            let is_non_empty_tile = N_TILE > 0 && N_VECS > 0;
            assert!(is_non_empty_tile);
        }
        let k = weight.rows();
        let given_bias = bias.as_ref();
        assert_bias_is_one_row_of(given_bias, k);
        let panels = PackedStripPanels::pack(weight, bias);
        LinearOuterProductTiled2d { panels }
    }

    fn scratch_len(&self, _max_rows: usize) -> usize {
        0
    }

    #[hotpath::measure]
    fn eval(&self, input: TensorView, out: TensorViewMut, _scratch: &mut [f32]) {
        matmul_outer_product_tiled_2d::<N_TILE, N_VECS>(input, &self.panels, out);
    }
}

/// Computes `out = input @ W^T + b` in `N_TILE x 4*N_VECS` blocks of rank-1 outer products, `W` and `b` read from `panels`.
pub fn matmul_outer_product_tiled_2d<const N_TILE: usize, const N_VECS: usize>(
    input: TensorView,
    panels: &PackedStripPanels<N_VECS>,
    mut out: TensorViewMut,
) {
    let (input_shape, weight_shape, out_shape) = (input.shape(), panels.shape(), out.shape());
    assert_linear_shapes(input_shape, weight_shape, out_shape);

    let n = input.rows();
    let k = panels.k;
    let strip_width = PackedStripPanels::<N_VECS>::STRIP_WIDTH;
    // n_tiled = floor(n / N_TILE) * N_TILE
    let n_tiled = n / N_TILE * N_TILE;

    for (panel_index, (panel_slices, bias_panel)) in panels.iter().enumerate() {
        let col_start = panel_index * strip_width;
        let valid_cols = strip_width.min(k - col_start);

        for i in (0..n_tiled).step_by(N_TILE) {
            let input_rows: [&[f32]; N_TILE] = std::array::from_fn(|r| input.row(i + r));
            let tile_out = outer_tile_rows::<N_TILE, N_VECS>(&input_rows, panel_slices, bias_panel);
            for (r, row_vecs) in tile_out.iter().enumerate() {
                let out_row = out.row_mut(i + r);
                write_strip_cols(&mut out_row[col_start..col_start + valid_cols], row_vecs);
            }
        }

        for i in n_tiled..n {
            let input_row = input.row(i);
            let row_vecs = outer_tile_single::<N_VECS>(input_row, panel_slices, bias_panel);
            let out_row = out.row_mut(i);
            write_strip_cols(&mut out_row[col_start..col_start + valid_cols], &row_vecs);
        }
    }
}

/// Accumulates an `N_TILE x (4 * N_VECS)` output block via rank-1 outer products `acc[r] += a[r, p] * w[p]`, seeded with `bias_panel`.
#[inline(always)]
fn outer_tile_rows<const ROWS: usize, const N_VECS: usize>(
    input_rows: &[&[f32]; ROWS],
    panel_slices: &[[[f32; FLOATS_IN_VECTOR]; N_VECS]],
    bias_panel: &[[f32; FLOATS_IN_VECTOR]; N_VECS],
) -> [[[f32; FLOATS_IN_VECTOR]; N_VECS]; ROWS] {
    let m = panel_slices.len();
    for input_row in input_rows {
        let input_len = input_row.len();
        assert_eq!(input_len, m);
    }

    let (w_quads, w_tail) = panel_slices.as_chunks::<SINGLE_ROW_M_STREAMS>();
    let n_quads = w_quads.len();
    let tail_start = n_quads * SINGLE_ROW_M_STREAMS;

    let mut acc = [*bias_panel; ROWS];
    for (quad_index, w_quad) in w_quads.iter().enumerate() {
        let depth_base = quad_index * SINGLE_ROW_M_STREAMS;
        let a_quads: [[f32; SINGLE_ROW_M_STREAMS]; ROWS] = std::array::from_fn(|r| {
            let src = &input_rows[r][depth_base..depth_base + SINGLE_ROW_M_STREAMS];
            [src[0], src[1], src[2], src[3]]
        });
        for step in 0..SINGLE_ROW_M_STREAMS {
            let w_strip = &w_quad[step];
            for r in 0..ROWS {
                let a_val = a_quads[r][step];
                for v in 0..N_VECS {
                    for lane in 0..FLOATS_IN_VECTOR {
                        acc[r][v][lane] = w_strip[v][lane].mul_add(a_val, acc[r][v][lane]);
                    }
                }
            }
        }
    }

    for (offset, w_strip) in w_tail.iter().enumerate() {
        let depth = tail_start + offset;
        for r in 0..ROWS {
            let a_val = input_rows[r][depth];
            for v in 0..N_VECS {
                for lane in 0..FLOATS_IN_VECTOR {
                    acc[r][v][lane] = w_strip[v][lane].mul_add(a_val, acc[r][v][lane]);
                }
            }
        }
    }
    acc
}

/// Accumulates one `1 x (4 * N_VECS)` output strip across 4 independent `m`-streams to hide FMA latency at `n = 1`.
#[inline(always)]
fn outer_tile_single<const N_VECS: usize>(
    input_row: &[f32],
    panel_slices: &[[[f32; FLOATS_IN_VECTOR]; N_VECS]],
    bias_panel: &[[f32; FLOATS_IN_VECTOR]; N_VECS],
) -> [[f32; FLOATS_IN_VECTOR]; N_VECS] {
    let m = panel_slices.len();
    let input_len = input_row.len();
    assert_eq!(input_len, m);

    let (a_quads, a_tail) = input_row.as_chunks::<SINGLE_ROW_M_STREAMS>();
    let (w_quads, w_tail) = panel_slices.as_chunks::<SINGLE_ROW_M_STREAMS>();

    let mut acc0 = *bias_panel;
    let mut acc1 = [[0.0f32; FLOATS_IN_VECTOR]; N_VECS];
    let mut acc2 = [[0.0f32; FLOATS_IN_VECTOR]; N_VECS];
    let mut acc3 = [[0.0f32; FLOATS_IN_VECTOR]; N_VECS];

    for (a_quad, w_quad) in a_quads.iter().zip(w_quads) {
        let (a0, a1, a2, a3) = (a_quad[0], a_quad[1], a_quad[2], a_quad[3]);
        for v in 0..N_VECS {
            for lane in 0..FLOATS_IN_VECTOR {
                acc0[v][lane] = w_quad[0][v][lane].mul_add(a0, acc0[v][lane]);
                acc1[v][lane] = w_quad[1][v][lane].mul_add(a1, acc1[v][lane]);
                acc2[v][lane] = w_quad[2][v][lane].mul_add(a2, acc2[v][lane]);
                acc3[v][lane] = w_quad[3][v][lane].mul_add(a3, acc3[v][lane]);
            }
        }
    }

    for (&a_val, w_strip) in a_tail.iter().zip(w_tail) {
        for v in 0..N_VECS {
            for lane in 0..FLOATS_IN_VECTOR {
                acc0[v][lane] = w_strip[v][lane].mul_add(a_val, acc0[v][lane]);
            }
        }
    }

    for v in 0..N_VECS {
        for lane in 0..FLOATS_IN_VECTOR {
            let pair01 = acc0[v][lane] + acc1[v][lane];
            let pair23 = acc2[v][lane] + acc3[v][lane];
            acc0[v][lane] = pair01 + pair23;
        }
    }
    acc0
}

/// Copies the active `dst.len()` prefix of a `4 * N_VECS` strip into `dst`.
#[inline(always)]
fn write_strip_cols<const N_VECS: usize>(
    dst: &mut [f32],
    strip_vecs: &[[f32; FLOATS_IN_VECTOR]; N_VECS],
) {
    let flat = strip_vecs.as_flattened();
    let valid_len = dst.len();
    dst.copy_from_slice(&flat[..valid_len]);
}

/// Owns the packed `m`-major weight-and-bias strip panels, hides output-column zero-padding, exposes sequential panel iterators.
pub struct PackedStripPanels<const N_VECS: usize> {
    weights: Arena,
    biases: Vec<[[f32; FLOATS_IN_VECTOR]; N_VECS]>,
    k: usize,
    m: usize,
}

impl<const N_VECS: usize> PackedStripPanels<N_VECS> {
    /// Counts the output columns in one panel: `N_VECS` 4-lane vectors.
    const STRIP_WIDTH: usize = N_VECS * FLOATS_IN_VECTOR;

    /// Transposes a `[k, m]` weight into `ceil(k / STRIP_WIDTH)` panels of `[m, STRIP_WIDTH]` alongside padded bias strips.
    pub fn pack(weight: WeightTensor, bias: Option<WeightTensor>) -> PackedStripPanels<N_VECS> {
        let view = weight.view();
        let (k, m) = (view.rows(), view.cols());
        let strip_width = Self::STRIP_WIDTH;
        let n_panels = k.div_ceil(strip_width);
        let panel_floats = m * strip_width;

        let mut weights = Arena::new(n_panels * panel_floats);
        let dst_floats = weights.floats_mut();

        for (panel_index, panel_dst) in dst_floats.chunks_exact_mut(panel_floats).enumerate() {
            let col_base = panel_index * strip_width;
            let valid_cols = strip_width.min(k - col_base);
            panel_dst.fill(0.0);
            for col_offset in 0..valid_cols {
                let src_row = view.row(col_base + col_offset);
                for (depth, &w_val) in src_row.iter().enumerate() {
                    panel_dst[depth * strip_width + col_offset] = w_val;
                }
            }
        }

        let mut biases = vec![[[0.0f32; FLOATS_IN_VECTOR]; N_VECS]; n_panels];
        if let Some(bias_tensor) = bias {
            let bias_data = bias_tensor.data();
            for (panel_index, bias_panel) in biases.iter_mut().enumerate() {
                let col_base = panel_index * strip_width;
                let valid_cols = strip_width.min(k - col_base);
                let flat_panel = bias_panel.as_flattened_mut();
                flat_panel[..valid_cols]
                    .copy_from_slice(&bias_data[col_base..col_base + valid_cols]);
            }
        }

        PackedStripPanels {
            weights,
            biases,
            k,
            m,
        }
    }

    /// Iterates `(weight_slices, bias_panel)` pairs in panel order, each `weight_slices` spanning `m` contiguous strips.
    fn iter(
        &self,
    ) -> impl Iterator<
        Item = (
            &[[[f32; FLOATS_IN_VECTOR]; N_VECS]],
            &[[f32; FLOATS_IN_VECTOR]; N_VECS],
        ),
    > {
        let floats = self.weights.floats();
        let (vecs, _vec_tail) = floats.as_chunks::<FLOATS_IN_VECTOR>();
        let (strips, _strip_tail) = vecs.as_chunks::<N_VECS>();
        let panel_chunks = strips.chunks_exact(self.m);
        panel_chunks.zip(&self.biases)
    }

    /// Returns the unpadded `[k, m]` weight shape.
    fn shape(&self) -> Shape {
        Shape::new(self.k, self.m)
    }
}
