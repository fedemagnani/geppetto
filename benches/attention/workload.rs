//! Defines the attention inputs: seeded synthetic QKV, a row-major KV cache and its per-head packed keys.

use geppetto::tensor::linear::PackedStripPanels;
use geppetto::tensor::test::{Rng, weight_tensor};
use geppetto::tensor::{Shape, TensorView, TensorViewMut};

/// Counts 4-lane vectors per packed key panel: 16 keys per panel.
pub const KEY_PANEL_VECS: usize = 4;

/// Upper-bounds the query rows any variant tiles at once, sizing the shared scratch.
const MAX_QUERY_TILE_ROWS: usize = 8;

/// Holds one shape's attention inputs, built once and shared by every variant.
pub struct AttentionInputs {
    pub n_head: usize,
    pub packed_keys: Vec<PackedStripPanels<KEY_PANEL_VECS>>,
    head_dim: usize,
    qkv: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    qkv_shape: Shape,
    kv_shape: Shape,
    out_shape: Shape,
}

impl AttentionInputs {
    /// Builds `[n_new, 3 * n_embd]` QKV activations and `[n_kv, n_embd]` cached keys and values, matching `Gpt2Model::forward_block`, plus the keys packed per head.
    pub fn new(n_new: usize, n_kv: usize, n_head: usize, head_dim: usize) -> AttentionInputs {
        let n_embd = n_head * head_dim;
        let qkv_width = 3 * n_embd;
        let mut rng = Rng::new(0xA77E);
        let qkv = rng.uniform_vec(n_new * qkv_width, 1.0);
        let keys = rng.uniform_vec(n_kv * n_embd, 1.0);
        let values = rng.uniform_vec(n_kv * n_embd, 1.0);
        let qkv_shape = Shape::new(n_new, qkv_width);
        let kv_shape = Shape::new(n_kv, n_embd);
        let out_shape = Shape::new(n_new, n_embd);
        let keys_view = TensorView::contiguous(&keys, kv_shape);
        let packed_keys = pack_keys_per_head(keys_view, n_head, head_dim);
        AttentionInputs {
            n_head,
            packed_keys,
            head_dim,
            qkv,
            keys,
            values,
            qkv_shape,
            kv_shape,
            out_shape,
        }
    }

    /// Packs the keys again into fresh per-head panels, as a variant that cannot keep them packed would every call.
    pub fn repack_keys_per_head(&self) -> Vec<PackedStripPanels<KEY_PANEL_VECS>> {
        let keys = self.keys();
        pack_keys_per_head(keys, self.n_head, self.head_dim)
    }

    /// Mounts the query column block of the QKV activations.
    pub fn queries(&self) -> TensorView<'_> {
        let qkv_view = TensorView::contiguous(&self.qkv, self.qkv_shape);
        let n_embd = self.out_shape.cols();
        qkv_view.column_block(0, n_embd)
    }

    pub fn keys(&self) -> TensorView<'_> {
        TensorView::contiguous(&self.keys, self.kv_shape)
    }

    pub fn values(&self) -> TensorView<'_> {
        TensorView::contiguous(&self.values, self.kv_shape)
    }

    /// Mounts `out` as the `[n_new, n_embd]` attention output.
    pub fn out_view<'a>(&self, out: &'a mut [f32]) -> TensorViewMut<'a> {
        TensorViewMut::contiguous(out, self.out_shape)
    }

    pub fn zeroed_out(&self) -> Vec<f32> {
        vec![0.0f32; self.out_shape.len()]
    }

    /// Allocates scratch for the widest variant: the naive full score matrix or an 8-row score tile.
    pub fn zeroed_scratch(&self) -> Vec<f32> {
        let (n_new, n_kv) = (self.out_shape.rows(), self.kv_shape.rows());
        let score_rows = n_new.max(MAX_QUERY_TILE_ROWS);
        vec![0.0f32; score_rows * n_kv]
    }
}

/// Packs each head's `[n_kv, head_dim]` keys into outer-product panels of 16 keys.
fn pack_keys_per_head(
    keys: TensorView,
    n_head: usize,
    head_dim: usize,
) -> Vec<PackedStripPanels<KEY_PANEL_VECS>> {
    let n_kv = keys.rows();
    (0..n_head)
        .map(|head| {
            let k_h = keys.column_block(head * head_dim, head_dim);
            let mut k_h_rows = Vec::with_capacity(n_kv * head_dim);
            for t in 0..n_kv {
                let key_row = k_h.row(t);
                k_h_rows.extend_from_slice(key_row);
            }
            let k_h_tensor = weight_tensor(&k_h_rows, n_kv, head_dim);
            PackedStripPanels::pack(k_h_tensor, None)
        })
        .collect()
}
