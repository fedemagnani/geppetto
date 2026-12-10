//! Provides the unfused feed-forward block: two [`Linear`] layers around an in-place GELU.

use super::Ffn;
use super::gelu::gelu;
use crate::arena::{Arena, poison};
use crate::tensor::linear::Linear;
use crate::tensor::{Shape, TensorView, TensorViewMut, WeightTensor};

/// Owns the up and down linears, hides the `[m, n_ff]` hidden buffer carved from scratch, exposes the unfused feed-forward block.
pub struct FfnComposed<L> {
    up: L,
    down: L,
    hidden_width: usize,
}

impl<L: Linear> Ffn for FfnComposed<L> {
    fn bind(
        up_weight: WeightTensor,
        up_bias: WeightTensor,
        down_weight: WeightTensor,
        down_bias: WeightTensor,
    ) -> FfnComposed<L> {
        let hidden_width = up_weight.rows();
        let down_input_width = down_weight.cols();
        assert_eq!(
            down_input_width, hidden_width,
            "ffn: down must read the {hidden_width} columns up writes, got {down_input_width}"
        );
        let up = L::bind(up_weight, Some(up_bias));
        let down = L::bind(down_weight, Some(down_bias));
        FfnComposed {
            up,
            down,
            hidden_width,
        }
    }

    /// Returns the cacheline-rounded hidden buffer plus the larger linear scratch: `round_up(max_rows * n_ff) + max(up, down)`.
    fn scratch_len(&self, max_rows: usize) -> usize {
        let hidden_region_len = self.hidden_region_len(max_rows);
        let up_scratch_len = self.up.scratch_len(max_rows);
        let down_scratch_len = self.down.scratch_len(max_rows);
        let linear_scratch_len = up_scratch_len.max(down_scratch_len);
        hidden_region_len + linear_scratch_len
    }

    #[hotpath::measure]
    fn eval(&self, input: TensorView, out: TensorViewMut, scratch: &mut [f32]) {
        let m = input.rows();
        let hidden_shape = Shape::new(m, self.hidden_width);
        let hidden_len = hidden_shape.len();
        let hidden_region_len = self.hidden_region_len(m);
        let (hidden_region, linear_scratch) = scratch.split_at_mut(hidden_region_len);

        let hidden_floats = &mut hidden_region[..hidden_len];
        poison(hidden_floats);
        let mut hidden_out = TensorViewMut::contiguous(hidden_floats, hidden_shape);
        let up_out = hidden_out.reborrow();
        self.up.eval(input, up_out, linear_scratch);
        gelu(hidden_out);

        let hidden_floats = &hidden_region[..hidden_len];
        let hidden = TensorView::contiguous(hidden_floats, hidden_shape);
        self.down.eval(hidden, out, linear_scratch);
    }
}

impl<L> FfnComposed<L> {
    /// Rounds the `rows x n_ff` hidden buffer up to whole cachelines, so the linear scratch after it starts aligned.
    fn hidden_region_len(&self, rows: usize) -> usize {
        let hidden_len = rows * self.hidden_width;
        Arena::round_up(hidden_len)
    }
}
